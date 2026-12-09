"""Proximal policy optimization, small and CPU-friendly, in the style of RSL-RL.

The actor sees only what the robot can measure. The critic also sees true base velocity and foot
contacts. Observation normalization lives inside the network, so the exported ONNX file takes the raw
observation that lowlevel.control builds.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from sim.train.symmetry import mirror_action, mirror_observation


@dataclass(frozen=True)
class Config:
    steps_per_env: int = 24
    epochs: int = 5
    minibatches: int = 4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    entropy: float = 0.005
    value_weight: float = 1.0
    learning_rate: float = 1.0e-3
    target_kl: float = 0.01
    max_grad_norm: float = 1.0
    initial_std: float = 0.8
    symmetry: float = 0.0
    """Weight of the loss that makes the policy's mirrored action match its action on the mirrored observation."""


class RunningNorm(nn.Module):
    def __init__(self, size: int) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("var", torch.ones(size))
        self.register_buffer("count", torch.tensor(1.0e-4, dtype=torch.float64))

    @torch.no_grad()
    def update(self, batch: torch.Tensor) -> None:
        n = batch.shape[0]
        if n == 0:
            return
        batch64 = batch.to(dtype=torch.float64)
        batch_mean64 = batch64.mean(0)
        batch_var64 = batch64.var(0, unbiased=False)
        mean64 = self.mean.to(dtype=torch.float64)
        var64 = self.var.to(dtype=torch.float64)
        count64 = self.count.to(dtype=torch.float64)
        total64 = count64 + float(n)
        w_old = count64 / total64
        w_new = float(n) / total64
        delta64 = batch_mean64 - mean64
        new_var64 = var64 * w_old + batch_var64 * w_new + (delta64 * delta64) * w_old * w_new
        new_mean64 = mean64 + delta64 * w_new
        self.var.copy_(new_var64.to(dtype=self.var.dtype))
        self.mean.copy_(new_mean64.to(dtype=self.mean.dtype))
        self.count.copy_(total64.to(dtype=self.count.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / torch.sqrt(self.var + 1.0e-8)


@torch.no_grad()
def update_normalizers(
    model: ActorCritic, observation: torch.Tensor, privileged: torch.Tensor, symmetry: bool
) -> None:
    """Fold a rollout's observations, any leading shape, into the actor's and the critic's statistics, between
    iterations (sim.train.train.collect says why). With `symmetry` the actor's also take each observation's mirror
    image, so they are mirror-invariant: from the observations alone a channel's mean sat up to 0.26 from its mirror's,
    a lopsided scaling the symmetry loss also had to undo (Neon review 2026-12-02, M13)."""
    observation = observation.reshape(-1, observation.shape[-1])
    if symmetry:
        mirrored = torch.from_numpy(mirror_observation(observation.numpy())).to(observation.dtype)
        observation = torch.cat([observation, mirrored])
    model.actor_norm.update(observation)
    model.critic_norm.update(privileged.reshape(-1, privileged.shape[-1]))


def mlp(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inputs, 256),
        nn.ELU(),
        nn.Linear(256, 128),
        nn.ELU(),
        nn.Linear(128, 64),
        nn.ELU(),
        nn.Linear(64, outputs),
    )


class ActorCritic(nn.Module):
    def __init__(
        self, observation_size: int, privileged_size: int, action_size: int, initial_std: float
    ) -> None:
        super().__init__()
        if isinstance(initial_std, (bool, np.bool_, np.timedelta64)) or not isinstance(
            initial_std, (int, float, np.integer, np.floating)
        ):
            raise ValueError(
                f"initial_std must be a finite real number in [{STD_MIN:g}, {STD_MAX:g}], got {initial_std!r}"
            )
        try:
            std_val = float(initial_std)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"initial_std must be a finite real number in [{STD_MIN:g}, {STD_MAX:g}], got {initial_std!r}"
            ) from exc
        if not math.isfinite(std_val) or std_val <= 0.0:
            raise ValueError(
                f"initial_std must be finite and positive in [{STD_MIN:g}, {STD_MAX:g}], got {initial_std!r}"
            )
        log_std_val = math.log(std_val)
        if not is_valid_log_std(torch.tensor([log_std_val], dtype=torch.float32)):
            raise ValueError(
                f"initial_std={initial_std!r} must map to finite normal float32 stddev in [{STD_MIN:g}, {STD_MAX:g}]"
            )
        self.actor_norm = RunningNorm(observation_size)
        self.critic_norm = RunningNorm(privileged_size)
        self.actor = mlp(observation_size, action_size)
        self.critic = mlp(privileged_size, 1)
        self.log_std = nn.Parameter(
            torch.full((action_size,), float(torch.tensor(log_std_val, dtype=torch.float32)))
        )

    def mean(self, observation: torch.Tensor) -> torch.Tensor:
        return self.actor(self.actor_norm(observation))

    def value(self, privileged: torch.Tensor) -> torch.Tensor:
        return self.critic(self.critic_norm(privileged)).squeeze(-1)

    def distribution(self, observation: torch.Tensor) -> torch.distributions.Normal:
        if not is_valid_log_std(self.log_std):
            raise RuntimeError(
                f"non-finite policy distribution parameters: invalid log_std "
                f"(must map to finite normal float32 stddev in [{STD_MIN:g}, {STD_MAX:g}])"
            )
        mean = self.mean(observation)
        scale = self.log_std.exp()
        if (
            not bool(torch.isfinite(mean).all())
            or not bool(torch.isfinite(scale).all())
            or bool((scale <= 0.0).any())
        ):
            raise RuntimeError("non-finite policy distribution parameters")
        return torch.distributions.Normal(mean, scale)


class Deployed(nn.Module):
    """What ships to the robot: raw observation in, mean action out."""

    def __init__(self, model: ActorCritic) -> None:
        super().__init__()
        self.norm, self.actor = model.actor_norm, model.actor

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.actor(self.norm(observation))


STD_MIN = 1.0e-6
STD_MAX = 1.0e6
PARAM_MAX = 1.0e6
MAX_SYMMETRY = 1.0e6
LR_MIN = 1.0e-5
LR_MAX = 1.0e-2
BETA_MAX = 0.9999
EPS_MIN = 1.0e-12
EPS_MAX = 1.0e-3
NORM_MEAN_MAX = 1.0e15
NORM_VAR_MAX = 1.0e30
MOMENT_MAX = 1.0e2
MOMENT_SQ_MAX = 1.0e4
ADAM_STEP_MAX = 1.0
STEP_MAX = 1.0e30
_REQUIRED_PARAM_GROUP_KEYS = ("params", "lr", "betas", "eps", "weight_decay")
_REQUIRED_STATE_KEYS = ("step", "exp_avg", "exp_avg_sq")
_FLOAT32_TINY = float(torch.finfo(torch.float32).tiny)
_FLOAT32_MAX = float(torch.finfo(torch.float32).max)
_LOG_STD_MIN_F32 = float(torch.tensor(math.log(STD_MIN), dtype=torch.float32))
_LOG_STD_MAX_F32 = float(torch.tensor(math.log(STD_MAX), dtype=torch.float32))


def is_valid_log_std(log_std: torch.Tensor) -> bool:
    """Whether `log_std` maps to finite normal float32 stddev, variance, and inverse variance in [STD_MIN, STD_MAX]."""
    if not isinstance(log_std, torch.Tensor) or log_std.dtype not in (torch.float32, torch.float64):
        return False
    values = log_std.detach().float()
    if (
        not bool(torch.isfinite(values).all())
        or bool((values < _LOG_STD_MIN_F32).any())
        or bool((values > _LOG_STD_MAX_F32).any())
    ):
        return False
    std = values.exp()
    var = std * std
    two_var = 2.0 * var
    inv_var = 1.0 / var
    inv_two_var = 1.0 / two_var
    return all(
        bool(torch.isfinite(tensor).all()) and bool((tensor >= _FLOAT32_TINY).all())
        for tensor in (std, var, two_var, inv_var, inv_two_var)
    )


def _check_model_storage(
    model: nn.Module, *, defer_non_contiguous: bool = False
) -> tuple[list[tuple[int, int, str]], list[tuple[str, int]]]:
    """Validate strided CPU layout, contiguity, and pairwise non-aliasing across all model parameters and buffers."""
    model_spans: list[tuple[int, int, str]] = []
    non_contiguous: list[tuple[str, int]] = []
    named_groups = (
        ("model parameter", list(model.named_parameters(remove_duplicate=False))),
        ("model buffer", list(model.named_buffers(remove_duplicate=False))),
    )
    for kind, named_tensors in named_groups:
        for m_idx, (t_name, tensor) in enumerate(named_tensors):
            if tensor.layout != torch.strided or tensor.is_nested:
                raise RuntimeError(f"refusing non-strided {kind}[{m_idx}] '{t_name}': layout={tensor.layout!r}")
            if tensor.device.type != "cpu":
                raise RuntimeError(f"refusing non-CPU {kind}[{m_idx}] '{t_name}' on device {tensor.device!r}")
            if tensor.is_inference():
                raise RuntimeError(f"refusing inference-mode {kind}[{m_idx}] '{t_name}'")
            if tensor.is_neg() or tensor.is_conj():
                raise RuntimeError(f"refusing negated or conjugated {kind}[{m_idx}] '{t_name}'")
            if tensor.dtype not in (torch.float32, torch.float64):
                raise RuntimeError(f"refusing unsupported {kind}[{m_idx}] '{t_name}' dtype {tensor.dtype}")
            is_bad_layout = not tensor.is_contiguous() or any(
                sz > 1 and st == 0 for sz, st in zip(tensor.shape, tensor.stride(), strict=True)
            )
            if is_bad_layout:
                if defer_non_contiguous:
                    non_contiguous.append((kind, m_idx))
                else:
                    raise RuntimeError(
                        f"refusing non-contiguous {kind}[{m_idx}] '{t_name}': "
                        f"shape={tuple(tensor.shape)}, stride={tuple(tensor.stride())}"
                    )
            if tensor.numel() > 0:
                if tensor.data_ptr() == 0:
                    raise RuntimeError(f"refusing unbacked {kind}[{m_idx}] '{t_name}'")
                p_start, p_end = _strided_byte_span(tensor)
                for prev_start, prev_end, prev_kind in model_spans:
                    if p_start < prev_end and prev_start < p_end:
                        raise RuntimeError(
                            f"refusing aliased {kind}[{m_idx}] '{t_name}' overlapping {prev_kind} storage"
                        )
                model_spans.append((p_start, p_end, kind))
    return model_spans, non_contiguous


def validate_model_state_dict(raw_state: Any, model: ActorCritic) -> Mapping[str, torch.Tensor]:
    """Validate a loaded model.pt state_dict strictly before load_state_dict() can coerce dtypes or lose NaN components."""
    if not isinstance(raw_state, Mapping):
        raise RuntimeError(
            f"refusing invalid model state_dict (expected mapping, got {type(raw_state).__name__})"
        )
    expected = model.state_dict()
    actual_keys = set(raw_state.keys())
    expected_keys = set(expected.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        unexpected = sorted(actual_keys - expected_keys)
        raise RuntimeError(
            f"refusing incompatible model state_dict keys (missing={missing!r}, unexpected={unexpected!r})"
        )
    for key, ref in expected.items():
        tensor = raw_state[key]
        if not isinstance(tensor, torch.Tensor):
            raise RuntimeError(
                f"refusing non-tensor model state_dict entry '{key}' (got {type(tensor).__name__})"
            )
        if tensor.layout != torch.strided or tensor.is_nested:
            raise RuntimeError(f"refusing non-strided model state_dict tensor '{key}': layout={tensor.layout!r}")
        if tensor.device.type != "cpu":
            raise RuntimeError(
                f"refusing non-CPU model state_dict tensor '{key}' on device {tensor.device!r}"
            )
        if tensor.is_inference():
            raise RuntimeError(f"refusing inference-mode model state_dict tensor '{key}'")
        if tensor.is_neg() or tensor.is_conj():
            raise RuntimeError(f"refusing negated or conjugated model state_dict tensor '{key}'")
        if tensor.dtype != ref.dtype:
            raise RuntimeError(
                f"refusing unsupported model state_dict dtype {tensor.dtype} for '{key}' (expected {ref.dtype})"
            )
        if tensor.shape != ref.shape:
            raise RuntimeError(
                f"refusing mismatched model state_dict shape {tuple(tensor.shape)} for '{key}' "
                f"(expected {tuple(ref.shape)})"
            )
        if not bool(torch.isfinite(tensor).all()):
            raise RuntimeError(f"refusing non-finite model state_dict tensor '{key}'")
        if key.startswith(("actor.", "critic.")) and bool((tensor.abs() > PARAM_MAX).any()):
            raise RuntimeError(
                f"refusing out-of-range model tensor '{key}' (max |value| > {PARAM_MAX:g})"
            )
    if not is_valid_log_std(raw_state["log_std"]):
        raise RuntimeError(
            f"refusing invalid model log_std (must map to finite normal float32 stddev in [{STD_MIN:g}, {STD_MAX:g}])"
        )
    return raw_state


def assert_finite_model(model: ActorCritic) -> None:
    """Raise RuntimeError if any model parameter, log_std scale/variance, normalizer buffer, layout/aliasing, or forward output is invalid."""
    _check_model_storage(model, defer_non_contiguous=False)
    for name, tensor in model.state_dict().items():
        if not bool(torch.isfinite(tensor).all()):
            raise RuntimeError(f"refusing to save non-finite model tensor '{name}'")
        if name.startswith(("actor.", "critic.")) and bool((tensor.abs() > PARAM_MAX).any()):
            raise RuntimeError(
                f"refusing out-of-range model tensor '{name}' (max |value| > {PARAM_MAX:g})"
            )
    for name in ("actor_norm", "critic_norm"):
        norm = getattr(model, name)
        if bool((norm.mean.abs() > NORM_MEAN_MAX).any()):
            raise RuntimeError(f"refusing to save out-of-range mean buffer in '{name}'")
        if bool((norm.var < 0.0).any()):
            raise RuntimeError(f"refusing to save negative variance buffer in '{name}'")
        if bool((norm.var > NORM_VAR_MAX).any()):
            raise RuntimeError(f"refusing to save out-of-range variance buffer in '{name}'")
        if bool((norm.count <= 0.0).any()):
            raise RuntimeError(f"refusing to save non-positive count buffer in '{name}'")
        if bool((norm.count > NORM_VAR_MAX).any()):
            raise RuntimeError(f"refusing to save out-of-range count buffer in '{name}'")
    if not is_valid_log_std(model.log_std):
        raise RuntimeError(
            f"refusing invalid model log_std (must map to finite normal float32 stddev in [{STD_MIN:g}, {STD_MAX:g}])"
        )
    with torch.no_grad():
        actor_zero = torch.zeros(
            1,
            model.actor_norm.mean.numel(),
            dtype=model.actor_norm.mean.dtype,
            device=model.actor_norm.mean.device,
        )
        critic_zero = torch.zeros(
            1,
            model.critic_norm.mean.numel(),
            dtype=model.critic_norm.mean.dtype,
            device=model.critic_norm.mean.device,
        )
        actor_out = model.mean(actor_zero)
        critic_out = model.value(critic_zero)
        if not bool(torch.isfinite(actor_out).all()) or not bool(torch.isfinite(critic_out).all()):
            raise RuntimeError("refusing model with non-finite forward output")


def _strided_byte_span(tensor: torch.Tensor) -> tuple[int, int]:
    """Return the virtual byte range [low, high) spanned by a non-empty CPU strided tensor."""
    base = tensor.data_ptr()
    elem = tensor.element_size()
    min_offset = 0
    max_offset = 0
    for size, stride in zip(tensor.shape, tensor.stride(), strict=True):
        if size > 1:
            if stride > 0:
                max_offset += (size - 1) * stride
            elif stride < 0:
                min_offset += (size - 1) * stride
    return base + min_offset * elem, base + (max_offset + 1) * elem


def _as_finite_real(raw: Any, label: str) -> float:
    if isinstance(raw, (bool, np.bool_, np.timedelta64)) or not isinstance(raw, (int, float, np.integer, np.floating)):
        raise RuntimeError(f"refusing invalid {label}={raw!r}")
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError(f"refusing invalid {label}={raw!r}") from exc
    if not math.isfinite(value):
        raise RuntimeError(f"refusing invalid {label}={raw!r}")
    return value


def assert_finite_learner(
    learner_or_state: Learner | Mapping[str, Any],
    model: nn.Module | None = None,
) -> None:
    """Raise RuntimeError if learner learning_rate, Adam hyperparameters, or any optimizer state entry is invalid."""
    if isinstance(learner_or_state, Learner):
        saved: Mapping[str, Any] = {
            "optimizer": learner_or_state.optimizer.state_dict(),
            "learning_rate": learner_or_state.learning_rate,
        }
        if model is None:
            model = learner_or_state.model
    elif isinstance(learner_or_state, Mapping):
        saved = learner_or_state
    else:
        raise RuntimeError(
            f"refusing invalid learner state (expected mapping, got {type(learner_or_state).__name__})"
        )
    if "learning_rate" not in saved or "optimizer" not in saved:
        raise RuntimeError("refusing invalid learner state: missing 'optimizer' or 'learning_rate'")
    lr = _as_finite_real(saved["learning_rate"], "learner learning_rate")
    if not (LR_MIN <= lr <= LR_MAX):
        raise RuntimeError(f"refusing invalid learner learning_rate={saved['learning_rate']!r}")
    opt = saved["optimizer"]
    if not isinstance(opt, Mapping) or "state" not in opt or "param_groups" not in opt:
        raise RuntimeError("refusing invalid optimizer state_dict: missing 'state' or 'param_groups'")
    param_groups = opt["param_groups"]
    if not isinstance(param_groups, list) or len(param_groups) < 1:
        raise RuntimeError("refusing invalid optimizer state_dict: 'param_groups' must be a non-empty list")
    seen_param_ids: set[int] = set()
    ordered_param_ids: list[int] = []
    group_hparams_by_param_id: dict[int, tuple[float, float, float, float]] = {}
    for idx, group in enumerate(param_groups):
        if not isinstance(group, Mapping):
            raise RuntimeError(f"refusing invalid optimizer param_group[{idx}]")
        for req_key in _REQUIRED_PARAM_GROUP_KEYS:
            if req_key not in group:
                raise RuntimeError(
                    f"refusing invalid optimizer param_group[{idx}]: missing required key {req_key!r}"
                )
        raw_params = group["params"]
        if not isinstance(raw_params, list) or len(raw_params) < 1:
            raise RuntimeError(f"refusing invalid optimizer param_group[{idx}].params={raw_params!r}")
        for pid in raw_params:
            if type(pid) is not int or pid < 0 or pid in seen_param_ids:
                raise RuntimeError(f"refusing invalid optimizer param_group[{idx}].params entry {pid!r}")
            seen_param_ids.add(pid)
            ordered_param_ids.append(pid)
        glr = _as_finite_real(group["lr"], f"optimizer param_group[{idx}].lr")
        if not (LR_MIN <= glr <= LR_MAX):
            raise RuntimeError(f"refusing invalid optimizer param_group[{idx}].lr={group['lr']!r}")
        raw_betas = group["betas"]
        if not isinstance(raw_betas, (tuple, list)) or len(raw_betas) != 2:
            raise RuntimeError(f"refusing invalid optimizer param_group[{idx}].betas={raw_betas!r}")
        parsed_betas: list[float] = []
        for b_idx, raw_beta in enumerate(raw_betas):
            beta = _as_finite_real(raw_beta, f"optimizer param_group[{idx}].betas[{b_idx}]")
            if not (0.0 <= beta <= BETA_MAX):
                raise RuntimeError(f"refusing invalid optimizer param_group[{idx}].betas[{b_idx}]={raw_beta!r}")
            parsed_betas.append(beta)
        eps = _as_finite_real(group["eps"], f"optimizer param_group[{idx}].eps")
        if not (EPS_MIN <= eps <= EPS_MAX):
            raise RuntimeError(f"refusing invalid optimizer param_group[{idx}].eps={group['eps']!r}")
        wd = _as_finite_real(group["weight_decay"], f"optimizer param_group[{idx}].weight_decay")
        if wd != 0.0:
            raise RuntimeError(
                f"refusing invalid optimizer param_group[{idx}].weight_decay={group['weight_decay']!r}"
            )
        for flag in ("maximize", "amsgrad", "capturable", "differentiable", "decoupled_weight_decay"):
            if group.get(flag, False) is not False:
                raise RuntimeError(f"refusing invalid optimizer param_group[{idx}].{flag}={group[flag]!r}")
        fused = group.get("fused", None)
        if fused is not None and fused is not False:
            raise RuntimeError(f"refusing invalid optimizer param_group[{idx}].fused={fused!r}")
        foreach = group.get("foreach", None)
        if foreach is not None and type(foreach) is not bool:
            raise RuntimeError(f"refusing invalid optimizer param_group[{idx}].foreach={foreach!r}")
        hparams = (glr, parsed_betas[0], parsed_betas[1], eps)
        for pid in raw_params:
            group_hparams_by_param_id[pid] = hparams
    param_by_id: dict[int, torch.Tensor] | None = None
    model_spans: list[tuple[int, int, str]] = []
    non_contiguous_model_tensors: list[tuple[str, int]] = []
    if model is not None:
        model_params = list(model.parameters())
        if len(param_groups) != 1 or len(ordered_param_ids) != len(model_params):
            raise RuntimeError(
                f"refusing incompatible optimizer param_groups for model "
                f"(groups={len(param_groups)}, params={len(ordered_param_ids)}, expected={len(model_params)})"
            )
        param_by_id = dict(zip(ordered_param_ids, model_params, strict=True))
        model_spans, non_contiguous_model_tensors = _check_model_storage(model, defer_non_contiguous=True)
    state = opt["state"]
    if not isinstance(state, Mapping):
        raise RuntimeError("refusing invalid optimizer state_dict: 'state' must be a mapping")
    # Track occupied virtual byte ranges [start, end) across all non-empty optimizer state tensors.
    # Because each tensor is verified contiguous, [data_ptr, data_ptr + numel * element_size) equals
    # [untyped_storage().data_ptr() + storage_offset * element_size, ...) and also catches overlapping
    # views backed by separate UntypedStorage wrappers over the same buffer (e.g. numpy slices).
    seen_tensor_spans: list[tuple[int, int, str]] = []
    for param_id, slot in state.items():
        if type(param_id) is not int or param_id not in seen_param_ids:
            raise RuntimeError(f"refusing unknown optimizer state param id {param_id!r}")
        if not isinstance(slot, Mapping):
            raise RuntimeError(f"refusing invalid optimizer state entry for param {param_id!r}")
        if not slot:
            continue
        for req_key in _REQUIRED_STATE_KEYS:
            if req_key not in slot:
                raise RuntimeError(
                    f"refusing invalid optimizer state for param {param_id!r}: missing required key {req_key!r}"
                )
        for key, value in slot.items():
            if isinstance(value, torch.Tensor):
                if value.layout != torch.strided or value.is_nested:
                    raise RuntimeError(
                        f"refusing non-strided optimizer tensor '{key}' for param {param_id!r}: layout={value.layout!r}"
                    )
                if value.device.type != "cpu":
                    raise RuntimeError(
                        f"refusing non-CPU optimizer tensor '{key}' on device {value.device!r} for param {param_id!r}"
                    )
                if value.is_inference():
                    raise RuntimeError(
                        f"refusing inference-mode optimizer tensor '{key}' for param {param_id!r}"
                    )
                if value.dtype not in (torch.float32, torch.float64):
                    raise RuntimeError(
                        f"refusing unsupported optimizer tensor dtype {value.dtype} for '{key}' on param {param_id!r}"
                    )
                if not value.is_contiguous() or value.is_neg() or value.is_conj():
                    raise RuntimeError(
                        f"refusing non-contiguous optimizer tensor '{key}' for param {param_id!r}: "
                        f"shape={tuple(value.shape)}, stride={tuple(value.stride())}"
                    )
                if value.numel() > 0:
                    byte_start = value.data_ptr()
                    byte_end = byte_start + value.numel() * value.element_size()
                    if byte_start == 0:
                        raise RuntimeError(
                            f"refusing unbacked optimizer tensor '{key}' for param {param_id!r}"
                        )
                    for prev_start, prev_end, prev_label in seen_tensor_spans:
                        if byte_start < prev_end and prev_start < byte_end:
                            raise RuntimeError(
                                f"refusing aliased optimizer state tensors '{key}' (param {param_id!r}) and {prev_label}"
                            )
                    for p_start, p_end, p_kind in model_spans:
                        if byte_start < p_end and p_start < byte_end:
                            raise RuntimeError(
                                f"refusing optimizer tensor '{key}' for param {param_id!r} aliasing {p_kind} storage"
                            )
                    seen_tensor_spans.append((byte_start, byte_end, f"'{key}' (param {param_id!r})"))
                if not bool(torch.isfinite(value.float()).all()):
                    raise RuntimeError(f"refusing non-finite optimizer tensor '{key}' for param {param_id!r}")
                if key in ("exp_avg_sq", "max_exp_avg_sq", "step") and bool((value < 0.0).any()):
                    raise RuntimeError(f"refusing negative optimizer tensor '{key}' for param {param_id!r}")
                if key == "exp_avg" and bool((value.abs() > MOMENT_MAX).any()):
                    raise RuntimeError(
                        f"refusing out-of-range optimizer tensor '{key}' for param {param_id!r} "
                        f"(max |value| > {MOMENT_MAX:g})"
                    )
                if key in ("exp_avg_sq", "max_exp_avg_sq") and bool((value > MOMENT_SQ_MAX).any()):
                    raise RuntimeError(
                        f"refusing out-of-range optimizer tensor '{key}' for param {param_id!r} "
                        f"(max value > {MOMENT_SQ_MAX:g})"
                    )
                if key == "step":
                    if value.ndim != 0:
                        raise RuntimeError(
                            f"refusing non-scalar optimizer step tensor for param {param_id!r}: shape={tuple(value.shape)}"
                        )
                    if float(value.item()) > STEP_MAX:
                        raise RuntimeError(
                            f"refusing out-of-range optimizer step tensor for param {param_id!r}: {float(value.item())!r}"
                        )
            elif isinstance(value, (bool, np.bool_)):
                raise RuntimeError(f"refusing boolean optimizer value '{key}' for param {param_id!r}")
            elif isinstance(value, (int, float, np.integer, np.floating)):
                num = _as_finite_real(value, f"optimizer value '{key}' for param {param_id!r}")
                if abs(num) > _FLOAT32_MAX:
                    raise RuntimeError(f"refusing overflowing optimizer value '{key}' for param {param_id!r}")
                if key in ("exp_avg_sq", "max_exp_avg_sq", "step") and num < 0.0:
                    raise RuntimeError(f"refusing negative optimizer value '{key}' for param {param_id!r}")
                if key == "step" and num > STEP_MAX:
                    raise RuntimeError(f"refusing out-of-range optimizer step value for param {param_id!r}: {value!r}")
                if key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    raise RuntimeError(f"refusing non-tensor optimizer moment '{key}' for param {param_id!r}")
            elif key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq", "step") or isinstance(
                value, (complex, np.complexfloating)
            ):
                raise RuntimeError(f"refusing invalid optimizer value '{key}' for param {param_id!r}")
        exp_avg = slot["exp_avg"]
        exp_avg_sq = slot["exp_avg_sq"]
        if not isinstance(exp_avg, torch.Tensor) or not isinstance(exp_avg_sq, torch.Tensor):
            raise RuntimeError(f"refusing non-tensor optimizer moments for param {param_id!r}")
        if exp_avg.shape != exp_avg_sq.shape:
            raise RuntimeError(
                f"refusing mismatched optimizer moment shapes for param {param_id!r}: "
                f"exp_avg={tuple(exp_avg.shape)}, exp_avg_sq={tuple(exp_avg_sq.shape)}"
            )
        if "max_exp_avg_sq" in slot:
            max_sq = slot["max_exp_avg_sq"]
            if not isinstance(max_sq, torch.Tensor) or max_sq.shape != exp_avg.shape:
                raise RuntimeError(f"refusing invalid optimizer max_exp_avg_sq shape for param {param_id!r}")
        if param_by_id is not None:
            expected_shape = param_by_id[param_id].shape
            if exp_avg.shape != expected_shape or exp_avg_sq.shape != expected_shape:
                raise RuntimeError(
                    f"refusing optimizer state shape mismatch for param {param_id!r}: "
                    f"expected {tuple(expected_shape)}, got {tuple(exp_avg.shape)}"
                )
        glr, beta1, beta2, eps = group_hparams_by_param_id[param_id]
        raw_step = slot["step"]
        step_val = float(raw_step.item()) if isinstance(raw_step, torch.Tensor) else float(raw_step)
        next_step = step_val + 1.0
        pow1 = 0.0 if beta1 == 0.0 or next_step > 1.0e8 else beta1**next_step
        pow2 = 0.0 if beta2 == 0.0 or next_step > 1.0e8 else beta2**next_step
        bc1 = 1.0 - pow1
        bc2 = 1.0 - pow2
        m_carry = beta1 * exp_avg.detach().to(dtype=torch.float64).abs()
        v_carry = beta2 * exp_avg_sq.detach().to(dtype=torch.float64)
        carry_step = (max(lr, glr, LR_MAX) / bc1) * m_carry / ((v_carry / bc2).sqrt() + eps)
        if not bool(torch.isfinite(carry_step).all()) or bool((carry_step > ADAM_STEP_MAX).any()):
            raise RuntimeError(
                f"refusing inconsistent optimizer moments for param {param_id!r} "
                f"(implied Adam step > {ADAM_STEP_MAX:g})"
            )
    if non_contiguous_model_tensors:
        bad_kind, bad_idx = non_contiguous_model_tensors[0]
        raise RuntimeError(f"refusing non-contiguous {bad_kind}[{bad_idx}]")


def export_onnx(model: ActorCritic, path: Path, observation_size: int) -> None:
    assert_finite_model(model)
    deployed = Deployed(model).eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.onnx")
    try:
        torch.onnx.export(
            deployed,
            torch.zeros(1, observation_size),
            str(tmp),
            input_names=["observation"],
            output_names=["action"],
            dynamic_axes={"observation": {0: "batch"}, "action": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        with tmp.open("r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


class Learner:
    def __init__(self, model: ActorCritic, config: Config) -> None:
        self.model, self.config = model, config
        self.learning_rate = config.learning_rate
        self.optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)

    def update(self, batch: dict[str, torch.Tensor], last_value: torch.Tensor) -> dict[str, float]:
        c = self.config
        rewards, dones, values = batch["reward"], batch["done"], batch["value"]
        steps = rewards.shape[0]
        advantages = torch.zeros_like(rewards)
        running = torch.zeros_like(last_value)
        next_value = last_value
        for t in reversed(range(steps)):
            alive = 1.0 - dones[t]
            delta = rewards[t] + c.gamma * next_value * alive - values[t]
            running = delta + c.gamma * c.lam * alive * running
            advantages[t] = running
            next_value = values[t]
        returns = advantages + values
        flat = {key: value.flatten(0, 1) for key, value in batch.items()}
        flat_advantages = advantages.flatten()
        flat_advantages = (flat_advantages - flat_advantages.mean()) / (flat_advantages.std() + 1.0e-8)
        flat_returns = returns.flatten()
        count = flat_returns.shape[0]
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "kl": 0.0}
        updates = 0
        for _ in range(c.epochs):
            for indices in torch.randperm(count).chunk(c.minibatches):
                distribution = self.model.distribution(flat["observation"][indices])
                log_prob = distribution.log_prob(flat["action"][indices]).sum(-1)
                with torch.no_grad():
                    old_std = flat["std"][indices]
                    old_mean = flat["mean"][indices]
                    kl = (
                        (
                            torch.log(distribution.stddev / old_std)
                            + (old_std**2 + (old_mean - distribution.mean) ** 2)
                            / (2.0 * distribution.stddev**2)
                            - 0.5
                        )
                        .sum(-1)
                        .mean()
                    )
                    # A KL taken before this update's first step measures no step: it read 0 and raised the rate by
                    # 1.5 at the start of every update. RSL-RL skips a KL of 0 (Neon review 2026-12-02, M13).
                    if not bool(torch.isfinite(kl).all()):
                        raise RuntimeError(f"non-finite PPO KL divergence during update (kl={float(kl)!r})")
                    if updates > 0 and kl > 2.0 * c.target_kl:
                        self.learning_rate = max(LR_MIN, self.learning_rate / 1.5)
                    elif updates > 0 and kl < 0.5 * c.target_kl:
                        self.learning_rate = min(LR_MAX, self.learning_rate * 1.5)
                    for group in self.optimizer.param_groups:
                        group["lr"] = self.learning_rate
                ratio = torch.exp(log_prob - flat["log_prob"][indices])
                advantage = flat_advantages[indices]
                policy_loss = -torch.min(
                    ratio * advantage, ratio.clamp(1.0 - c.clip, 1.0 + c.clip) * advantage
                ).mean()
                value = self.model.value(flat["privileged"][indices])
                old_value = flat["value"][indices]
                clipped = old_value + (value - old_value).clamp(-c.clip, c.clip)
                value_loss = torch.max(
                    (value - flat_returns[indices]) ** 2, (clipped - flat_returns[indices]) ** 2
                ).mean()
                loss = (
                    policy_loss
                    + c.value_weight * value_loss
                    - c.entropy * distribution.entropy().sum(-1).mean()
                )
                if c.symmetry > 0.0:
                    observation = flat["observation"][indices]
                    mirrored = torch.from_numpy(mirror_observation(observation.numpy())).float()
                    expected = torch.from_numpy(mirror_action(distribution.mean.detach().numpy())).float()
                    symmetry_loss = ((self.model.mean(mirrored) - expected) ** 2).mean()
                    loss = loss + c.symmetry * symmetry_loss
                    stats["symmetry"] = stats.get("symmetry", 0.0) + float(symmetry_loss.detach())
                if not bool(torch.isfinite(loss).all()):
                    raise RuntimeError(
                        f"non-finite PPO loss during update (loss={float(loss.detach())!r}, "
                        f"policy_loss={float(policy_loss.detach())!r}, "
                        f"value_loss={float(value_loss.detach())!r}, symmetry={c.symmetry!r})"
                    )
                self.optimizer.zero_grad()
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), c.max_grad_norm)
                if not bool(torch.isfinite(grad_norm).all()):
                    self.optimizer.zero_grad()
                    raise RuntimeError(f"non-finite PPO gradient norm during update (grad_norm={float(grad_norm)!r})")
                self.optimizer.step()
                assert_finite_model(self.model)
                stats["policy_loss"] += float(policy_loss.detach())
                stats["value_loss"] += float(value_loss.detach())
                stats["kl"] += float(kl)
                updates += 1
        return {key: value / updates for key, value in stats.items()} | {"learning_rate": self.learning_rate}
