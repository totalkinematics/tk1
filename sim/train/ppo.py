"""Proximal policy optimization, small and CPU-friendly, in the style of RSL-RL.

The actor sees only what the robot can measure. The critic also sees true base velocity and foot
contacts. Observation normalization lives inside the network, so the exported ONNX file takes the raw
observation that lowlevel.control builds.
"""

from __future__ import annotations

import math
import os
import warnings
from collections import OrderedDict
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
        if not math.isfinite(std_val) or not (STD_MIN <= std_val <= STD_MAX):
            raise ValueError(
                f"initial_std must be finite in [{STD_MIN:g}, {STD_MAX:g}], got {initial_std!r}"
            )
        log_std_val = math.log(std_val)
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
        if not bool(torch.isfinite(mean).all()):
            raise RuntimeError("non-finite policy distribution parameters")
        return torch.distributions.Normal(mean, self.log_std.exp())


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
MAX_STATE_DIMS = 16
MAX_STATE_ELEMENTS = 1_000_000
MAX_TOTAL_STATE_ELEMENTS = 4_000_000
_PLAIN_TENSOR_TYPES = (torch.Tensor, nn.Parameter)
_PLAIN_MAPPING_TYPES = (dict, OrderedDict)
_ALLOWED_LEARNER_KEYS = frozenset({"optimizer", "learning_rate"})
_ALLOWED_OPTIMIZER_KEYS = frozenset({"state", "param_groups"})
_REQUIRED_PARAM_GROUP_KEYS = ("params", "lr", "betas", "eps", "weight_decay")
_ALLOWED_PARAM_GROUP_KEYS = frozenset(
    {
        "params",
        "param_names",
        "lr",
        "betas",
        "eps",
        "weight_decay",
        "amsgrad",
        "maximize",
        "foreach",
        "capturable",
        "differentiable",
        "fused",
        "decoupled_weight_decay",
    }
)
_REQUIRED_STATE_KEYS = ("step", "exp_avg", "exp_avg_sq")
_ALLOWED_STATE_KEYS = frozenset({"step", "exp_avg", "exp_avg_sq", "max_exp_avg_sq"})
_LOG_STD_MIN_F32 = float(torch.tensor(math.log(STD_MIN), dtype=torch.float32))
_LOG_STD_MAX_F32 = float(torch.tensor(math.log(STD_MAX), dtype=torch.float32))


def _check_plain_mapping(
    obj: Any,
    label: str,
    *,
    allow_metadata: bool = False,
) -> dict[Any, Any] | OrderedDict[Any, Any]:
    """Validate an exact dict or OrderedDict, blocking subclasses (e.g. Counter) and unsafe OrderedDict.__dict__."""
    if type(obj) not in _PLAIN_MAPPING_TYPES:
        raise RuntimeError(f"refusing invalid {label} (expected dict or OrderedDict, got {type(obj).__name__})")
    if type(obj) is OrderedDict:
        attrs = object.__getattribute__(obj, "__dict__")
        if attrs:
            if not allow_metadata or set(attrs) != {"_metadata"}:
                raise RuntimeError(
                    f"refusing {label} with instance attributes {sorted(attrs, key=repr)!r}"
                )
            meta = _check_plain_mapping(attrs["_metadata"], f"{label}._metadata")
            for prefix in meta:
                if type(prefix) is not str:
                    raise RuntimeError(f"refusing invalid {label}._metadata key {prefix!r}")
                entry = _check_plain_mapping(meta[prefix], f"{label}._metadata[{prefix!r}]")
                for meta_key in entry:
                    if meta_key != "version":
                        raise RuntimeError(
                            f"refusing unsupported {label}._metadata[{prefix!r}] key {meta_key!r}"
                        )
                    if type(entry[meta_key]) is not int:
                        raise RuntimeError(
                            f"refusing invalid {label}._metadata[{prefix!r}]['version']={entry[meta_key]!r}"
                        )
    return obj


def _check_plain_tensor(
    tensor: Any,
    label: str,
    *,
    expected_dtype: torch.dtype | None = None,
    allowed_dtypes: tuple[torch.dtype, ...] = (torch.float32, torch.float64),
    allow_parameter: bool = True,
) -> torch.Tensor:
    """Validate an exact CPU strided torch.Tensor (or nn.Parameter when allowed), blocking subclasses and instance state."""
    allowed_types = _PLAIN_TENSOR_TYPES if allow_parameter else (torch.Tensor,)
    if type(tensor) not in allowed_types:
        kind = "tensor" if allow_parameter else "plain torch.Tensor"
        raise RuntimeError(f"refusing invalid {label} (expected {kind}, got {type(tensor).__name__})")
    attrs = object.__getattribute__(tensor, "__dict__")
    if attrs:
        raise RuntimeError(
            f"refusing {label} with instance attributes {sorted(attrs, key=repr)!r}"
        )
    if not allow_parameter and tensor.requires_grad:
        raise RuntimeError(f"refusing {label} with requires_grad=True")
    if tensor.layout != torch.strided or tensor.is_nested:
        raise RuntimeError(f"refusing non-strided {label}: layout={tensor.layout!r}")
    if tensor.device.type != "cpu":
        raise RuntimeError(f"refusing non-CPU {label} on device {tensor.device!r}")
    if expected_dtype is not None:
        if tensor.dtype != expected_dtype:
            raise RuntimeError(
                f"refusing unsupported {label} dtype {tensor.dtype} (expected {expected_dtype})"
            )
    elif tensor.dtype not in allowed_dtypes:
        raise RuntimeError(f"refusing unsupported {label} dtype {tensor.dtype}")
    return tensor


def _check_contiguous_normal(tensor: torch.Tensor, label: str) -> None:
    """Reject non-contiguous (zero-stride/overlapping/transposed) and inference tensors in O(ndim)."""
    if not torch.Tensor.is_contiguous(tensor):
        raise RuntimeError(
            f"refusing non-contiguous {label} (shape={tuple(tensor.shape)}, stride={torch.Tensor.stride(tensor)})"
        )
    if torch.Tensor.is_inference(tensor):
        raise RuntimeError(f"refusing inference {label}")


def _clone_plain_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Materialize an isolated, contiguous plain torch.Tensor using unbound Tensor methods."""
    return torch.Tensor.clone(torch.Tensor.detach(tensor), memory_format=torch.contiguous_format)


def _clone_optimizer_state(opt: Mapping[str, Any]) -> dict[str, Any]:
    """Materialize independent contiguous tensor copies for every optimizer state entry."""
    state_map = opt["state"]
    state: dict[int, dict[str, Any]] = {}
    for param_id in state_map:
        slot = state_map[param_id]
        state[param_id] = {
            key: _clone_plain_tensor(slot[key])
            if type(slot[key]) in _PLAIN_TENSOR_TYPES
            else slot[key]
            for key in slot
        }
    param_groups = [
        {
            key: list(group[key])
            if type(group[key]) is list
            else tuple(group[key])
            if type(group[key]) is tuple
            else group[key]
            for key in group
        }
        for group in opt["param_groups"]
    ]
    return {"state": state, "param_groups": param_groups}


def _check_running_norm_tensors(name: str, mean: torch.Tensor, var: torch.Tensor, count: torch.Tensor) -> None:
    if bool((torch.Tensor.abs(mean) > NORM_MEAN_MAX).any()):
        raise RuntimeError(f"refusing out-of-range mean buffer in '{name}'")
    if bool((var < 0.0).any()):
        raise RuntimeError(f"refusing negative variance buffer in '{name}'")
    if bool((var > NORM_VAR_MAX).any()):
        raise RuntimeError(f"refusing out-of-range variance buffer in '{name}'")
    if bool((count <= 0.0).any()):
        raise RuntimeError(f"refusing non-positive count buffer in '{name}'")
    if bool((count > NORM_VAR_MAX).any()):
        raise RuntimeError(f"refusing out-of-range count buffer in '{name}'")


def is_valid_log_std(log_std: torch.Tensor) -> bool:
    """Whether `log_std` maps to finite normal float32 stddev, variance, and inverse variance in [STD_MIN, STD_MAX]."""
    if (
        type(log_std) not in _PLAIN_TENSOR_TYPES
        or object.__getattribute__(log_std, "__dict__")
        or log_std.layout != torch.strided
        or log_std.is_nested
        or log_std.device.type != "cpu"
        or log_std.dtype not in (torch.float32, torch.float64)
        or not torch.Tensor.is_contiguous(log_std)
        or torch.Tensor.is_inference(log_std)
    ):
        return False
    values = torch.Tensor.float(torch.Tensor.detach(log_std))
    return (
        bool(torch.isfinite(values).all())
        and not bool((values < _LOG_STD_MIN_F32).any())
        and not bool((values > _LOG_STD_MAX_F32).any())
    )


def validate_model_state_dict(raw_state: Any, model: ActorCritic) -> dict[str, torch.Tensor]:
    """Validate a loaded model.pt state_dict strictly and return an isolated plain dict of cloned detached tensors."""
    raw_map = _check_plain_mapping(raw_state, "model state_dict", allow_metadata=True)
    expected = model.state_dict()
    buffer_keys = {name for name, _ in model.named_buffers()}
    actual_keys = set(raw_map)
    expected_keys = set(expected)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys, key=repr)
        unexpected = sorted(actual_keys - expected_keys, key=repr)
        raise RuntimeError(
            f"refusing incompatible model state_dict keys (missing={missing!r}, unexpected={unexpected!r})"
        )
    validated: dict[str, torch.Tensor] = {}
    for key, ref in expected.items():
        tensor = _check_plain_tensor(
            raw_map[key],
            f"model state_dict entry '{key}'",
            expected_dtype=ref.dtype,
            allow_parameter=key not in buffer_keys,
        )
        if tensor.shape != ref.shape:
            raise RuntimeError(
                f"refusing mismatched model state_dict shape {tuple(tensor.shape)} for '{key}' "
                f"(expected {tuple(ref.shape)})"
            )
        _check_contiguous_normal(tensor, f"model state_dict entry '{key}'")
        if not bool(torch.isfinite(tensor).all()):
            raise RuntimeError(f"refusing non-finite model state_dict tensor '{key}'")
        if key.startswith(("actor.", "critic.")) and bool((torch.Tensor.abs(tensor) > PARAM_MAX).any()):
            raise RuntimeError(
                f"refusing out-of-range model tensor '{key}' (max |value| > {PARAM_MAX:g})"
            )
        validated[key] = _clone_plain_tensor(tensor)
    for name in ("actor_norm", "critic_norm"):
        _check_running_norm_tensors(
            name,
            validated[f"{name}.mean"],
            validated[f"{name}.var"],
            validated[f"{name}.count"],
        )
    if not is_valid_log_std(validated["log_std"]):
        raise RuntimeError(
            f"refusing invalid model log_std (must map to finite normal float32 stddev in [{STD_MIN:g}, {STD_MAX:g}])"
        )
    return validated


def assert_finite_model(model: ActorCritic) -> None:
    """Raise RuntimeError if any model parameter, log_std scale/variance, normalizer buffer, or forward output is invalid."""
    for kind, allow_param, named in (
        ("model parameter", True, model.named_parameters(remove_duplicate=False)),
        ("model buffer", False, model.named_buffers(remove_duplicate=False)),
    ):
        for name, tensor in named:
            _check_plain_tensor(tensor, f"{kind} '{name}'", allow_parameter=allow_param)
            _check_contiguous_normal(tensor, f"{kind} '{name}'")
            if not bool(torch.isfinite(tensor).all()):
                raise RuntimeError(f"refusing non-finite {kind} '{name}'")
            if name.startswith(("actor.", "critic.")) and bool((torch.Tensor.abs(tensor) > PARAM_MAX).any()):
                raise RuntimeError(
                    f"refusing out-of-range model tensor '{name}' (max |value| > {PARAM_MAX:g})"
                )
    for name in ("actor_norm", "critic_norm"):
        norm = getattr(model, name)
        _check_running_norm_tensors(name, norm.mean, norm.var, norm.count)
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
        saved: dict[Any, Any] | OrderedDict[Any, Any] = {
            "optimizer": learner_or_state.optimizer.state_dict(),
            "learning_rate": learner_or_state.learning_rate,
        }
        if model is None:
            model = learner_or_state.model
    else:
        saved = _check_plain_mapping(learner_or_state, "learner state")
    if set(saved) != _ALLOWED_LEARNER_KEYS:
        raise RuntimeError(
            f"refusing invalid learner state keys (got {sorted(saved, key=repr)!r}, "
            f"expected {sorted(_ALLOWED_LEARNER_KEYS)!r})"
        )
    lr = _as_finite_real(saved["learning_rate"], "learner learning_rate")
    if not (LR_MIN <= lr <= LR_MAX):
        raise RuntimeError(f"refusing invalid learner learning_rate={saved['learning_rate']!r}")
    opt = _check_plain_mapping(saved["optimizer"], "optimizer state_dict")
    if set(opt) != _ALLOWED_OPTIMIZER_KEYS:
        raise RuntimeError("refusing invalid optimizer state_dict keys (expected 'state' and 'param_groups')")
    param_groups = opt["param_groups"]
    if type(param_groups) is not list or len(param_groups) < 1:
        raise RuntimeError("refusing invalid optimizer state_dict: 'param_groups' must be a non-empty list")
    seen_param_ids: set[int] = set()
    ordered_param_ids: list[int] = []
    group_hparams_by_param_id: dict[int, tuple[float, float, float]] = {}
    for idx, raw_group in enumerate(param_groups):
        group = _check_plain_mapping(raw_group, f"optimizer param_group[{idx}]")
        unexpected_group = set(group) - _ALLOWED_PARAM_GROUP_KEYS
        if unexpected_group:
            raise RuntimeError(
                f"refusing unexpected optimizer param_group[{idx}] key(s): {sorted(unexpected_group, key=repr)!r}"
            )
        for req_key in _REQUIRED_PARAM_GROUP_KEYS:
            if req_key not in group:
                raise RuntimeError(
                    f"refusing invalid optimizer param_group[{idx}]: missing required key {req_key!r}"
                )
        raw_params = group["params"]
        if type(raw_params) is not list or len(raw_params) < 1:
            raise RuntimeError(f"refusing invalid optimizer param_group[{idx}].params={raw_params!r}")
        for pid in raw_params:
            if type(pid) is not int or pid < 0 or pid in seen_param_ids:
                raise RuntimeError(f"refusing invalid optimizer param_group[{idx}].params entry {pid!r}")
            seen_param_ids.add(pid)
            ordered_param_ids.append(pid)
        if "param_names" in group:
            raw_names = group["param_names"]
            if (
                type(raw_names) is not list
                or len(raw_names) != len(raw_params)
                or not all(type(n) is str for n in raw_names)
            ):
                raise RuntimeError(f"refusing invalid optimizer param_group[{idx}].param_names")
        glr = _as_finite_real(group["lr"], f"optimizer param_group[{idx}].lr")
        if not (LR_MIN <= glr <= LR_MAX):
            raise RuntimeError(f"refusing invalid optimizer param_group[{idx}].lr={group['lr']!r}")
        raw_betas = group["betas"]
        if type(raw_betas) not in (tuple, list) or len(raw_betas) != 2:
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
            if flag in group and group[flag] is not False:
                raise RuntimeError(f"refusing invalid optimizer param_group[{idx}].{flag}={group[flag]!r}")
        fused = group["fused"] if "fused" in group else None
        if fused is not None and fused is not False:
            raise RuntimeError(f"refusing invalid optimizer param_group[{idx}].fused={fused!r}")
        foreach = group["foreach"] if "foreach" in group else None
        if foreach is not None and type(foreach) is not bool:
            raise RuntimeError(f"refusing invalid optimizer param_group[{idx}].foreach={foreach!r}")
        hparams = (parsed_betas[0], parsed_betas[1], eps)
        for pid in raw_params:
            group_hparams_by_param_id[pid] = hparams
    param_by_id: dict[int, torch.Tensor] | None = None
    if model is not None:
        model_params = list(model.parameters())
        if len(param_groups) != 1 or len(ordered_param_ids) != len(model_params):
            raise RuntimeError(
                f"refusing incompatible optimizer param_groups for model "
                f"(groups={len(param_groups)}, params={len(ordered_param_ids)}, expected={len(model_params)})"
            )
        param_by_id = dict(zip(ordered_param_ids, model_params, strict=True))
    state = _check_plain_mapping(opt["state"], "optimizer state_dict['state']")
    validated_slots: list[tuple[int, float, torch.Tensor, torch.Tensor, torch.Tensor | None]] = []
    total_state_elements = 0
    for param_id in state:
        if type(param_id) is not int or param_id not in seen_param_ids:
            raise RuntimeError(f"refusing unknown optimizer state param id {param_id!r}")
        slot = _check_plain_mapping(state[param_id], f"optimizer state entry for param {param_id!r}")
        if not slot:
            continue
        unexpected_slot = set(slot) - _ALLOWED_STATE_KEYS
        if unexpected_slot:
            raise RuntimeError(
                f"refusing unexpected optimizer state key(s) for param {param_id!r}: {sorted(unexpected_slot, key=repr)!r}"
            )
        for req_key in _REQUIRED_STATE_KEYS:
            if req_key not in slot:
                raise RuntimeError(
                    f"refusing invalid optimizer state for param {param_id!r}: missing required key {req_key!r}"
                )
        raw_step = slot["step"]
        if type(raw_step) in _PLAIN_TENSOR_TYPES:
            _check_plain_tensor(raw_step, f"optimizer tensor 'step' for param {param_id!r}", allow_parameter=False)
            if raw_step.ndim != 0:
                raise RuntimeError(
                    f"refusing non-scalar optimizer step tensor for param {param_id!r}: shape={tuple(raw_step.shape)}"
                )
            _check_contiguous_normal(raw_step, f"optimizer tensor 'step' for param {param_id!r}")
            step_val = float(torch.Tensor.item(raw_step))
            if not math.isfinite(step_val):
                raise RuntimeError(f"refusing non-finite optimizer tensor 'step' for param {param_id!r}")
            if step_val < 0.0 or step_val > STEP_MAX:
                raise RuntimeError(f"refusing out-of-range optimizer step tensor for param {param_id!r}: {step_val!r}")
        else:
            raw_step_val = _as_finite_real(raw_step, f"optimizer value 'step' for param {param_id!r}")
            step_val = float(torch.tensor(raw_step_val, dtype=torch.float32).item())
            if raw_step_val < 0.0 or step_val > STEP_MAX:
                raise RuntimeError(f"refusing out-of-range optimizer step value for param {param_id!r}: {raw_step!r}")
        exp_avg = _check_plain_tensor(
            slot["exp_avg"], f"optimizer tensor 'exp_avg' for param {param_id!r}", allow_parameter=False
        )
        exp_avg_sq = _check_plain_tensor(
            slot["exp_avg_sq"], f"optimizer tensor 'exp_avg_sq' for param {param_id!r}", allow_parameter=False
        )
        max_sq = (
            _check_plain_tensor(
                slot["max_exp_avg_sq"],
                f"optimizer tensor 'max_exp_avg_sq' for param {param_id!r}",
                allow_parameter=False,
            )
            if "max_exp_avg_sq" in slot
            else None
        )
        if param_by_id is not None:
            expected_shape = param_by_id[param_id].shape
            if exp_avg.shape != expected_shape:
                raise RuntimeError(
                    f"refusing optimizer state shape mismatch for param {param_id!r}: "
                    f"expected {tuple(expected_shape)}, got {tuple(exp_avg.shape)}"
                )
            if exp_avg_sq.shape != expected_shape:
                raise RuntimeError(
                    f"refusing optimizer state shape mismatch for param {param_id!r}: "
                    f"expected {tuple(expected_shape)}, got {tuple(exp_avg_sq.shape)}"
                )
        else:
            if exp_avg.shape != exp_avg_sq.shape:
                raise RuntimeError(
                    f"refusing mismatched optimizer moment shapes for param {param_id!r}: "
                    f"exp_avg={tuple(exp_avg.shape)}, exp_avg_sq={tuple(exp_avg_sq.shape)}"
                )
            exp_avg_numel = torch.Tensor.numel(exp_avg)
            if (
                exp_avg.ndim > MAX_STATE_DIMS
                or any(dim > MAX_STATE_ELEMENTS for dim in exp_avg.shape)
                or exp_avg_numel > MAX_STATE_ELEMENTS
                or total_state_elements + exp_avg_numel > MAX_TOTAL_STATE_ELEMENTS
            ):
                raise RuntimeError(
                    f"refusing oversized optimizer state shape for param {param_id!r}: {tuple(exp_avg.shape)}"
                )
            total_state_elements += exp_avg_numel
        if max_sq is not None and max_sq.shape != exp_avg.shape:
            raise RuntimeError(
                f"refusing invalid optimizer max_exp_avg_sq shape for param {param_id!r}: "
                f"expected {tuple(exp_avg.shape)}, got {tuple(max_sq.shape)}"
            )
        validated_slots.append((param_id, step_val, exp_avg, exp_avg_sq, max_sq))
    for param_id, _step_val, exp_avg, exp_avg_sq, max_sq in validated_slots:
        _check_contiguous_normal(exp_avg, f"optimizer tensor 'exp_avg' for param {param_id!r}")
        _check_contiguous_normal(exp_avg_sq, f"optimizer tensor 'exp_avg_sq' for param {param_id!r}")
        if max_sq is not None:
            _check_contiguous_normal(max_sq, f"optimizer tensor 'max_exp_avg_sq' for param {param_id!r}")
    for param_id, step_val, exp_avg, exp_avg_sq, max_sq in validated_slots:
        m_f32 = torch.Tensor.float(torch.Tensor.detach(exp_avg))
        v_f32 = torch.Tensor.float(torch.Tensor.detach(exp_avg_sq))
        if not bool(torch.isfinite(m_f32).all()):
            raise RuntimeError(f"refusing non-finite optimizer tensor 'exp_avg' for param {param_id!r}")
        if not bool(torch.isfinite(v_f32).all()):
            raise RuntimeError(f"refusing non-finite optimizer tensor 'exp_avg_sq' for param {param_id!r}")
        if bool((torch.Tensor.abs(exp_avg) > MOMENT_MAX).any()):
            raise RuntimeError(
                f"refusing out-of-range optimizer tensor 'exp_avg' for param {param_id!r} "
                f"(max |value| > {MOMENT_MAX:g})"
            )
        if bool((exp_avg_sq < 0.0).any()) or bool((exp_avg_sq > MOMENT_SQ_MAX).any()):
            raise RuntimeError(
                f"refusing out-of-range optimizer tensor 'exp_avg_sq' for param {param_id!r} "
                f"(expected in [0, {MOMENT_SQ_MAX:g}])"
            )
        if max_sq is not None:
            if not bool(torch.isfinite(torch.Tensor.detach(max_sq)).all()):
                raise RuntimeError(f"refusing non-finite optimizer tensor 'max_exp_avg_sq' for param {param_id!r}")
            if bool((max_sq < 0.0).any()) or bool((max_sq > MOMENT_SQ_MAX).any()):
                raise RuntimeError(
                    f"refusing out-of-range optimizer tensor 'max_exp_avg_sq' for param {param_id!r} "
                    f"(expected in [0, {MOMENT_SQ_MAX:g}])"
                )
        beta1, beta2, eps = group_hparams_by_param_id[param_id]
        next_step = step_val + 1.0
        # betas in [0, BETA_MAX] and next_step >= 1: float pow underflows to 0.0 and never raises.
        bc1 = 1.0 - beta1**next_step
        bc2 = 1.0 - beta2**next_step
        m_carry = beta1 * torch.Tensor.abs(torch.Tensor.to(m_f32, dtype=torch.float64))
        v_carry = beta2 * torch.Tensor.to(v_f32, dtype=torch.float64)
        carry_step = (LR_MAX / bc1) * m_carry / ((v_carry / bc2).sqrt() + eps)
        if bool((carry_step > ADAM_STEP_MAX).any()):
            raise RuntimeError(
                f"refusing inconsistent optimizer moments for param {param_id!r} "
                f"(implied Adam step > {ADAM_STEP_MAX:g})"
            )


def export_onnx(model: ActorCritic, path: Path, observation_size: int) -> None:
    assert_finite_model(model)
    deployed = Deployed(model).eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.onnx")
    try:
        # The optional `train` extra installs `torch` + `onnx` without `onnxscript`, so `dynamo=False`
        # stays required; suppress only PyTorch's two legacy-exporter deprecation notices here.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"You are using the legacy TorchScript-based ONNX export\.",
                category=DeprecationWarning,
            )
            warnings.filterwarnings(
                "ignore",
                message=r"The feature will be removed\. Please remove usage of this function",
                category=DeprecationWarning,
                module=r"torch\.onnx\.",
            )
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

    def load_state_dict(self, saved: Mapping[str, Any]) -> None:
        """Validate and load a learner checkpoint with isolated, contiguous optimizer state tensors."""
        assert_finite_learner(saved, model=self.model)
        cloned_opt = _clone_optimizer_state(saved["optimizer"])
        new_lr = float(saved["learning_rate"])
        assert_finite_learner({"optimizer": cloned_opt, "learning_rate": new_lr}, model=self.model)
        try:
            self.optimizer.load_state_dict(cloned_opt)
        except Exception as error:
            raise RuntimeError(f"refusing invalid learner state: {error}") from error
        self.learning_rate = new_lr
        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate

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
        flat_advantages = (flat_advantages - flat_advantages.mean()) / (flat_advantages.std(unbiased=False) + 1.0e-8)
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
