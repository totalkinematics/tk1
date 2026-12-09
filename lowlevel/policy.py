"""Load a trained walking policy for the control loop."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lowlevel.control import OBSERVATION_SIZE
from spec.robot import LEG_JOINTS

REPO = Path(__file__).resolve().parent.parent
DEFAULT_POLICY = REPO / "assets" / "policies" / "walk.onnx"


class OnnxPolicy:
    def __init__(self, path: Path = DEFAULT_POLICY) -> None:
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        shape = self._session.get_inputs()[0].shape
        if shape[-1] != OBSERVATION_SIZE:
            raise ValueError(
                f"{path} takes {shape[-1]} inputs, but the control loop builds {OBSERVATION_SIZE}. Retrain it."
            )
        self.path = path
        # Warm up lazy ORT arena allocation here, before mlockall / gc.freeze on the RT thread (tk1-ctrl-15).
        self.act(np.zeros(OBSERVATION_SIZE, dtype=np.float32))

    def act(self, observation: np.ndarray) -> np.ndarray:
        action = self._session.run(None, {"observation": observation[None, :].astype(np.float32)})[0][0]
        if action.shape != (len(LEG_JOINTS),):
            raise ValueError(f"policy returned {action.shape}, expected {len(LEG_JOINTS)} leg actions")
        return action
