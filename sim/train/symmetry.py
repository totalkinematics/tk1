"""Left-right mirror of the policy's observation and action, from the joint table in spec.robot.

Mirroring the robot through its XZ plane swaps the left and right legs. A pitch joint turns the same way
on both sides, a roll or yaw joint the opposite way. The command and IMU vectors mirror as vectors
(gravity, linear velocity) or as pseudovectors (angular velocity, yaw rate). The gait clock shifts by half a
stride, which swaps which foot is due to swing: its sin and cos change sign.
"""

from __future__ import annotations

import numpy as np

from spec.robot import LEG_JOINTS, Y

_INDEX = {j.name: i for i, j in enumerate(LEG_JOINTS)}
JOINT_PERMUTATION = np.array(
    [
        _INDEX[j.name.replace("left_", "R_").replace("right_", "left_").replace("R_", "right_")]
        for j in LEG_JOINTS
    ]
)
JOINT_SIGN = np.array([1.0 if j.axis == Y else -1.0 for j in LEG_JOINTS])
N = len(LEG_JOINTS)

COMMAND_SIGN = np.array([1.0, -1.0, -1.0])
GYRO_SIGN = np.array([-1.0, 1.0, -1.0])
GRAVITY_SIGN = np.array([1.0, -1.0, 1.0])


def mirror_joints(values: np.ndarray) -> np.ndarray:
    return values[..., JOINT_PERMUTATION] * JOINT_SIGN


def mirror_observation(observation: np.ndarray) -> np.ndarray:
    o = observation
    return np.concatenate(
        [
            o[..., 0:3] * COMMAND_SIGN,
            o[..., 3:6] * GYRO_SIGN,
            o[..., 6:9] * GRAVITY_SIGN,
            mirror_joints(o[..., 9 : 9 + N]),
            mirror_joints(o[..., 9 + N : 9 + 2 * N]),
            mirror_joints(o[..., 9 + 2 * N : 9 + 3 * N]),
            -o[..., 9 + 3 * N : 9 + 3 * N + 2],
        ],
        axis=-1,
    )


mirror_action = mirror_joints
