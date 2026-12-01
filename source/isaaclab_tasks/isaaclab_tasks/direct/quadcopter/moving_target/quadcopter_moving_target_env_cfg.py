# Settings for the moving-target quadcopter task.
#
# This file is kept separate from the environment code on purpose: Isaac Lab 3.0 loads
# the settings BEFORE the simulator starts, so this file must only import light-weight
# config modules (no simulation code), exactly like the built-in quadcopter_env_cfg.py.

from __future__ import annotations

from isaaclab.utils.configclass import configclass

from ..quadcopter_env_cfg import QuadcopterEnvCfg


@configclass
class QuadcopterMovingTargetEnvCfg(QuadcopterEnvCfg):
    """Settings for the moving-target task. Tweak these numbers to make the task easier/harder."""

    # longer episodes so you can watch the drone chase the target
    episode_length_s = 20.0

    # 12 original observations + 3 for the target velocity
    observation_space = 15

    # --- target path (a circle around each environment's origin) ---
    target_radius_range = (0.5, 1.2)  # meters
    target_speed_range = (0.3, 1.0)  # meters / second along the circle
    target_height_range = (0.8, 1.3)  # meters above the ground
    target_bob_amplitude = 0.2  # meters of up/down motion
    target_bob_freq = 0.5  # radians / second for the up/down motion

    # --- reward weights ---
    track_reward_scale = 15.0  # being close to the target (positive = good)
    vel_match_reward_scale = -0.05  # moving at a different velocity than the target (negative = penalty)
    ang_vel_reward_scale = -0.01  # spinning/wobbling (negative = penalty)