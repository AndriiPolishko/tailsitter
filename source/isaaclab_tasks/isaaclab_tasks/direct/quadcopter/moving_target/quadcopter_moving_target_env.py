# Quadcopter that follows a MOVING target.
#
# Built on top of Isaac Lab's built-in QuadcopterEnv (Isaac Lab 3.0).
# We reuse the same Crazyflie drone, scene and physics; we only change:
#   1. the target now moves along a randomized circle (with a small up/down bob),
#   2. the drone also observes the target's velocity,
#   3. the reward no longer punishes speed; it rewards matching the target's velocity.
#
# Put this file (and quadcopter_moving_target_env_cfg.py) in the same folder as quadcopter_env.py.

from __future__ import annotations

import math

import torch
import warp as wp

from isaaclab.utils.math import subtract_frame_transforms

try:  # name in recent Isaac Lab versions
    from isaaclab.utils.math import quat_apply_inverse
except ImportError:  # older name, just in case
    from isaaclab.utils.math import quat_rotate_inverse as quat_apply_inverse

from ..quadcopter_env import QuadcopterEnv
from .quadcopter_moving_target_env_cfg import QuadcopterMovingTargetEnvCfg  # noqa: F401


class QuadcopterMovingTargetEnv(QuadcopterEnv):
    cfg: QuadcopterMovingTargetEnvCfg

    def __init__(self, cfg: QuadcopterMovingTargetEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        n, dev = self.num_envs, self.device

        # per-environment description of the target's path
        self._target_center_w = torch.zeros(n, 3, device=dev)
        self._target_radius = torch.ones(n, device=dev)
        self._target_omega = torch.ones(n, device=dev)  # angular speed (rad/s), sign = direction
        self._target_phase = torch.zeros(n, device=dev)
        self._target_vel_w = torch.zeros(n, 3, device=dev)

        # replace the logging buckets with our own reward terms
        self._episode_sums = {
            key: torch.zeros(n, dtype=torch.float, device=dev) for key in ["tracking", "vel_match", "ang_vel"]
        }

    # ------------------------------------------------------------------
    # Target motion
    # ------------------------------------------------------------------
    def _update_target(self):
        """Move every target to where it should be at the current time of its episode."""
        t = self.episode_length_buf.float() * self.step_dt
        angle = self._target_omega * t + self._target_phase
        r = self._target_radius
        bob_angle = self.cfg.target_bob_freq * t
        a = self.cfg.target_bob_amplitude

        self._desired_pos_w[:, 0] = self._target_center_w[:, 0] + r * torch.cos(angle)
        self._desired_pos_w[:, 1] = self._target_center_w[:, 1] + r * torch.sin(angle)
        self._desired_pos_w[:, 2] = self._target_center_w[:, 2] + a * torch.sin(bob_angle)

        self._target_vel_w[:, 0] = -r * self._target_omega * torch.sin(angle)
        self._target_vel_w[:, 1] = r * self._target_omega * torch.cos(angle)
        self._target_vel_w[:, 2] = a * self.cfg.target_bob_freq * torch.cos(bob_angle)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        # this is the first method Isaac Lab calls after each physics step,
        # so it's a convenient place to advance the target
        self._update_target()
        return super()._get_dones()

    # ------------------------------------------------------------------
    # What the drone "sees"
    # ------------------------------------------------------------------
    def _get_observations(self) -> dict:
        pos_w = self._robot.data.root_pos_w.torch
        quat_w = self._robot.data.root_quat_w.torch
        desired_pos_b, _ = subtract_frame_transforms(pos_w, quat_w, self._desired_pos_w)
        target_vel_b = quat_apply_inverse(quat_w, self._target_vel_w)
        obs = torch.cat(
            [
                self._robot.data.root_lin_vel_b.torch,  # my velocity
                self._robot.data.root_ang_vel_b.torch,  # how fast I'm rotating
                self._robot.data.projected_gravity_b.torch,  # which way is down (my tilt)
                desired_pos_b,  # where the target is, relative to me
                target_vel_b,  # how the target is moving, relative to my orientation
            ],
            dim=-1,
        )
        return {"policy": obs}

    # ------------------------------------------------------------------
    # Reward
    # ------------------------------------------------------------------
    def _get_rewards(self) -> torch.Tensor:
        distance = torch.linalg.norm(self._desired_pos_w - self._robot.data.root_pos_w.torch, dim=1)
        tracking = 1.0 - torch.tanh(distance / 0.8)
        vel_error = torch.sum(torch.square(self._robot.data.root_lin_vel_w.torch - self._target_vel_w), dim=1)
        ang_vel = torch.sum(torch.square(self._robot.data.root_ang_vel_b.torch), dim=1)

        rewards = {
            "tracking": tracking * self.cfg.track_reward_scale * self.step_dt,
            "vel_match": vel_error * self.cfg.vel_match_reward_scale * self.step_dt,
            "ang_vel": ang_vel * self.cfg.ang_vel_reward_scale * self.step_dt,
        }
        reward = torch.sum(torch.stack(list(rewards.values())), dim=0)

        # keeps the built-in "success_rate" metric working
        self._success_step_count += (distance < self.cfg.success_distance_threshold).long()
        for key, value in rewards.items():
            self._episode_sums[key] += value
        return reward

    # ------------------------------------------------------------------
    # Reset: give each environment a new random target path
    # ------------------------------------------------------------------
    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = wp.to_torch(self._robot._ALL_INDICES)
        super()._reset_idx(env_ids)

        k = len(env_ids)
        dev = self.device

        def uniform(low_high):
            return torch.empty(k, device=dev).uniform_(*low_high)

        center = self._terrain.env_origins[env_ids].clone()
        center[:, 2] = uniform(self.cfg.target_height_range)
        self._target_center_w[env_ids] = center

        radius = uniform(self.cfg.target_radius_range)
        speed = uniform(self.cfg.target_speed_range)
        direction = torch.where(torch.rand(k, device=dev) < 0.5, -1.0, 1.0)
        self._target_radius[env_ids] = radius
        self._target_omega[env_ids] = direction * speed / radius
        self._target_phase[env_ids] = uniform((0.0, 2.0 * math.pi))

        self._update_target()