# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Quacopter environment.
"""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="Isaac-Quadcopter-Direct-v0",
    entry_point=f"{__name__}.quadcopter_env:QuadcopterEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.quadcopter_env_cfg:QuadcopterEnvCfg",
        "rl_games_cfg_entry_point": f"{agents.__name__}:rl_games_ppo_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:QuadcopterPPORunnerCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
    },
)

# --- Moving-target variant (same drone and agent settings as the original) ---
_base_kwargs = dict(gym.spec("Isaac-Quadcopter-Direct-v0").kwargs)
_base_kwargs["env_cfg_entry_point"] = f"{__name__}.moving_target.quadcopter_moving_target_env_cfg:QuadcopterMovingTargetEnvCfg"
gym.register(
    id="Isaac-Quadcopter-MovingTarget-Direct-v0",
    entry_point=f"{__name__}.moving_target.quadcopter_moving_target_env:QuadcopterMovingTargetEnv",
    disable_env_checker=True,
    kwargs=_base_kwargs,
)