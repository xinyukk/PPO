#============================================================
# bipedalwalker_wrapper.py
"""
BipedalWalker-v3 环境包装器
- 双足行走任务：控制机器人在复杂地形上行走
- 观测：24维（lidar传感器、机体角度、速度等）
- 动作：4维连续动作（髋关节和膝关节的力矩）
- 目标：尽可能快地向右移动，不摔倒
"""
import gymnasium as gym
import numpy as np
from typing import List
from .base_wrapper import BaseEnvWrapper


class BipedalWalkerWrapper(BaseEnvWrapper):
    """
    BipedalWalker-v3 环境包装器

    特点：
    - 复杂地形（坑洞、台阶）
    - 需要保持平衡和前进
    - 奖励：前进速度奖励， penalties for falling
    """

    def _reward_shaping(self, obs: np.ndarray, action: np.ndarray,
                        reward: float, terminated: bool, truncated: bool) -> float:
        # forward_speed = obs[0]
        # tilt_angle = obs[1]
        # angular_vel = obs[2]
        # left_contact = obs[22] > 0.5
        # right_contact = obs[23] > 0.5

        # # 1. 前进奖励（提高系数，让小速度也有明显收益）
        # r_forward = 0.12 * np.clip(forward_speed, 0.0, 3.0)   # 原0.12 → 0.25

        # # # 2. 直立惩罚（降低大倾斜的容忍度，改为平方）
        # # r_upright = -1.0 * (tilt_angle ** 2) - 0.05 * (angular_vel ** 2)

        # # # 3. 能耗惩罚（保持不变）
        # # r_energy = -0.005 * np.sum(np.square(action))

        # # # 4. 双脚着地奖励（仅在速度较高时给，防止静止刷分）
        # # if left_contact and right_contact and forward_speed > 0.8:
        # #     r_standing = 0.01
        # # else:
        # #     r_standing = 0.0

        # # 5. 生存奖励 — 移除固定基底，完全与速度成正比（速度为0时生存奖励=0）
        # # r_survive = 0.02 * np.clip(forward_speed, 0.0, 3.0)   # 速度1 m/s得0.02

        # # 6. 原地惩罚 — 降低强度，避免压制微小移动
        # # if forward_speed < 0.1:
        # #     r_idle_penalty = -0.01   # 原-0.05 → -0.01
        # # else:
        # #     r_idle_penalty = 0.0

        # # 7. 摔倒惩罚 — 大幅降低，让策略愿意尝试
        # terminal_penalty = -2.0 if terminated else 0.0   # 原-5 → -1

        # # total_reward = (r_forward + r_upright + r_energy +
        # #                 r_standing + r_survive + r_idle_penalty +
        # #                 terminal_penalty)
        # total_reward = r_forward  + terminal_penalty
        # 不做clip（保留原始梯度信号）
        return reward
    def _is_success(self, trajectory: List[np.ndarray], total_reward: float) -> bool:
        """
        成功判定：
        - episode结束时奖励 > 300 认为成功
        """
        return total_reward > 300.0

# END OF FILE

