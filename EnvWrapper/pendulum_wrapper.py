#============================================================
# pendulum_wrapper.py
"""
Pendulum-v1 环境包装器
- 倒立摆任务：通过控制力矩让摆杆保持直立
- 观测：[cos(theta), sin(theta), theta_dot]
- 动作：连续力矩值 [-2, 2]
- 目标：让摆杆保持直立（theta=0）且角速度为0
"""
import gymnasium as gym
import numpy as np
from typing import List
from .base_wrapper import BaseEnvWrapper


class PendulumWrapper(BaseEnvWrapper):
    """
    Pendulum-v1 环境包装器

    特点：
    - 最简单的连续动作环境（1维动作）
    - 目标：让摆杆直立并静止
    - 奖励：原始为负值，越大越好（越接近0越好）
    """

    def _reward_shaping(self, obs: np.ndarray, action: np.ndarray, reward: float, terminated: bool, truncated: bool) -> float:
        """
        奖励塑形：
        - 原始奖励已经是合理的（考虑角度、角速度、力矩）
        - 可以添加额外的奖励来加速学习
        """
        # obs: [cos(theta), sin(theta), theta_dot]
        # theta 是与垂直方向的夹角（0 = 直立）
        cos_theta, sin_theta, theta_dot = obs

        # 1. 角度误差（稠密主项）
        # 角度奖励: 直立时 cosθ=1 → 奖励+1；倒悬 cosθ=-1 → 奖励0
        angle_reward = (cos_theta + 1.0) / 2.0   # 范围 [0, 1]
        # 为防止单步过大，先映射到 [0, 0.2]
        angle_reward = 0.2 * angle_reward       # 范围 [0, 0.2]

        # 2. 角速度惩罚（鼓励稳定）
        # 惩罚: 角速度过大不利于稳定, 最大惩罚 -0.05
        speed_penalty = -0.01 * min(abs(theta_dot), 5.0)   # 范围 [-0.05, 0]

        # 3. 动作力矩惩罚（鼓励节能，但轻微）
        u = action[0]
        action_penalty = -0.0025 * (u ** 2)                # 范围 [-0.01, 0]

        # 4. 稠密奖励总和（每步）
        dense_reward = angle_reward + speed_penalty + action_penalty
        # 此时 dense_reward 范围大约在 [-0.07, 0.2]

        # 5. 稀疏奖励（成功到达直立且保持）
        # 判断直立: 角度误差 < 15° （即 cosθ > 0.966）
        sparse_bonus = 0.0
        if cos_theta > 0.966:
            # 如果进入直立状态，每一步都给一个小奖励，鼓励维持
            sparse_bonus = 0.05   # 每步额外 +0.05

        # 可选：终局额外大额稀疏奖励（若最终在直立附近）
        terminal_bonus = 0.0
        if terminated and cos_theta > 0.966:
            terminal_bonus = 1.0

        total_reward = dense_reward + sparse_bonus + terminal_bonus

        return total_reward

    def _is_success(self, trajectory: List[np.ndarray], total_reward: float) -> bool:
        """
        成功判定：
        - Pendulum没有明确的成功/失败状态
        - 可以定义一个阈值，比如episode平均奖励 > -200
        """
        return total_reward > -25
        # 计算episode平均奖励
        # if len(trajectory) > 0:
        #     # avg_reward = total_reward / len(trajectory)
        #     # 如果平均奖励 > -200，认为基本成功
        #     return avg_reward > -25
        # return False

# END OF FILE

