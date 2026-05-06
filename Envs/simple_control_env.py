#============================================================
import numpy as np
from pathlib import Path

from .base_external_env import BaseExternalEnv


class SimpleControlEnv(BaseExternalEnv):
    """
    简单控制环境示例

    模拟一个简单的控制任务：
    - 目标：控制状态趋向原点
    - 状态：4维位置和速度
    - 动作：2维控制力
    - 奖励：与距离负相关
    """

    def __init__(self):
        super().__init__(state_dim=4, action_dim=2)

        # 内部模拟状态
        self.state = None
        self.episode_length = 0
        self.max_episode_length = 100

    def _connect(self):
        """模拟连接外部系统"""
        print("[SimpleControlEnv] 已连接到模拟系统")

    def _disconnect(self):
        """断开连接"""
        print("[SimpleControlEnv] 已断开连接")

    def _reset_system(self):
        """重置模拟器状态"""
        # 随机初始状态
        self.state = np.random.randn(4).astype(np.float32) * 2.0
        self.episode_length = 0
        print(f"[SimpleControlEnv] 系统已重置，初始状态: {self.state}")

    def _get_state(self) -> np.ndarray:
        """获取当前状态"""
        return self.state.copy()

    def _execute_action(self, action: np.ndarray):
        """
        执行动作

        简单的线性动力学：
        - 位置受速度影响
        - 速度受控制力影响
        - 添加随机噪声
        """
        # 简单的物理模型
        position = self.state[:2]
        velocity = self.state[2:]

        # 更新速度（加速度 = 控制力 - 阻尼）
        acceleration = action * 0.5 - velocity * 0.1
        new_velocity = velocity + acceleration * 0.1

        # 更新位置
        new_position = position + new_velocity * 0.1

        # 添加噪声
        noise = np.random.randn(4).astype(np.float32) * 0.01
        self.state = np.concatenate([new_position, new_velocity]) + noise

        # 计算奖励（越接近原点奖励越高）
        distance = np.linalg.norm(position)
        reward = -distance * 0.1

        # 更新步数
        self.episode_length += 1

        # 判断是否结束
        terminated = distance < 0.1  # 到达目标
        truncated = self.episode_length >= self.max_episode_length
        done = terminated or truncated

        info = {
            "distance": float(distance),
            "episode_length": self.episode_length,
            "success": terminated
        }

        return self.state.copy(), reward, done, terminated, info

# END OF FILE

