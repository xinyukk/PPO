#============================================================
# base_wrapper.py
"""
基础环境包装器类，提供观测预处理、奖励塑形、成功判定等通用功能。
"""
import gymnasium as gym
import numpy as np
from typing import Any, List, Dict, Union


class BaseEnvWrapper(gym.Wrapper):
    '''
    基础环境包装器，提供观测标准化、奖励塑形、成功判定接口。
    所有具体环境 Wrapper 应继承此类。
    '''
    def __init__(self, env: gym.Env):
        super().__init__(env)
        self._trajectory = []
        self._episode_reward = 0.0

    def reset(self, **kwargs):
        self._trajectory = []
        self._episode_reward = 0.0
        obs, info = super().reset(**kwargs)
        obs = self._process_obs(obs)
        self._trajectory.append(obs.copy())
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        obs = self._process_obs(obs)
        shaped_reward = self._reward_shaping(obs, action, reward, terminated, truncated)
        self._trajectory.append(obs.copy())
        self._episode_reward += shaped_reward

        info["success"] = self._is_success(self._trajectory, self._episode_reward)
        return obs, shaped_reward, terminated, truncated, info

    def _process_obs(self, obs) -> np.ndarray:
        """
        将任意观测转换为 1D float32 numpy array
        子类可以重写此方法以实现特定的观测预处理
        """
        if isinstance(obs, dict):
            # 按 key 排序后拼接，保证确定性
            parts = [self._process_obs(obs[k]) for k in sorted(obs.keys())]
            return np.concatenate(parts, axis=-1).astype(np.float32)
        elif isinstance(obs, np.ndarray):
            return obs.astype(np.float32).flatten()
        elif np.isscalar(obs):
            return np.array([obs], dtype=np.float32)
        else:
            raise NotImplementedError(f"不支持的观测类型: {type(obs)}")

    def _reward_shaping(self, obs: np.ndarray, action: np.ndarray, reward: float, terminated: bool, truncated: bool) -> float:
        """
        奖励塑形函数
        子类可重写此方法以实现特定的奖励塑形
        """
        return reward

    def _is_success(self, trajectory: List[np.ndarray], total_reward: float) -> bool:
        """
        成功判定函数
        子类可重写此方法以定义成功条件
        """
        return False

# END OF FILE

