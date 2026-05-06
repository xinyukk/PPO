#============================================================
# base_external_env.py
"""
外部环境基类

用于连接外部系统（如 MATLAB、Unity、C++仿真器、真实硬件等）
通过 Socket、共享内存、API 等方式与外部系统通信
"""
import gymnasium as gym
import numpy as np
from typing import Tuple, Dict, Any, Optional
from abc import ABC, abstractmethod


class BaseExternalEnv(gym.Env, ABC):
    """
    外部环境基类

    子类需要实现以下方法：
    - _connect(): 连接外部系统（可选）
    - _disconnect(): 断开连接（可选）
    - _reset_system(): 重置外部系统（可选）
    - _get_state(): 获取当前状态（必须）
    - _execute_action(): 执行动作并返回结果（必须）

    典型使用流程：
    1. 继承 BaseExternalEnv
    2. 实现 _get_state() 和 _execute_action()
    3. 如果需要持久连接，实现 _connect() 和 _disconnect()
    4. 如果需要特殊重置逻辑，实现 _reset_system()
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        action_range: Tuple[float, float] = (-1.0, 1.0),
        auto_connect: bool = True
    ):
        """
        初始化外部环境

        Args:
            state_dim: 状态维度
            action_dim: 动作维度
            action_range: 动作值范围 (min, max)
            auto_connect: 是否在首次 reset 时自动调用 _connect()
        """
        super().__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.action_range = action_range
        self.auto_connect = auto_connect

        # 定义观测空间和动作空间
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(state_dim,),
            dtype=np.float32
        )

        self.action_space = gym.spaces.Box(
            low=action_range[0],
            high=action_range[1],
            shape=(action_dim,),
            dtype=np.float32
        )

        # 内部状态
        self._connected = False
        self.current_state = None

    # ==================== 子类需要实现的抽象方法 ====================

    @abstractmethod
    def _get_state(self) -> np.ndarray:
        """
        获取当前状态

        从外部系统获取当前状态观测

        Returns:
            state: numpy array, shape (state_dim,)
        """
        raise NotImplementedError("子类必须实现 _get_state() 方法")

    @abstractmethod
    def _execute_action(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        执行动作

        将动作发送给外部系统，获取反馈

        Args:
            action: numpy array, shape (action_dim,)

        Returns:
            next_state: numpy array, shape (state_dim,)
            reward: float
            done: bool
            terminated: bool
            info: dict
        """
        raise NotImplementedError("子类必须实现 _execute_action() 方法")

    # ==================== 子类可选重写的方法 ====================

    def _connect(self):
        """
        连接到外部系统

        在首次 reset() 时自动调用（如果 auto_connect=True）
        子类可以重写此方法以实现特定的连接逻辑
        """
        pass

    def _disconnect(self):
        """
        断开与外部系统的连接

        在环境关闭时自动调用
        子类可以重写此方法以实现特定的断开连接逻辑
        """
        pass

    def _reset_system(self):
        """
        重置外部系统

        在 reset() 时调用
        子类可以重写此方法以实现特定的重置逻辑
        """
        pass

    # ==================== Gymnasium 标准接口 ====================

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """
        重置环境

        Args:
            seed: 随机种子
            options: 额外选项

        Returns:
            observation: 初始观测
            info: 额外信息字典
        """
        super().reset(seed=seed)

        # 自动连接
        if self.auto_connect and not self._connected:
            self._connect()
            self._connected = True

        # 重置外部系统
        self._reset_system()

        # 获取初始状态
        self.current_state = self._get_state()

        return self.current_state.copy(), {}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        执行一步

        Args:
            action: 动作

        Returns:
            next_state: 下一状态
            reward: 奖励
            terminated: 是否自然终止
            truncated: 是否截断
            info: 额外信息
        """
        # 执行动作
        next_state, reward, terminated, truncated, info = self._execute_action(action)

        # 更新当前状态
        self.current_state = next_state

        return next_state.copy(), reward, terminated, truncated, info

    def close(self):
        """
        关闭环境

        断开与外部系统的连接
        """
        if hasattr(self, '_connected') and self._connected:
            self._disconnect()
            self._connected = False
        super().close()

    def __del__(self):
        """
        析构函数

        确保连接被正确关闭
        """
        try:
            self.close()
        except:
            pass  # 析构时忽略所有错误

# END OF FILE

