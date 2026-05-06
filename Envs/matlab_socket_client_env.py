#============================================================
# matlab_socket_client_env.py
"""
MATLAB Socket 客户端环境

通过 Socket 连接到 MATLAB 服务器，实现与 MATLAB/Simulink 的交互
Python 作为客户端，主动连接到 MATLAB 服务器
"""
import socket
import json
import logging
from typing import Tuple, Dict, Optional
from pathlib import Path
import numpy as np
from .base_external_env import BaseExternalEnv


class MatlabSocketClientEnv(BaseExternalEnv):
    """
    MATLAB Socket 客户端环境

    通信协议：
    - MATLAB → Python: {"state": float/array, "reward": float, "done": 0/1, "prev_action": float}
    - Python → MATLAB: {"action": float}

    使用场景：
    1. MATLAB/Simulink 作为环境运行在服务器模式
    2. Python 训练算法作为客户端连接
    3. 每步交互：MATLAB 发送状态/奖励 → Python 计算动作 → 返回给 MATLAB
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 5000,
        state_dim: int = 1,
        action_dim: int = 1,
        action_range: Tuple[float, float] = (-1.0, 1.0),
        timeout: float = 30.0,
        retry_times: int = 3,
        buffer_size: int = 4096
    ):
        """
        初始化 MATLAB Socket 客户端环境

        Args:
            host: MATLAB 服务器地址
            port: MATLAB 服务器端口
            state_dim: 状态维度
            action_dim: 动作维度
            action_range: 动作值范围 (min, max)
            timeout: Socket 超时时间（秒）
            retry_times: 连接失败时的重试次数
            buffer_size: 接收缓冲区大小（字节）
        """
        super().__init__(
            state_dim=state_dim,
            action_dim=action_dim,
            action_range=action_range,
            auto_connect=True
        )

        self.host = host
        self.port = port
        self.timeout = timeout
        self.retry_times = retry_times
        self.buffer_size = buffer_size

        # Socket 连接对象
        self.socket_client: Optional[socket.socket] = None
        self.socket_file: Optional[object] = None

        # 配置日志
        self.logger = logging.getLogger(__name__)

        # 内部状态追踪
        self.last_action: Optional[float] = None

    def _connect(self) -> None:
        """
        连接到 MATLAB 服务器

        在首次 reset() 时自动调用
        """
        for attempt in range(self.retry_times):
            try:
                # 创建 TCP Socket
                self.socket_client = socket.socket(
                    socket.AF_INET,
                    socket.SOCK_STREAM
                )
                self.socket_client.setsockopt(
                    socket.IPPROTO_TCP,
                    socket.TCP_NODELAY,
                    1
                )
                self.socket_client.settimeout(self.timeout)

                # 连接到服务器
                self.socket_client.connect((self.host, self.port))

                # 包装成文件对象，便于按行读写
                self.socket_file = self.socket_client.makefile(
                    mode="rwb",
                    buffering=0
                )

                self.logger.info(
                    f"成功连接到 MATLAB 服务器 {self.host}:{self.port}"
                )
                return

            except socket.error as e:
                self.logger.warning(
                    f"连接失败（尝试 {attempt + 1}/{self.retry_times}）: {e}"
                )

                # 如果是最后一次尝试，抛出异常
                if attempt == self.retry_times - 1:
                    raise ConnectionError(
                        f"无法连接到 MATLAB 服务器 {self.host}:{self.port}"
                    )

                # 如果不是最后一次尝试，清理失败的连接准备重试
                if self.socket_client:
                    try:
                        self.socket_client.close()
                    except socket.error:
                        pass
                    self.socket_client = None

    def _disconnect(self) -> None:
        """
        断开与 MATLAB 服务器的连接

        在环境关闭时自动调用
        """
        # 关闭文件对象
        if self.socket_file:
            try:
                self.socket_file.close()
            except socket.error as e:
                self.logger.error(f"关闭 socket 文件对象失败: {e}")
            finally:
                self.socket_file = None

        # 关闭 Socket
        if self.socket_client:
            try:
                self.socket_client.close()
                self.logger.info(
                    f"已断开与 MATLAB 服务器 {self.host}:{self.port} 的连接"
                )
            except socket.error as e:
                self.logger.error(f"断开连接时出错: {e}")
            finally:
                self.socket_client = None

    def _reset_system(self) -> None:
        """
        重置 MATLAB 系统

        向 MATLAB 发送重置命令（如果支持）
        当前版本先 pass 占位
        """
        # TODO: 实现 MATLAB 端的重置协议
        pass

    def _send_action(self, action: np.ndarray) -> None:
        """
        发送动作到 MATLAB

        Args:
            action: numpy array, shape (action_dim,)
        """
        if not self.socket_file:
            raise RuntimeError("未连接到 MATLAB 服务器")

        try:
            # 提取动作值（如果 action_dim=1，取标量；否则取数组）
            if self.action_dim == 1:
                action_value = float(action[0])
            else:
                action_value = action.tolist()

            # 构造 JSON 消息
            message = {
                "action": action_value
            }

            # 发送：序列化为 JSON → 编码为 UTF-8 → 添加换行符
            out_message = json.dumps(message).encode("utf-8") + b"\n"
            self.socket_file.write(out_message)
            self.socket_file.flush()

            self.logger.debug(f"发送动作: {action_value}")

        except (socket.error, json.JSONDecodeError) as e:
            raise RuntimeError(f"发送动作失败: {e}")

    def _receive_feedback(self) -> Tuple[np.ndarray, float, bool, bool]:
        """
        从 MATLAB 接收反馈信息

        Returns:
            next_state: numpy array, shape (state_dim,)
            reward: float
            done: bool
            terminated: bool
        """
        if not self.socket_file:
            raise RuntimeError("未连接到 MATLAB 服务器")

        try:
            # 按行读取 JSON 消息（阻塞直到收到换行符）
            line = self.socket_file.readline()

            if not line:
                raise ConnectionError("MATLAB 服务器断开连接")

            # 解析 JSON
            message = json.loads(line.decode("utf-8"))

            # 提取数据
            state_data = message["state"]

            # 处理状态数据（支持标量或数组）
            if isinstance(state_data, (int, float)):
                state = np.array([float(state_data)], dtype=np.float32)
            elif isinstance(state_data, list):
                state = np.array(state_data, dtype=np.float32)
            else:
                raise ValueError(f"不支持的状态数据类型: {type(state_data)}")

            # 验证状态维度
            if state.shape[0] != self.state_dim:
                self.logger.warning(
                    f"状态维度不匹配：期望 {self.state_dim}，收到 {state.shape[0]}"
                )

            reward = float(message["reward"])
            done = int(message["done"]) != 0
            terminated = done  # 简化处理，假设 done 就是 terminated

            self.logger.debug(
                f"接收反馈: state={state}, reward={reward}, done={done}"
            )

            return state, reward, done, terminated

        except (socket.error, json.JSONDecodeError, KeyError) as e:
            raise RuntimeError(f"接收反馈失败: {e}")

    def _get_state(self) -> np.ndarray:
        """
        获取当前状态（首次 reset 时调用）

        Returns:
            state: numpy array, shape (state_dim,)
        """
        if not self.socket_file:
            raise RuntimeError("未连接到 MATLAB 服务器")

        try:
            # 读取初始状态
            line = self.socket_file.readline()

            if not line:
                raise ConnectionError("MATLAB 服务器断开连接")

            # 解析 JSON
            message = json.loads(line.decode("utf-8"))

            # 提取状态
            state_data = message["state"]

            # 处理状态数据
            if isinstance(state_data, (int, float)):
                state = np.array([float(state_data)], dtype=np.float32)
            elif isinstance(state_data, list):
                state = np.array(state_data, dtype=np.float32)
            else:
                raise ValueError(f"不支持的状态数据类型: {type(state_data)}")

            self.logger.debug(f"获取初始状态: {state}")

            return state

        except (socket.error, json.JSONDecodeError, KeyError) as e:
            raise RuntimeError(f"获取状态失败: {e}")

    def _execute_action(
        self,
        action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        执行动作

        将动作发送给 MATLAB，获取反馈

        Args:
            action: numpy array, shape (action_dim,)

        Returns:
            next_state: numpy array, shape (state_dim,)
            reward: float
            terminated: bool
            truncated: bool
            info: dict
        """
        # 发送动作
        self._send_action(action)

        # 保存动作（用于下次反馈）
        if self.action_dim == 1:
            self.last_action = float(action[0])
        else:
            self.last_action = action.tolist()

        # 接收反馈
        next_state, reward, done, terminated = self._receive_feedback()

        # 简化处理：truncated = False
        truncated = False

        # 构造 info 字典
        info = {
            "last_action": self.last_action
        }

        return next_state, reward, terminated, truncated, info

    def close(self) -> None:
        """
        关闭环境
        """
        try:
            self._disconnect()
        except Exception as e:
            self.logger.error(f"关闭环境时出错: {e}")
        finally:
            super().close()


class TestMatlabSocketEnv(BaseExternalEnv):
    """
    测试用 MATLAB Socket 环境（不需要真实 MATLAB 服务器）

    用于演示和测试，内部模拟 MATLAB 服务器行为
    """

    def __init__(
        self,
        state_dim: int = 1,
        action_dim: int = 1
    ):
        """
        初始化测试环境

        Args:
            state_dim: 状态维度
            action_dim: 动作维度
        """
        super().__init__(
            state_dim=state_dim,
            action_dim=action_dim
        )

        # 内部模拟状态
        self.internal_state = np.zeros(state_dim, dtype=np.float32)
        self.step_count = 0
        self.max_steps = 100

        # 配置日志
        self.logger = logging.getLogger(__name__)

    def _connect(self) -> None:
        """模拟连接"""
        self.logger.info("测试环境：已连接")

    def _disconnect(self) -> None:
        """模拟断开连接"""
        self.logger.info("测试环境：已断开连接")

    def _reset_system(self) -> None:
        """重置内部状态"""
        self.internal_state = np.random.randn(self.state_dim).astype(np.float32) * 0.1
        self.step_count = 0
        self.logger.info("测试环境：已重置")

    def _get_state(self) -> np.ndarray:
        """
        获取当前状态

        简单的线性动力学模型
        """
        return self.internal_state.copy()

    def _execute_action(
        self,
        action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        执行动作

        简单的模拟动力学：
        - 状态根据动作线性变化
        - 奖励与状态的负范数相关（目标趋向原点）
        """
        # 更新状态（简单线性动力学 + 噪声）
        actual_action_dim = min(self.action_dim, self.state_dim)
        noise = np.random.randn(self.state_dim).astype(np.float32) * 0.01

        # 只更新前 actual_action_dim 维
        self.internal_state[:actual_action_dim] += action[:actual_action_dim] * 0.1
        self.internal_state += noise

        # 计算奖励（越接近原点奖励越高）
        reward = -np.linalg.norm(self.internal_state) * 0.1

        # 更新步数
        self.step_count += 1

        # 判断是否结束
        terminated = False
        truncated = self.step_count >= self.max_steps

        info = {
            "step_count": self.step_count,
            "distance_to_origin": float(np.linalg.norm(self.internal_state))
        }

        return self.internal_state.copy(), reward, terminated, truncated, info

# END OF FILE

