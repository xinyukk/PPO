#============================================================
# socket_example_env.py
"""
Socket 连接的外部环境示例

演示如何使用 BaseExternalEnv 创建一个通过 Socket 与外部服务器通信的环境
"""
import socket
import numpy as np
import struct
from typing import Tuple, Dict
from .base_external_env import BaseExternalEnv


class SocketExampleEnv(BaseExternalEnv):
    """
    Socket 外部环境示例

    场景：假设有一个外部仿真服务器（用 C++/Unity/MATLAB 等实现）
    通过 TCP Socket 进行通信：
    1. Python 客户端发送动作给服务器
    2. 服务器执行仿真并返回状态、奖励等信息

    通信协议（示例）：
    - 客户端发送：动作数据（action_dim 个 float）
    - 服务器返回：状态（state_dim 个 float）+ 奖励（1 个 float）+ done（1 个 int）+ terminated（1 个 int）
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 9999,
        state_dim: int = 8,
        action_dim: int = 2,
        timeout: float = 10.0,
        retry_times: int = 3
    ):
        """
        初始化 Socket 外部环境

        Args:
            host: 服务器地址
            port: 服务器端口
            state_dim: 状态维度
            action_dim: 动作维度
            timeout: Socket 超时时间（秒）
            retry_times: 连接失败时的重试次数
        """
        super().__init__(state_dim=state_dim, action_dim=action_dim)

        self.host = host
        self.port = port
        self.timeout = timeout
        self.retry_times = retry_times

        # Socket 连接
        self.socket = None
        self.buffer_size = self._calculate_buffer_size()

    def _calculate_buffer_size(self) -> int:
        """
        计算接收缓冲区大小

        根据协议：state_dim * 4 (float) + 4 (reward) + 4 (done) + 4 (terminated)
        """
        return self.state_dim * 4 + 4 + 4 + 4

    def _connect(self):
        """
        连接到外部服务器

        在首次 reset() 时自动调用
        """
        for attempt in range(self.retry_times):
            try:
                self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.socket.settimeout(self.timeout)
                self.socket.connect((self.host, self.port))
                print(f"成功连接到服务器 {self.host}:{self.port}")
                return
            except socket.error as e:
                print(f"连接失败（尝试 {attempt + 1}/{self.retry_times}）: {e}")
                if attempt == self.retry_times - 1:
                    raise ConnectionError(f"无法连接到服务器 {self.host}:{self.port}")

    def _disconnect(self):
        """
        断开 Socket 连接

        在环境关闭时自动调用
        """
        if self.socket:
            try:
                self.socket.close()
                print(f"已断开与服务器的连接")
            except socket.error as e:
                print(f"断开连接时出错: {e}")
            finally:
                self.socket = None

    def _reset_system(self):
        """
        重置外部系统

        向服务器发送重置命令（如果支持）
        """
        if self.socket:
            try:
                # 发送重置命令（假设服务器协议中 0 表示重置）
                reset_command = struct.pack('i', 0)
                self.socket.sendall(reset_command)
                print("已发送重置命令到服务器")
            except socket.error as e:
                print(f"发送重置命令失败: {e}")

    def _get_state(self) -> np.ndarray:
        """
        从服务器获取当前状态

        Returns:
            state: numpy array, shape (state_dim,)
        """
        if not self.socket:
            raise RuntimeError("未连接到服务器")

        try:
            # 发送获取状态命令（假设服务器协议中 1 表示获取状态）
            get_state_command = struct.pack('i', 1)
            self.socket.sendall(get_state_command)

            # 接收状态数据
            state_data = self._recv_all(self.state_dim * 4)
            state = struct.unpack(f'{self.state_dim}f', state_data)

            return np.array(state, dtype=np.float32)

        except socket.error as e:
            raise RuntimeError(f"获取状态失败: {e}")

    def _execute_action(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        执行动作

        将动作发送给服务器，获取反馈

        Args:
            action: numpy array, shape (action_dim,)

        Returns:
            next_state: numpy array, shape (state_dim,)
            reward: float
            done: bool
            terminated: bool
            info: dict
        """
        if not self.socket:
            raise RuntimeError("未连接到服务器")

        try:
            # 发送执行动作命令（假设服务器协议中 2 表示执行动作）
            exec_command = struct.pack('i', 2)
            action_data = struct.pack(f'{self.action_dim}f', *action)

            # 发送命令 + 动作数据
            self.socket.sendall(exec_command + action_data)

            # 接收结果
            result_data = self._recv_all(self.buffer_size)

            # 解包数据
            offset = 0
            next_state = struct.unpack(f'{self.state_dim}f', result_data[offset:offset + self.state_dim * 4])
            offset += self.state_dim * 4

            reward = struct.unpack('f', result_data[offset:offset + 4])[0]
            offset += 4

            done = struct.unpack('i', result_data[offset:offset + 4])[0] != 0
            offset += 4

            terminated = struct.unpack('i', result_data[offset:offset + 4])[0] != 0

            next_state = np.array(next_state, dtype=np.float32)

            return next_state, float(reward), bool(done), bool(terminated), {}

        except socket.error as e:
            raise RuntimeError(f"执行动作失败: {e}")

    def _recv_all(self, size: int) -> bytes:
        """
        接收指定长度的数据

        Args:
            size: 要接收的字节数

        Returns:
            接收到的数据
        """
        data = b''
        while len(data) < size:
            packet = self.socket.recv(size - len(data))
            if not packet:
                raise ConnectionError("连接已断开")
            data += packet
        return data


class TestSocketEnv(BaseExternalEnv):
    """
    测试用 Socket 环境（不需要真实服务器）

    用于演示和测试，内部模拟外部系统行为
    """

    def __init__(self, state_dim: int = 4, action_dim: int = 2):
        """
        初始化测试环境

        Args:
            state_dim: 状态维度
            action_dim: 动作维度
        """
        super().__init__(state_dim=state_dim, action_dim=action_dim)

        # 内部模拟状态
        self.internal_state = np.zeros(state_dim, dtype=np.float32)
        self.step_count = 0
        self.max_steps = 100

    def _connect(self):
        """模拟连接"""
        print("测试环境：已连接")

    def _disconnect(self):
        """模拟断开连接"""
        print("测试环境：已断开连接")

    def _reset_system(self):
        """重置内部状态"""
        self.internal_state = np.random.randn(self.state_dim).astype(np.float32) * 0.1
        self.step_count = 0
        print("测试环境：已重置")

    def _get_state(self) -> np.ndarray:
        """
        获取当前状态

        简单的线性动力学模型
        """
        return self.internal_state.copy()

    def _execute_action(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        执行动作

        简单的模拟动力学：
        - 状态根据动作线性变化
        - 奖励与状态的负范数相关（目标趋向原点）
        """
        # 更新状态（简单线性动力学 + 噪声）
        # 确保动作维度与状态前几维匹配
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
        done = truncated

        info = {
            "step_count": self.step_count,
            "distance_to_origin": float(np.linalg.norm(self.internal_state))
        }

        return self.internal_state.copy(), reward, done, terminated, info

# END OF FILE

