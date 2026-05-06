#============================================================
# real_third_party_env.py
"""
真实第三方环境适配示例

场景：假设有一个真实的第三方仿真服务器（如 C++ 编写的物理仿真器）
通过 TCP Socket 进行通信，服务器已经运行在 localhost:9999

这是一个真实的生产环境适配示例
"""
import socket
import numpy as np
import struct
import logging
from typing import Tuple, Dict
from pathlib import Path

from .base_external_env import BaseExternalEnv


class RealThirdPartyEnv(BaseExternalEnv):
    """
    真实第三方环境适配

    适用场景：
    - 第三方提供了现成的仿真服务器
    - 通过 TCP Socket 通信
    - 服务器已实现物理仿真、奖励计算等逻辑

    通信协议（假设）：
    1. 客户端连接 → 服务器发送协议版本
    2. 客户端发送 RESET 命令 → 服务器重置仿真并发送初始状态
    3. 客户端发送 ACTION 命令 → 服务器执行仿真并发送结果
    """

    # 协议命令定义
    CMD_HANDSHAKE = 0
    CMD_RESET = 1
    CMD_STEP = 2
    CMD_CLOSE = 3

    def __init__(
        self,
        host: str = "localhost",
        port: int = 9999,
        state_dim: int = 8,
        action_dim: int = 2,
        timeout: float = 30.0,
        max_retries: int = 3
    ):
        """
        初始化真实第三方环境

        Args:
            host: 第三方服务器地址
            port: 第三方服务器端口
            state_dim: 状态维度（根据第三方文档确定）
            action_dim: 动作维度（根据第三方文档确定）
            timeout: Socket 超时时间
            max_retries: 连接失败时的最大重试次数
        """
        super().__init__(
            state_dim=state_dim,
            action_dim=action_dim,
            action_range=(-1.0, 1.0)
        )

        self.host = host
        self.port = port
        self.timeout = timeout
        self.max_retries = max_retries

        # Socket 连接
        self.socket = None
        self.connected = False

        # 协议缓冲区大小计算
        # 每个 float 4 字节，int 4 字节
        self.buffer_size = state_dim * 4 + 4 + 4 + 4  # state + reward + done + terminated

        # 配置日志
        self.logger = logging.getLogger(f"RealThirdPartyEnv({host}:{port})")

    def _connect(self):
        """
        连接到第三方服务器

        在首次 reset() 时自动调用
        实现握手协议
        """
        for attempt in range(self.max_retries):
            try:
                # 创建 Socket
                self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.socket.settimeout(self.timeout)

                # 连接服务器
                self.logger.info(f"正在连接服务器 {self.host}:{self.port} (尝试 {attempt + 1}/{self.max_retries})")
                self.socket.connect((self.host, self.port))

                # 发送握手命令
                handshake_msg = struct.pack('i', self.CMD_HANDSHAKE)
                self.socket.sendall(handshake_msg)

                # 接收服务器响应（假设返回协议版本号）
                response = self._recv_all(4)
                protocol_version = struct.unpack('i', response)[0]

                self.logger.info(f"成功连接到服务器，协议版本: {protocol_version}")
                self.connected = True
                return

            except socket.error as e:
                self.logger.error(f"连接失败 (尝试 {attempt + 1}/{self.max_retries}): {e}")
                if self.socket:
                    self.socket.close()
                    self.socket = None

                if attempt == self.max_retries - 1:
                    raise ConnectionError(
                        f"无法连接到第三方服务器 {self.host}:{self.port}\n"
                        f"请确认：\n"
                        f"  1. 服务器是否已启动\n"
                        f"  2. 地址和端口是否正确\n"
                        f"  3. 防火墙是否允许连接\n"
                        f"  4. 网络是否通畅"
                    )

    def _disconnect(self):
        """
        断开与服务器的连接

        在环境关闭时自动调用
        发送关闭命令，优雅断开
        """
        if self.socket and self.connected:
            try:
                # 发送关闭命令
                close_msg = struct.pack('i', self.CMD_CLOSE)
                self.socket.sendall(close_msg)
                self.logger.info("已发送关闭命令到服务器")

                # 关闭 Socket
                self.socket.close()
                self.logger.info("已断开与服务器的连接")

            except socket.error as e:
                self.logger.warning(f"断开连接时出错: {e}")
            finally:
                self.socket = None
                self.connected = False

    def _reset_system(self):
        """
        重置第三方仿真系统

        向服务器发送 RESET 命令，获取初始状态
        """
        if not self.connected or not self.socket:
            raise RuntimeError("未连接到服务器，请先调用 _connect()")

        try:
            # 发送 RESET 命令
            reset_msg = struct.pack('i', self.CMD_RESET)
            self.socket.sendall(reset_msg)
            self.logger.debug("已发送 RESET 命令")

            # 接收初始状态
            state_data = self._recv_all(self.state_dim * 4)
            initial_state = struct.unpack(f'{self.state_dim}f', state_data)

            self.logger.debug(f"收到初始状态: {initial_state}")
            return np.array(initial_state, dtype=np.float32)

        except socket.error as e:
            raise RuntimeError(f"重置系统失败: {e}")

    def _get_state(self) -> np.ndarray:
        """
        获取当前状态

        从服务器读取当前状态
        （注意：这里假设服务器会返回当前状态，实际协议可能不同）

        Returns:
            state: numpy array, shape (state_dim,)
        """
        if not self.connected or not self.socket:
            raise RuntimeError("未连接到服务器")

        try:
            # 发送获取状态命令（如果协议支持）
            # 有些协议可能不需要这个命令，状态在 step 后自动返回

            # 这里假设需要发送查询命令
            query_state_msg = struct.pack('i', 4)  # 假设 4 是查询状态命令
            self.socket.sendall(query_state_msg)

            # 接收状态数据
            state_data = self._recv_all(self.state_dim * 4)
            state = struct.unpack(f'{self.state_dim}f', state_data)

            return np.array(state, dtype=np.float32)

        except socket.error as e:
            raise RuntimeError(f"获取状态失败: {e}")

    def _execute_action(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        执行动作

        将动作发送给第三方服务器，执行仿真步，获取结果

        Args:
            action: numpy array, shape (action_dim,)

        Returns:
            next_state: numpy array, shape (state_dim,)
            reward: float
            done: bool
            terminated: bool
            info: dict
        """
        if not self.connected or not self.socket:
            raise RuntimeError("未连接到服务器")

        try:
            # 1. 发送 STEP 命令
            cmd_msg = struct.pack('i', self.CMD_STEP)

            # 2. 发送动作数据
            action_data = struct.pack(f'{self.action_dim}f', *action.tolist())

            # 一次性发送命令 + 动作
            self.socket.sendall(cmd_msg + action_data)
            self.logger.debug(f"已发送动作: {action}")

            # 3. 接收结果
            result_data = self._recv_all(self.buffer_size)

            # 4. 解包数据
            offset = 0

            # 解包状态
            state_bytes = result_data[offset:offset + self.state_dim * 4]
            next_state = struct.unpack(f'{self.state_dim}f', state_bytes)
            offset += self.state_dim * 4

            # 解包奖励
            reward_bytes = result_data[offset:offset + 4]
            reward = struct.unpack('f', reward_bytes)[0]
            offset += 4

            # 解包 done
            done_bytes = result_data[offset:offset + 4]
            done = struct.unpack('i', done_bytes)[0] != 0
            offset += 4

            # 解包 terminated
            terminated_bytes = result_data[offset:offset + 4]
            terminated = struct.unpack('i', terminated_bytes)[0] != 0

            # 转换为 numpy array
            next_state = np.array(next_state, dtype=np.float32)

            self.logger.debug(
                f"收到结果: state={next_state[:3]}..., reward={reward:.3f}, "
                f"done={done}, terminated={terminated}"
            )

            # 构造 info
            info = {
                "host": self.host,
                "port": self.port,
                "action_raw": action.tolist(),
            }

            return next_state, float(reward), bool(done), bool(terminated), info

        except socket.error as e:
            raise RuntimeError(f"执行动作失败: {e}")

    def _recv_all(self, size: int) -> bytes:
        """
        接收指定长度的数据

        Socket 可能分多次接收，需要循环接收直到收满

        Args:
            size: 要接收的字节数

        Returns:
            接收到的完整数据
        """
        data = b''
        while len(data) < size:
            packet = self.socket.recv(size - len(data))
            if not packet:
                raise ConnectionError(
                    f"连接已断开（期望接收 {size} 字节，实际接收 {len(data)} 字节）\n"
                    f"请检查第三方服务器是否正常运行"
                )
            data += packet
        return data


class RealThirdPartyEnvWithLogging(RealThirdPartyEnv):
    """
    带详细日志的第三方环境

    用于调试和监控第三方服务器的通信过程
    """

    def __init__(self, *args, log_communication: bool = True, **kwargs):
        """
        Args:
            log_communication: 是否记录所有通信细节
        """
        super().__init__(*args, **kwargs)
        self.log_communication = log_communication

        # 配置更详细的日志
        if log_communication:
            handler = logging.StreamHandler()
            handler.setLevel(logging.DEBUG)
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.DEBUG)

    def _execute_action(self, action: np.ndarray):
        """重写以添加通信日志"""
        if self.log_communication:
            self.logger.info(f"→ 发送动作: {action}")

        result = super()._execute_action(action)

        if self.log_communication:
            next_state, reward, done, terminated, info = result
            self.logger.info(
                f"← 收到结果: reward={reward:.4f}, done={done}, "
                f"state[:3]={next_state[:3]}"
            )

        return result

# END OF FILE

