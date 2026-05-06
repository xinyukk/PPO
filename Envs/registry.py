#============================================================
# registry.py
"""
环境注册模块

将所有外部环境注册到 Gymnasium，实现统一的 gym.make() 接口
"""
import gymnasium as gym
from typing import Dict, Any

from .socket_example_env import TestSocketEnv, SocketExampleEnv
from .real_third_party_env import RealThirdPartyEnv, RealThirdPartyEnvWithLogging


def register_environments():
    """
    注册所有外部环境到 Gymnasium

    使用方式：
        gym.make('TestSocket-v0')
        gym.make('RealThirdParty-v0')
    """
    # 注册测试环境（不需要服务器）
    gym.register(
        id='TestSocket-v0',
        entry_point='Envs.socket_example_env:TestSocketEnv',
        kwargs={
            'state_dim': 4,
            'action_dim': 2,
        }
    )

    # 注册 Socket 示例环境（需要真实服务器）
    gym.register(
        id='SocketExample-v0',
        entry_point='Envs.socket_example_env:SocketExampleEnv',
        kwargs={
            'host': 'localhost',
            'port': 9999,
            'state_dim': 8,
            'action_dim': 2,
        }
    )

    # 注册真实第三方环境（需要真实服务器）
    gym.register(
        id='RealThirdParty-v0',
        entry_point='Envs.real_third_party_env:RealThirdPartyEnv',
        kwargs={
            'host': 'localhost',
            'port': 9999,
            'state_dim': 8,
            'action_dim': 2,
            'timeout': 30.0,
            'max_retries': 3,
        }
    )

    # 注册带日志的真实第三方环境
    gym.register(
        id='RealThirdParty-Logging-v0',
        entry_point='Envs.real_third_party_env:RealThirdPartyEnvWithLogging',
        kwargs={
            'host': 'localhost',
            'port': 9999,
            'state_dim': 8,
            'action_dim': 2,
            'timeout': 30.0,
            'max_retries': 3,
            'log_communication': True,
        }
    )


# 自动注册所有环境
register_environments()


# 导出环境 ID 常量
ENV_IDS = {
    'TestSocket': 'TestSocket-v0',
    'SocketExample': 'SocketExample-v0',
    'RealThirdParty': 'RealThirdParty-v0',
    'RealThirdPartyLogging': 'RealThirdParty-Logging-v0',
}

# END OF FILE

