#============================================================
# config.py
"""
PPO配置类，用于加载和管理训练配置参数
"""

from dataclasses import dataclass, field
from typing import Optional, Any


@dataclass
class PPOConfig:
    """PPO算法配置类"""

    # 环境参数
    env_name: str = "Pendulum-v1"
    brief_name: str = "Pd-v1"
    seed: int = 42
    dvc: str = "cpu"

    # 环境维度（由代码自动计算）
    state_dim: int = 0
    action_dim: int = 0
    env_kwargs: Optional[dict] = field(default_factory=dict)

    # 训练控制参数
    Max_train_steps: int = 500000
    T_horizon: int = 2048
    eval_interval: int = 5000
    detailed_eval_interval: int = 20000
    save_interval: int = 100000

    # PPO算法参数
    lr: float = 0.0003
    critic_lr: float = 0.0003
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    K_epochs: int = 6
    net_width: int = 64
    batch_size: int = 64

    # 学习率衰减和KL早停参数
    anneal_lr: bool = True
    target_kl: float = 0.03

    # 自适应学习率参数
    adaptive_lr: bool = True
    desired_kl: float = 0.01

    # 探索参数
    entropy_coef: float = 0.0
    entropy_coef_decay: float = 1.0
    l2_reg: float = 0.0

    # 日志和渲染
    write: bool = True
    render: bool = False
    Loadmodel: bool = False
    ModelIdex: str = "best"

    # 日志系统配置
    use_wandb: bool = False
    use_tensorboard: bool = True
    wandb_project: str = "PPO-Training"
    wandb_entity: Optional[str] = None

    # 归一化配置
    normalize_obs: bool = False
    normalize_rewards: bool = False

    # 模型保存目录
    model_dir: str = "./models"
    video_dir: str = "./videos"

    # 设备（由代码自动设置）
    device: Any = None

    def __post_init__(self):
        """初始化后处理，设置设备等"""
        import torch

        if self.device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 根据环境名设置模型保存目录
        if self.model_dir == "./models":
            self.model_dir = f"./models/{self.env_name}"

        if self.video_dir == "./videos":
            self.video_dir = f"./videos/{self.env_name}"

# END OF FILE
