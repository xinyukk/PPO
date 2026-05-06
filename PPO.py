#============================================================
# PPO.py
"""
PPO算法核心实现，包含以下模块：
- RolloutBuffer: 经验回放缓冲区
- ActorContinuous, Critic: 神经网络
- PPOContinuous: PPO智能体（连续动作空间）
- Trainer: 训练器
- Monitor: 监控器
- evaluate_policy, detailed_evaluate_policy, render_policy: 评估函数
- wrap_env: 环境包装函数
- explained_variance: 辅助函数
"""

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import os
import time
from datetime import datetime
from typing import Any, List, Dict, Union
from gymnasium.wrappers import RecordVideo

# 导入 EnvWrapper 模块中的环境包装器
from EnvWrapper import BaseEnvWrapper,PendulumWrapper,BipedalWalkerWrapper
from EnvWrapper.base_wrapper import BaseEnvWrapper

# 导入 Envs 模块的外部环境基类
from Envs import BaseExternalEnv

# 归一化包装器（从 PPO.py 中的定义）
class NormalizeObservation(gym.Wrapper):
    """观测归一化包装器"""
    def __init__(self, env):
        super().__init__(env)
        self.mean = 0.0
        self.std = 1.0
        self.count = 0
        self.running_sum = 0.0
        self.running_sum_sq = 0.0

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._normalize(obs), reward, terminated, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._normalize(obs), info

    def _normalize(self, obs):
        # 更新统计量
        self.count += 1
        self.running_sum += np.mean(obs)
        self.running_sum_sq += np.mean(obs ** 2)

        # 计算全局均值和标准差
        self.mean = self.running_sum / self.count
        self.std = np.sqrt(self.running_sum_sq / self.count - self.mean ** 2) + 1e-8

        return (obs - self.mean) / (self.std + 1e-8)

class NormalizeReward(gym.Wrapper):
    """奖励归一化包装器"""
    def __init__(self, env, gamma=0.99):
        super().__init__(env)
        self.gamma = gamma
        self.return_sum = 0.0
        self.count = 0

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.return_sum = self.return_sum * self.gamma + reward
        self.count += 1

        # 归一化奖励
        normalized_reward = reward / (np.abs(self.return_sum / (self.count + 1e-8)) + 1e-8)
        return obs, normalized_reward, terminated, truncated, info

    def reset(self, **kwargs):
        self.return_sum = 0.0
        return self.env.reset(**kwargs)

# 导入 wandb 和 tensorboard
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("Warning: wandb not installed. Install with: pip install wandb")

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    print("Warning: tensorboard not installed. Install with: pip install tensorboard")


# ==================== RolloutBuffer ====================

class RolloutBuffer:
    """
    回放缓冲区类，用于存储PPO算法的经验数据
    """

    def __init__(self, buffer_size, state_dim, action_dim, device,
                 gamma=0.99, gae_lambda=0.95, action_type='discrete'):
        """
        初始化回放缓冲区

        Args:
            buffer_size (int): 缓冲区大小
            state_dim (int): 状态维度
            action_dim (int): 动作维度
            device: PyTorch设备 (CPU或GPU)
            gamma (float): 折扣因子，用于计算回报
            gae_lambda (float): GAE(lambda)参数，用于优势估计
            action_type (str): 动作类型 ('discrete'离散动作 或 其他连续动作)
        """
        self.buffer_size = buffer_size
        self.state_dim = state_dim
        self.device = device
        self.gamma = gamma
        self.gae_lambda = gae_lambda

        # 初始化缓冲区数组
        # 观测状态缓冲区
        self.observations = np.zeros((buffer_size,state_dim), dtype=np.float32)
        if action_type == 'discrete':
            # 离散动作：存储动作索引
            self.actions = np.zeros((buffer_size, 1), dtype=np.int64)
        else:
            # 连续动作或多维离散动作：存储具体动作值
            self.actions = np.zeros((buffer_size, action_dim), dtype=np.float32)
        # 奖励缓冲区
        self.rewards = np.zeros((buffer_size, 1), dtype=np.float32)
        # 旧策略对数概率缓冲区
        self.old_log_probs = np.zeros((buffer_size, 1), dtype=np.float32)
        # 状态价值缓冲区
        self.values = np.zeros((buffer_size, 1), dtype=np.float32)
        # 完成标志缓冲区（episode结束）
        self.dones = np.zeros((buffer_size, 1), dtype=np.float32)
        # 终止标志缓冲区（episode自然终止）
        self.terminateds = np.zeros((buffer_size, 1), dtype=np.float32)

        # 当前位置指针
        self.pos = 0
        # 缓冲区是否已满标志
        self.full = False

    def add(self, obs, action, reward, log_prob, value, done, terminated):
        """
        向缓冲区添加一条经验数据

        Args:
            obs (array): 观测状态
            action (array): 执行的动作
            reward (float): 获得的奖励
            log_prob (float): 旧策略下动作的对数概率
            value (float): 状态价值
            done (bool): 是否结束（包括截断和终止）
            terminated (bool): 是否自然终止
        """
        if self.pos >= self.buffer_size:
            raise IndexError("RolloutBuffer is full. Cannot add more data.")

        # 添加数据到缓冲区
        self.observations[self.pos] = np.array(obs).copy()
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.old_log_probs[self.pos] = log_prob
        self.values[self.pos] = value
        self.dones[self.pos] = float(done)
        self.terminateds[self.pos] = float(terminated)

        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True

    def reset(self):
        """
        重置缓冲区，清空所有数据
        """
        self.pos = 0
        self.full = False

    def compute_returns_and_advantage(self, last_value, last_terminated):
        """
        使用 GAE（Generalized Advantage Estimation）计算每个时间步的回报（Returns）和优势函数（Advantages）

        Args:
            last_value (float): 轨迹结束后下一个状态的价值估计（由 critic 网络输出）
            last_terminated (bool): 轨迹是否因环境自然终止（而非截断）
        """
        # 初始化优势函数数组，形状与 rewards 一致
        advantages = np.zeros_like(self.rewards)

        # 【关键变量】存储反向遍历时"下一个时间步"的 GAE 优势值。
        # 初始为 0（因为轨迹末尾之后无数据），随后在循环中递推更新。
        next_gae = 0.0

        # 从轨迹末尾向前遍历，逐个计算 GAE 优势
        for step in reversed(range(self.buffer_size)):
            if step == self.buffer_size - 1:
                # 最后一个时间步：使用传入的 last_value 和 last_terminated
                next_non_terminal = 1.0 - float(last_terminated)
                next_values = last_value
            else:
                # 非最后一步：使用缓冲区中存储的下一个状态的价值和终止标志
                next_non_terminal = 1.0 - self.terminateds[step]
                next_values = self.values[step + 1]

            # 计算 TD 误差（Temporal Difference Error）:
            # δ_t = r_t + γ * V(s_{t+1}) * (1 - terminated_{t+1}) - V(s_t)
            td_error = self.rewards[step] + self.gamma * next_values * next_non_terminal - self.values[step]

            # GAE 递推公式：
            # A_t = δ_t + γ * λ * (1 - terminated_{t+1}) * A_{t+1}
            # 其中 next_gae 即为 A_{t+1}（上一轮循环计算出的 GAE 值）
            next_gae = td_error + self.gamma * self.gae_lambda * next_non_terminal * next_gae
            advantages[step] = next_gae

        # 回报 = 优势 + 状态价值（Return = Advantage + Value）
        returns = advantages + self.values

        # 转换为 PyTorch 张量并移至指定设备
        self.advantages = torch.tensor(advantages, dtype=torch.float32, device=self.device)
        self.returns = torch.tensor(returns, dtype=torch.float32, device=self.device)

        # 对优势函数进行标准化（均值为0，标准差为1），有助于训练稳定性
        # if self.advantages.std() > 0:
        #     self.advantages = (self.advantages - self.advantages.mean()) / (self.advantages.std() + 1e-8)
        if self.advantages.std() > 1e-8:
            self.advantages = (self.advantages - self.advantages.mean()) / (self.advantages.std() + 1e-8)

    def get(self, batch_size):
        """
        以 mini-batch 形式随机采样缓冲区中的所有数据，用于 PPO 的策略更新。
        每次调用会打乱数据顺序，并按 batch_size 分批返回，支持多次迭代（generator）。

        Args:
            batch_size (int): 每个 mini-batch 的样本数量

        Yields:
            tuple: 包含以下元素的元组（均为 PyTorch 张量，已移至指定 device）：
                - observations: 状态观测，shape [batch_size, state_dim]
                - actions: 动作，shape [batch_size, 1]（离散）或 [batch_size, action_dim]（连续）
                - returns: 计算得到的回报（Return），shape [batch_size, 1]
                - advantages: 标准化后的优势函数值，shape [batch_size, 1]
                - old_log_probs: 旧策略下动作的对数概率，shape [batch_size, 1]
        """
        # 随机打乱所有样本的索引，实现 batch 内数据的随机性（提升训练稳定性）
        indices = np.random.permutation(self.buffer_size)

        # 按 batch_size 分块遍历
        for start in range(0, self.buffer_size, batch_size):
            end = min(start + batch_size, self.buffer_size)
            batch_idx = indices[start:end]
            yield (
                torch.tensor(self.observations[batch_idx], device=self.device),
                torch.tensor(self.actions[batch_idx], device=self.device),
                self.returns[batch_idx],
                self.advantages[batch_idx],
                torch.tensor(self.old_log_probs[batch_idx], device=self.device)
            )


# ==================== Neural Networks ====================

def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    """
    正交初始化层权重和偏置

    Args:
        layer: 要初始化的神经网络层
        std: 权重的标准差，默认为√2
        bias_const: 偏置的常数值，默认为0

    Returns:
        初始化后的层

    说明:
        正交初始化可以保持前向传播和反向传播的信号尺度稳定，
        避免梯度爆炸或梯度消失。这是深度强化学习的最佳实践。
    """
    torch.nn.init.orthogonal_(layer.weight, std)
    if layer.bias is not None:
        torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorContinuous(nn.Module):
    '''Actor (Policy) Model - 连续动作空间版本

    策略网络（Actor），输出动作均值和标准差，用于连续动作空间的正态分布采样。
    '''
    def __init__(self, state_dim: int, action_dim: int, net_width: int = 256):
        super(ActorContinuous, self).__init__()
        # [CleanRL改进] 使用正交初始化，中间层std=√2，保持信号尺度稳定
        self.fc1 = layer_init(nn.Linear(state_dim, net_width), std=np.sqrt(2))
        self.fc2 = layer_init(nn.Linear(net_width, net_width), std=np.sqrt(2))

        # [CleanRL改进] 输出层使用std=0.01的小初始化，避免初始动作过大导致训练初期崩溃
        # 连续动作空间中，初始动作接近0是安全的，可以通过log_std控制探索范围
        self.fc_mean = layer_init(nn.Linear(net_width, action_dim), std=0.01)

        # 可学习的log_std参数（初始化为0，即初始std=1）
        self.actor_logstd = nn.Parameter(torch.zeros(1, action_dim))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播，输出动作均值和标准差

        Returns:
            mean: 动作均值，shape [batch_size, action_dim]
            std: 动作标准差，shape [batch_size, action_dim]
        """
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        action_mean = self.fc_mean(x)

        # 将log_std扩展到与action_mean相同的形状
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)

        return action_mean, action_std


class Critic(nn.Module):
    '''Critic (Value) Model.

    价值网络（Critic），估计状态价值函数 V(s)。
    '''
    def __init__(self, state_dim: int, net_width: int = 256):
        super(Critic, self).__init__()
        # [CleanRL改进] 使用正交初始化，中间层std=√2，保持信号尺度稳定
        self.fc1 = layer_init(nn.Linear(state_dim, net_width), std=np.sqrt(2))
        self.fc2 = layer_init(nn.Linear(net_width, net_width), std=np.sqrt(2))
        # [CleanRL改进] 输出层使用std=1.0，允许价值函数有合理的初始估计范围
        self.fc3 = layer_init(nn.Linear(net_width, 1), std=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播，输出状态价值 V(s)"""
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return self.fc3(x)


# ==================== PPO Agent ====================

class PPOContinuous:
    """PPO Agent interacting with environment - 连续动作空间版本

    实现 Proximal Policy Optimization (PPO) 算法的智能体，支持连续动作空间。
    使用正态分布（Normal Distribution）进行动作采样。
    """
    def __init__(self, config):
        self.config = config

        # 将 config 中所有字段注入为实例属性（便于直接访问）
        for key, value in config.__dict__.items():
            setattr(self, key, value)

        self._build_network()
        self._setup_buffer()
        self._setup_model_dir()

        print(f"PPOContinuous 初始化完成 | 设备: {self.device}")
        print(f"模型保存目录: {self.model_dir}")

    def _build_network(self):
        """构建 ActorContinuous 和 Critic 网络，并移动到指定设备"""
        self.actor = ActorContinuous(self.state_dim, self.action_dim, self.net_width).to(self.device)
        self.critic = Critic(self.state_dim, self.net_width).to(self.device)
        # 使用相同的初始学习率
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.critic_lr)

        # [rsl_rl改进] 自适应学习率：保存初始学习率，用于后续调整
        self.initial_lr = self.lr

    def _setup_buffer(self):
        """初始化 RolloutBuffer，用于存储一个 rollout 周期内的经验数据"""
        self.rollout_buffer = RolloutBuffer(
            buffer_size=self.T_horizon,
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            device=self.device,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            action_type='continuous'  # 连续动作类型
        )

    def _setup_model_dir(self):
        """创建模型保存目录，并初始化最佳奖励记录"""
        self.best_avg_reward = -float('inf')
        os.makedirs(self.model_dir, exist_ok=True)

    def select_action(self, state, deterministic: bool = False):
        """
        根据当前策略选择动作。

        Args:
            state: 当前环境状态，形状为 (state_dim,)
            deterministic: 是否使用确定性策略（直接使用均值），用于评估阶段

        Returns:
            tuple: (action, log_prob, value)
                - action: 选择的动作，shape (action_dim,)
                - log_prob: 该动作的对数概率（训练时需要，评估时为 None）
                - value: 当前状态的价值估计 V(s)
        """
        # 将单个状态升维为 batch=1 的张量
        state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action_mean, action_std = self.actor(state_tensor)
            value = self.critic(state_tensor).item()

            if deterministic:
                # 确定性策略：直接使用均值
                action = action_mean.cpu().numpy()[0]
                return action, None, value

            # 创建正态分布并采样
            dist = Normal(action_mean, action_std)
            action = dist.sample()
            # log_prob需要对各维度求和（多变量高斯分布）
            log_prob = dist.log_prob(action).sum(dim=-1).item()
            return action.cpu().numpy()[0], float(log_prob), float(value)

    def store_transition(self, obs, action, reward, log_prob, value, done, terminated):
        """
        将一步经验存入回放缓冲区。

        Args:
            obs: 状态观测
            action: 执行的动作（连续值）
            reward: 获得的奖励
            log_prob: 旧策略下该动作的对数概率
            value: 状态价值 V(s)
            done: 是否 episode 结束（含截断）
            terminated: 是否自然终止（不含截断）
        """
        self.rollout_buffer.add(
            obs=obs,
            action=action,
            reward=reward,
            log_prob=log_prob,
            value=value,
            done=done,
            terminated=terminated
        )

    def train(self, last_obs, last_terminated):
        """
        执行一次 PPO 训练迭代（通常在一个完整 rollout 后调用）。

        包含：
        1. 熵系数衰减（鼓励探索逐渐减少）
        2. 计算 GAE 优势和回报
        3. 多轮策略更新（K_epochs）
        """
        # 熵系数衰减：随着训练进行，逐渐降低探索强度
        self.entropy_coef *= self.entropy_coef_decay
        self._compute_gae(last_obs, last_terminated)
        return self._update_policy()

    def _compute_gae(self, last_obs, last_terminated):
        """
        计算广义优势估计（GAE）和回报（Returns）。

        关键：使用 rollout 结束时的状态 s_T 估计 last_value = V(s_T)，
        并结合 last_terminated 标志正确处理终止状态。
        """
        with torch.no_grad():
            # 获取 rollout 最后一个状态（s_T），用于 bootstrap
            last_obs_tensor = torch.tensor(last_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            last_value = self.critic(last_obs_tensor).item()
            # 调用 buffer 的 GAE 计算方法
            self.rollout_buffer.compute_returns_and_advantage(last_value, last_terminated)

    def _update_adaptive_lr(self, avg_kl):
        """
        [rsl_rl改进] 根据KL散度自适应调整学习率

        原理：
        - 如果KL散度过大 > desired_kl * 2：策略变化太快，降低学习率
        - 如果KL散度过小 < desired_kl / 2：策略变化太慢，提升学习率
        - 这样可以让训练过程中学习率自动调整，比固定衰减更智能

        Args:
            avg_kl: 当前batch的平均KL散度
        """
        # 只有配置了adaptive_lr和desired_kl时才启用
        if not hasattr(self, 'adaptive_lr') or not self.adaptive_lr:
            return
        if not hasattr(self, 'desired_kl') or self.desired_kl is None:
            return

        current_lr = self.actor_optimizer.param_groups[0]['lr']

        # KL散度太大：策略更新过快，降低学习率
        if avg_kl > self.desired_kl * 2.0:
            new_lr = max(1e-5, current_lr / 1.5)
            self.actor_optimizer.param_groups[0]['lr'] = new_lr
            self.critic_optimizer.param_groups[0]['lr'] = new_lr * self.critic_lr / self.lr
            print(f"[自适应LR] KL={avg_kl:.4f} > {self.desired_kl*2:.4f}, LR: {current_lr:.6f} → {new_lr:.6f}")

        # KL散度太小：策略更新过慢，提升学习率
        elif avg_kl < self.desired_kl / 2.0 and avg_kl > 0.0:
            new_lr = min(1e-2, current_lr * 1.5)
            self.actor_optimizer.param_groups[0]['lr'] = new_lr
            self.critic_optimizer.param_groups[0]['lr'] = new_lr * self.critic_lr / self.lr
            print(f"[自适应LR] KL={avg_kl:.4f} < {self.desired_kl/2:.4f}, LR: {current_lr:.6f} → {new_lr:.6f}")

    def _update_policy(self):
        """
        执行 K_epochs 轮策略更新，每轮对 buffer 中所有数据进行 mini-batch 随机采样。
        [CleanRL改进] 添加KL散度早停机制，防止策略更新过大。
        [rsl_rl改进] 添加自适应学习率调整，根据KL散度动态调整学习率。

        返回平均训练指标，用于日志记录。
        """
        total_actor_loss = total_critic_loss = total_entropy = 0.0
        total_clip_fraction = total_approx_kl = 0.0
        total_actor_grad_norm = total_critic_grad_norm = 0.0
        total_batches = 0

        # 执行 K_epochs 轮优化（PPO 的核心：多次利用同一批数据）
        for epoch in range(self.K_epochs):
            # 随机打乱并分 batch 采样（消除时间相关性）
            for batch in self.rollout_buffer.get(self.batch_size):
                obs, act, ret, adv, old_logp = batch

                # [CleanRL改进] 获取旧价值函数估计，用于Clipped Value Loss
                with torch.no_grad():
                    old_values = self.critic(obs)

                actor_loss, entropy, clip_frac, approx_kl, actor_grad_norm = self._update_actor(obs, act, adv, old_logp)
                # [CleanRL改进] 传递old_values给critic，实现Clipped Value Loss
                critic_loss, critic_grad_norm = self._update_critic(obs, ret, old_values)

                total_actor_loss += actor_loss
                total_critic_loss += critic_loss
                total_entropy += entropy
                total_clip_fraction += clip_frac
                total_approx_kl += approx_kl
                total_actor_grad_norm += actor_grad_norm
                total_critic_grad_norm += critic_grad_norm
                total_batches += 1

            # [rsl_rl改进] 每个epoch结束后，根据平均KL自适应调整学习率
            if total_batches > 0:
                avg_kl = total_approx_kl / total_batches
                self._update_adaptive_lr(avg_kl)

            # [CleanRL改进] KL散度早停：如果策略变化太大，提前停止更新
            # 这可以防止策略突变，提升训练稳定性
            if hasattr(self, 'target_kl') and self.target_kl is not None:
                avg_kl = total_approx_kl / total_batches
                if avg_kl > self.target_kl:
                    print(f"[KL早停] Epoch {epoch+1}/{self.K_epochs}, KL={avg_kl:.4f} > {self.target_kl}")
                    break

        # 返回平均指标（用于 TensorBoard 或控制台打印）
        return {
            'loss/actor': total_actor_loss / total_batches,
            'loss/critic': total_critic_loss / total_batches,
            'entropy': total_entropy / total_batches,
            'clip_fraction': total_clip_fraction / total_batches,
            'approx_kl': total_approx_kl / total_batches,
            'grad_norm/actor': total_actor_grad_norm / total_batches,
            'grad_norm/critic': total_critic_grad_norm / total_batches,
        }

    def _update_actor(self, obs, act, advantage, old_log_prob):
        """
        更新策略网络（Actor）。

        实现 PPO-Clip 目标函数，并计算辅助指标。
        使用正态分布（Normal）而非分类分布（Categorical）。
        """
        action_mean, action_std = self.actor(obs)
        new_dist = Normal(action_mean, action_std)
        # log_prob需要对各维度求和
        new_log_prob = new_dist.log_prob(act).sum(dim=-1, keepdim=True)
        ratio = torch.exp(new_log_prob - old_log_prob)
        surr1 = ratio * advantage
        surr2 = torch.clamp(ratio, 1 - self.clip_range, 1 + self.clip_range) * advantage
        actor_loss = -torch.min(surr1, surr2).mean()
        entropy = new_dist.entropy().sum(dim=-1).mean()
        # 加入熵正则项，鼓励探索
        actor_loss -= self.entropy_coef * entropy

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        # 梯度裁剪，防止训练不稳定
        actor_grad_norm = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=0.5).item()
        self.actor_optimizer.step()

        # 计算辅助指标
        clip_frac = (torch.abs(ratio - 1) > self.clip_range).float().mean().item()
        approx_kl = (old_log_prob - new_log_prob).mean().item()
        return actor_loss.item(), entropy.item(), clip_frac, approx_kl, actor_grad_norm

    def _update_critic(self, obs, return_batch, old_values):
        """
        更新价值网络（Critic），使用 Clipped Value Loss 拟合回报（Returns）。
        可选加入 L2 正则化。

        Args:
            obs: 观测状态
            return_batch: 目标回报
            old_values: 旧价值函数估计（用于Clipped Value Loss）

        Returns:
            critic_loss: 价值损失
            critic_grad_norm: 梯度范数

        说明:
            [CleanRL改进] Clipped Value Loss防止价值函数更新过快：
            - 如果新的value预测离旧的太远，就裁剪它
            - 这类似于PPO的clip机制，但应用到价值函数
            - 可以防止Critic过拟合，提升训练稳定性
        """
        value_pred = self.critic(obs)

        # [CleanRL改进] 实现Clipped Value Loss
        # 限制value预测的变化幅度，防止更新过快
        value_pred_clipped = old_values + torch.clamp(
            value_pred - old_values,
            -self.clip_range,  # 下界：-0.2
            self.clip_range,   # 上界：+0.2
        )

        # 计算两种损失，取最大值（惩罚大变化）
        critic_loss_unclipped = F.mse_loss(value_pred, return_batch)
        critic_loss_clipped = F.mse_loss(value_pred_clipped, return_batch)
        critic_loss = torch.max(critic_loss_unclipped, critic_loss_clipped)

        # 可选：对 critic 网络权重加入 L2 正则化（权重衰减）
        if self.l2_reg > 0:
            for param in self.critic.parameters():
                if param.dim() > 1:  # 只对权重（非 bias）正则化
                    critic_loss += self.l2_reg * param.pow(2).sum()

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        critic_grad_norm = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=0.5).item()
        self.critic_optimizer.step()
        return critic_loss.item(), critic_grad_norm

    def save(self, steps: int):
        """保存当前模型（按训练步数命名）"""
        torch.save(self.actor.state_dict(), f"{self.model_dir}/actor_{steps}.pth")
        torch.save(self.critic.state_dict(), f"{self.model_dir}/critic_{steps}.pth")

    def save_best(self, steps: int):
        """保存最佳模型（包含额外元数据）"""
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'steps': steps,
            'best_avg_reward': self.best_avg_reward,
        }, f"{self.model_dir}/best_model.pth")

    def load(self, steps_or_path: str):
        """
        加载模型。

        Args:
            steps_or_path: 可为 "best"（加载最佳模型）或具体步数（如 "10000"）
        """
        if steps_or_path == "best":
            path = f"{self.model_dir}/best_model.pth"
            if os.path.exists(path):
                ckpt = torch.load(path, map_location=self.device, weights_only=False)
                self.actor.load_state_dict(ckpt['actor'])
                self.critic.load_state_dict(ckpt['critic'])
                self.best_avg_reward = ckpt.get('best_avg_reward', -float('inf'))
            else:
                print("最佳模型不存在")
        else:
            actor_path = f"{self.model_dir}/actor_{steps_or_path}.pth"
            critic_path = f"{self.model_dir}/critic_{steps_or_path}.pth"
            if os.path.exists(actor_path) and os.path.exists(critic_path):
                self.actor.load_state_dict(torch.load(actor_path, map_location=self.device))
                self.critic.load_state_dict(torch.load(critic_path, map_location=self.device))
            else:
                print(f"模型 {steps_or_path} 不存在")


# ==================== Trainer ====================

class Trainer:
    def __init__(self, cfg, agent, env, monitor):
        """
        初始化训练器
        :param cfg: 配置对象（包含 Max_train_steps、eval_interval 等）
        :param agent: PPO 智能体（PPOContinuous 实例）
        :param env: 训练环境（已包装）
        :param monitor: 监控器（负责评估、日志、保存等）
        """
        self.cfg = cfg
        self.agent = agent
        self.env = env
        self.monitor = monitor
        self.steps = 0  # 全局训练步数计数器
        # [CleanRL改进] 计算总迭代次数，用于学习率衰减
        self.total_iterations = self.cfg.Max_train_steps // self.agent.T_horizon
        self.current_iteration = 0  # 当前迭代次数

    def run(self):
        """
        主训练循环
        - 与环境交互收集轨迹
        - 当缓冲区满时触发一次 PPO 更新
        - 定期评估、保存模型、记录日志
        """
        print(f"开始训练 {self.cfg.env_name} | 最大步数: {self.cfg.Max_train_steps}")

        # 主训练循环：直到达到最大训练步数
        while self.steps < self.cfg.Max_train_steps:
            # 重置环境，开始新 episode
            s, _ = self.env.reset()
            ep_r = 0.0      # 当前 episode 累积奖励
            ep_len = 0      # 当前 episode 长度（步数）

            # 在当前 episode 中持续交互
            while True:
                # 安全退出：防止超过最大步数
                if self.steps >= self.cfg.Max_train_steps:
                    break

                # 1️⃣ 智能体选择动作（训练模式：随机采样）
                a, logp, val = self.agent.select_action(s, deterministic=False)

                # 2️⃣ 执行动作，获取环境反馈
                s_next, r, term, trunc, _ = self.env.step(a)
                done = term or trunc  # Gymnasium 使用两个终止信号

                # 3️⃣ 存储经验到回放缓冲区（用于后续 PPO 更新）
                self.agent.store_transition(s, a, r, logp, val, done, term)

                # 4️⃣ 更新状态和统计量
                s = s_next
                ep_r += r
                ep_len += 1
                self.steps += 1

                # 🔁 当缓冲区收集满一个 rollout（T_horizon 步）时，执行一次 PPO 更新
                if self.agent.rollout_buffer.full:
                    last_terminated = term

                    # [CleanRL改进] 学习率线性衰减：随着训练进行，逐渐降低学习率
                    # 这可以让训练后期更精细地调整策略，提升收敛性
                    if hasattr(self.cfg, 'anneal_lr') and self.cfg.anneal_lr:
                        # 计算衰减系数：从1.0线性递减到0
                        frac = 1.0 - self.current_iteration / self.total_iterations
                        new_lr = frac * self.agent.lr
                        # 更新actor和critic的学习率
                        self.agent.actor_optimizer.param_groups[0]['lr'] = new_lr
                        self.agent.critic_optimizer.param_groups[0]['lr'] = new_lr * self.agent.critic_lr / self.agent.lr

                    train_metrics = self.agent.train(last_obs=s, last_terminated=last_terminated)  # 执行 K_epochs 轮更新
                    self.monitor.on_train_end(train_metrics, self.steps)  # 记录训练指标
                    self.agent.rollout_buffer.reset()  # 清空缓冲区，准备下一轮收集
                    self.current_iteration += 1  # 更新迭代计数

                # 📊 定期评估（轻量，快速）
                if self.steps % self.cfg.eval_interval == 0 and self.steps > 0:
                    self.monitor.on_eval(self.steps)

                # 🔍 定期详细评估（更全面，如成功率、分位数等）
                if self.steps % self.cfg.detailed_eval_interval == 0 and self.steps > 0:
                    self.monitor.on_detailed_eval(self.steps)

                # 💾 定期保存模型 checkpoint
                if self.steps % self.cfg.save_interval == 0 and self.steps > 0:
                    self.monitor.on_save(self.steps)

                # 🏁 当前 episode 结束（成功/失败/超时）
                if done:
                    # 记录 episode 信息（奖励、长度等）
                    self.monitor.on_episode_end(ep_r, ep_len, self.steps)
                    break  # 跳出 episode 循环，开始下一个 episode

        print("训练完成！")
        self.env.close()  # 关闭环境，释放资源


# ==================== Monitor ====================

class Monitor:

    def __init__(self, cfg, agent, eval_env):
        self.cfg = cfg
        self.agent = agent
        self.eval_env = eval_env
        self.start_time = time.time()
        self.best_score = -np.inf
        self.use_logging = cfg.write

        # 生成唯一实验名
        exp_name = f"{getattr(cfg, 'brief_name', cfg.env_name)}_seed{cfg.seed}_{datetime.now().strftime('%m%d_%H%M')}"

        # 初始化 wandb
        self.use_wandb = cfg.use_wandb and WANDB_AVAILABLE and self.use_logging
        if self.use_wandb:
            wandb.init(
                project=cfg.wandb_project,
                entity=cfg.wandb_entity,
                name=exp_name,
                config=vars(cfg),
                dir=f"./wandb_logs/{cfg.env_name}"
            )
            print(f"WandB 已启动！实验名: {exp_name}")
            print(f"项目: {cfg.wandb_project}")

        # 初始化 tensorboard
        self.use_tensorboard = cfg.use_tensorboard and TENSORBOARD_AVAILABLE and self.use_logging
        if self.use_tensorboard:
            # 创建有组织的日志结构：./runs/{env_name}/{exp_name}/
            tb_log_dir = f"./runs/{cfg.env_name}/{exp_name}"
            self.tb_writer = SummaryWriter(log_dir=tb_log_dir)
            print(f"TensorBoard 已启动！日志目录: {tb_log_dir}")
            print(f"查看命令: tensorboard --logdir=./runs/{cfg.env_name}/")

        os.makedirs(cfg.model_dir, exist_ok=True)

    def on_episode_end(self, reward, length, steps):
        if not self.use_logging: return
        fps = steps / (time.time() - self.start_time + 1e-8)
        log_dict = {
            'train/episode_reward': reward,
            'train/episode_length': length,
            'time/fps': fps,
            'time/total_timesteps': steps
        }

        # 记录到 wandb
        if self.use_wandb:
            wandb.log(log_dict, step=steps)

        # 记录到 tensorboard
        if self.use_tensorboard:
            for key, value in log_dict.items():
                self.tb_writer.add_scalar(key, value, steps)

    def on_train_end(self, metrics, steps):
        if not self.use_logging: return
        log_dict = {
            'loss/actor': metrics['loss/actor'],
            'loss/critic': metrics['loss/critic'],
            'entropy': metrics['entropy'],
            'approx_kl': metrics['approx_kl'],
            'clip_fraction': metrics['clip_fraction'],
            'entropy_coef': self.agent.entropy_coef,
            'grad_norm/actor': metrics['grad_norm/actor'],
            'grad_norm/critic': metrics['grad_norm/critic'],
        }
        adv = self.agent.rollout_buffer.advantages
        log_dict.update({
            'advantage/mean': adv.mean().item(),
            'advantage/std': adv.std().item(),
        })
        with torch.no_grad():
            values = self.agent.critic(
                torch.tensor(self.agent.rollout_buffer.observations, device=self.agent.device, dtype=torch.float32)
            ).cpu().numpy().flatten()
        returns = self.agent.rollout_buffer.returns.cpu().numpy().flatten()
        log_dict.update({
            'value_diff/mean': float(np.mean(returns - values)),
            'value_diff/std': float(np.std(returns - values)),
            'reward/mean': float(np.mean(self.agent.rollout_buffer.rewards)),
            'reward/std': float(np.std(self.agent.rollout_buffer.rewards)),
        })
        actor_lr = self.agent.actor_optimizer.param_groups[0]['lr']
        critic_lr = self.agent.critic_optimizer.param_groups[0]['lr']
        log_dict.update({
            'lr/actor': actor_lr,
            'lr/critic': critic_lr,
        })
        # 连续动作：记录统计信息而非概率分布
        actions = self.agent.rollout_buffer.actions.flatten()
        if actions.dtype == np.float32 or actions.dtype == np.float64:
            # 连续动作空间：记录均值和标准差
            log_dict.update({
                'action/mean': float(np.mean(actions)),
                'action/std': float(np.std(actions)),
                'action/min': float(np.min(actions)),
                'action/max': float(np.max(actions)),
            })
        else:
            # 离散动作空间：记录概率分布
            probs = np.bincount(actions.astype(int), minlength=self.cfg.action_dim) / len(actions)
            for i, p in enumerate(probs):
                log_dict[f'action_prob/action_{i}'] = float(p)
        ev = explained_variance(returns, values)
        log_dict['explained_variance'] = ev

        # 记录到 wandb
        if self.use_wandb:
            wandb.log(log_dict, step=steps)

        # 记录到 tensorboard
        if self.use_tensorboard:
            for key, value in log_dict.items():
                self.tb_writer.add_scalar(key, value, steps)

    def on_eval(self, steps):
        score = evaluate_policy(self.eval_env, self.agent, turns=10)
        if score > self.agent.best_avg_reward:
            self.agent.best_avg_reward = score
            self.agent.save_best(steps)
        self.best_score = max(self.best_score, score)
        if self.use_logging:
            log_dict = {'eval/mean_reward': score, 'eval/best_reward': self.best_score}

            # 记录到 wandb
            if self.use_wandb:
                wandb.log(log_dict, step=steps)

            # 记录到 tensorboard
            if self.use_tensorboard:
                for key, value in log_dict.items():
                    self.tb_writer.add_scalar(key, value, steps)

        print(f'步数: {steps // 1000}k | 评估得分: {score:.2f} | 最佳: {self.best_score:.2f}')

    def on_detailed_eval(self, steps):
        print(f"详细评估 @ {steps} 步...")
        metrics = detailed_evaluate_policy(self.eval_env, self.agent, turns=20)
        if self.use_logging:
            # 为 wandb 添加前缀
            wandb_metrics = {f'detailed/{k}': v for k, v in metrics.items()}

            # 记录到 wandb
            if self.use_wandb:
                wandb.log(wandb_metrics, step=steps)

            # 记录到 tensorboard
            if self.use_tensorboard:
                for key, value in metrics.items():
                    self.tb_writer.add_scalar(f'detailed/{key}', value, steps)

        print(
            f"均值: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f} | 成功率: {metrics['success_rate']:.2%}")

    def on_save(self, steps):
        self.agent.save(steps)

    def on_train_finish(self):
        if self.use_logging:
            self._record_best_video()

        # 关闭 tensorboard writer
        if self.use_tensorboard:
            self.tb_writer.close()

        # 结束 wandb run
        if self.use_wandb:
            wandb.finish()

    def _record_best_video(self):
        print("正在录制最佳模型演示视频...")
        video_dir = self.cfg.video_dir
        os.makedirs(video_dir, exist_ok=True)

        # 关键：先创建环境，再包装，最后加 RecordVideo
        env = gym.make(self.cfg.env_name, render_mode='rgb_array')
        env = wrap_env(env)
        env = RecordVideo(env, video_dir, episode_trigger=lambda x: x < 3)

        self.agent.load("best")
        for ep in range(3):
            s, _ = env.reset()
            done = False
            total_reward = 0
            while not done:
                a, _, _ = self.agent.select_action(s, deterministic=True)
                s, r, term, trunc, _ = env.step(a)
                total_reward += r
                done = term or trunc
            print(f"Episode {ep + 1} | 得分: {total_reward:.2f}")
        env.close()
        print(f"视频已保存至: {video_dir}")


# ==================== Evaluation Functions ====================

def evaluate_policy(env, agent, turns=3):
    total = 0.0
    for _ in range(turns):
        s, _ = env.reset()
        done = False
        while not done:
            a, _, _ = agent.select_action(s, deterministic=True)
            s, r, term, trunc, _ = env.step(a)
            total += r
            done = term or trunc
    return total / turns

def detailed_evaluate_policy(env, agent, turns=20):
    rewards = []
    success_count = 0
    for _ in range(turns):
        s, _ = env.reset()
        done = False
        ep_reward = 0
        traj = []
        while not done:
            a, _, _ = agent.select_action(s, deterministic=True)
            s, r, term, trunc, info = env.step(a)
            ep_reward += r
            traj.append(s.copy())
            done = term or trunc
        rewards.append(ep_reward)
        if info.get("success", False):
            success_count += 1
    rewards = np.array(rewards)
    return {
        'mean_reward': float(np.mean(rewards)),
        'std_reward': float(np.std(rewards)),
        'success_rate': success_count / turns,
        'reward_q10': float(np.quantile(rewards, 0.1)),
        'reward_q25': float(np.quantile(rewards, 0.25)),
        'reward_q50': float(np.quantile(rewards, 0.5)),
        'reward_q75': float(np.quantile(rewards, 0.75)),
        'reward_q90': float(np.quantile(rewards, 0.9)),
    }

def render_policy(env, agent):
    """持续渲染策略"""
    while True:
        s, _ = env.reset()
        done = False
        ep_r = 0
        while not done:
            a, _, _ = agent.select_action(s, deterministic=True)
            s, r, term, trunc, _ = env.step(a)
            ep_r += r
            done = term or trunc
        print(f"渲染得分: {ep_r:.2f}")


# ==================== Environment Wrappers ====================

class CartPoleWrapper(BaseEnvWrapper):
    """CartPole-v1 包装器"""
    def _is_success(self, trajectory, total_reward):
        return total_reward >= 490.0


class MountainCarWrapper(BaseEnvWrapper):
    """MountainCar-v0 包装器"""
    def _reward_shaping(self, obs, reward):
        pos, vel = obs[0], obs[1]
        shaped = reward
        if pos >= 0.5:
            shaped += 100.0
        shaped += 0.1 * abs(vel)
        return shaped

    def _is_success(self, trajectory, total_reward):
        return any(s[0] >= 0.5 for s in trajectory)


class LunarLanderWrapper(BaseEnvWrapper):
    """LunarLander-v3 包装器"""
    def _reward_shaping(self, obs, reward):
        if len(obs) >= 8:
            x, vx, angle = obs[0], obs[2], obs[4]
            return reward - 0.1 * (abs(x) + abs(vx) + abs(angle))
        return reward

    def _is_success(self, trajectory, total_reward):
        return total_reward >= 100.0


class MiniGridWrapper(BaseEnvWrapper):
    """
    MiniGrid 包装器
    - 观测：只取 'image' (H,W,C) 和 'direction'，丢弃 'mission'
    - 成功判定：total_reward > 0
    """

    def _process_obs(self, obs) -> np.ndarray:
        # MiniGrid 的 obs 是 dict: {'image', 'direction', 'mission'}
        if isinstance(obs, dict):
            image = obs['image'].astype(np.float32).flatten()  # (H*W*C,)
            direction = np.array([obs['direction']], dtype=np.float32)
            return np.concatenate([image, direction], axis=-1)
        else:
            return super()._process_obs(obs)  # fallback

    def _is_success(self, trajectory, total_reward):
        return total_reward > 0.0

    def _reward_shaping(self, obs: np.ndarray, reward: float) -> float:
        """子类可重写以实现奖励塑形"""
        reward -= 0.01  # 每步扣一点，鼓励快速完成任务
        return reward


# ==================== 自动应用 Wrapper ====================

WRAPPER_MAP = {
    # 离散动作环境
    "CartPole": CartPoleWrapper,
    "MountainCar": MountainCarWrapper,
    "LunarLander": LunarLanderWrapper,
    "MiniGrid": MiniGridWrapper,

    # 连续动作环境（暂时使用 BaseEnvWrapper）
    "Pendulum": PendulumWrapper,
    "BipedalWalker": BipedalWalkerWrapper,
    "HalfCheetah": BaseEnvWrapper,
    "Hopper": BaseEnvWrapper,
    "Walker2d": BaseEnvWrapper,
    "Ant": BaseEnvWrapper,

    # 外部环境（从 Envs 模块导入）
    "External": BaseExternalEnv,
}


def wrap_env(env: gym.Env, cfg=None) -> gym.Wrapper:
    """
    根据环境名自动选择并应用对应的 Wrapper

    Args:
        env: Gymnasium 环境实例
        cfg: 配置对象（可选，用于归一化设置）

    Returns:
        包装后的环境

    Example:
        >>> env = gym.make("HalfCheetah-v4")
        >>> wrapped_env = wrap_env(env, cfg)
    """
    # 第一步：应用环境特定的 wrapper
    env_id = env.spec.id if env.spec else ""
    for prefix, wrapper_cls in WRAPPER_MAP.items():
        if prefix in env_id:
            env = wrapper_cls(env)
            break
    else:
        # 如果没有匹配的专用 wrapper，使用基础 wrapper
        env = BaseEnvWrapper(env)

    # 第二步：应用归一化 wrapper（如果配置启用）
    if cfg is not None:
        # 观测值归一化
        if getattr(cfg, 'normalize_obs', False):
            env = NormalizeObservation(env)

        # 奖励归一化
        if getattr(cfg, 'normalize_rewards', False):
            env = NormalizeReward(env)

    return env


# ==================== Utility Functions ====================

def explained_variance(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """计算解释方差"""
    assert y_true.ndim == 1 and y_pred.ndim == 1
    var_y = np.var(y_true)
    if var_y == 0:
        return np.nan
    return 1 - np.var(y_true - y_pred) / var_y


def get_env_info(env_name: str, cfg=None) -> tuple[int, int]:
    """
    获取环境的 state_dim 和 action_dim
    支持离散和连续动作空间
    """
    if "MiniGrid" in env_name:
        import minigrid  # 确保注册

    raw_env = gym.make(env_name)
    wrapped_env = wrap_env(raw_env, cfg)
    obs, _ = wrapped_env.reset()
    state_dim = obs.shape[0]

    # 判断动作空间类型
    if isinstance(raw_env.action_space, gym.spaces.Discrete):
        # 离散动作空间
        action_dim = raw_env.action_space.n
    elif isinstance(raw_env.action_space, gym.spaces.Box):
        # 连续动作空间：返回动作的维度
        action_dim = raw_env.action_space.shape[0]
    else:
        raise ValueError(f"不支持的动作空间类型: {type(raw_env.action_space)}")

    raw_env.close()
    wrapped_env.close()
    return state_dim, action_dim


ENV_ALIAS = {
    "CP": "CartPole-v1",
    "MC": "MountainCar-v0",
    "LLD": "LunarLander-v3",
    "MG": "MiniGrid-Empty-5x5-v0",
    "HC": "HalfCheetah-v4",  # 连续动作环境
    "WB": "Walker2d-v4",     # 连续动作环境
    "AP": "Ant-v4",          # 连续动作环境
    "H": "Hopper-v4",        # 连续动作环境
    "PD": "Pendulum-v1",     # 连续动作环境（单摆）
    "BW": "BipedalWalker-v3", # 连续动作环境（双足行走）
}


def resolve_env_name(name: str) -> str:
    """解析环境名称别名"""
    return ENV_ALIAS.get(name, name)


def load_config_wrapper(config_class):
    """
    加载配置文件的包装函数
    """
    import argparse
    import yaml

    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="PD")  # 默认使用Pendulum
    args = parser.parse_args()
    env_name = resolve_env_name(args.env)
    config_path = f"configs/{env_name}.yaml"

    if not os.path.exists(config_path):
        fallback = f"configs/{args.env}.yaml"
        if os.path.exists(fallback):
            config_path = fallback
            print(f"建议重命名 {fallback} → {config_path}")
        else:
            raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        cfg_dict = yaml.safe_load(f)

    cfg_dict['env_name'] = env_name
    state_dim, action_dim = get_env_info(env_name)
    cfg_dict['state_dim'] = state_dim
    cfg_dict['action_dim'] = action_dim

    # 设置随机种子
    seed = cfg_dict.get('seed', 42)
    torch.manual_seed(seed)
    np.random.seed(seed)

    return config_class(**cfg_dict)

# END OF FILE

