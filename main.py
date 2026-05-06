#============================================================
# main.py
import gymnasium as gym
from PPO import PPOContinuous, Trainer, Monitor, render_policy, load_config_wrapper, wrap_env
from config import PPOConfig

# 导入环境注册模块（自动注册所有外部环境到 Gymnasium）
# 这样就可以通过 gym.make() 创建所有环境，包括外部环境
import Envs.registry


def main():
    """
    主函数：配置环境、智能体和训练器，开始训练

    支持的环境类型：
    1. Gymnasium 标准环境：Pendulum-v1, BipedalWalker-v3 等
    2. 外部环境：TestSocket-v0, RealThirdParty-v0 等

    所有环境统一使用 gym.make() 接口创建
    """
    cfg = load_config_wrapper(PPOConfig)

    print(f"环境名称: {cfg.env_name}")

    # 统一接口：创建训练环境和评估环境
    # 所有种类的环境（标准 Gymnasium 环境和外部环境）都通过 gym.make() 创建

    # 构建环境参数
    env_kwargs = cfg.env_kwargs or {}
    if cfg.render and "TestSocket" not in cfg.env_name and "RealThirdParty" not in cfg.env_name:
        # 只有标准 Gymnasium 环境支持 render_mode
        env_kwargs["render_mode"] = "human"

    env = gym.make(cfg.env_name, **env_kwargs)
    env = wrap_env(env, cfg)  # 传递配置以应用归一化

    eval_env = gym.make(cfg.env_name, **(cfg.env_kwargs or {}))
    eval_env = wrap_env(eval_env, cfg)  # 传递配置以应用归一化

    print(f"训练环境: {env}")
    print(f"评估环境: {eval_env}")

    # 创建连续动作PPO智能体
    agent = PPOContinuous(cfg)

    # 加载已有模型（如果指定）
    if cfg.Loadmodel:
        agent.load(cfg.ModelIdex)

    # 渲染模式：直接展示策略效果
    if cfg.render:
        render_policy(env, agent)
        return

    # 创建监控器和训练器
    monitor = Monitor(cfg, agent, eval_env)
    trainer = Trainer(cfg, agent, env, monitor)

    # 开始训练
    trainer.run()

    # 训练结束后的清理工作
    monitor.on_train_finish()


if __name__ == "__main__":
    main()

# END OF FILE

