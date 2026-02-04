import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.logger import configure

# 创建 CartPole-v1 环境
env = gym.make("CartPole-v1")

# 配置 TensorBoard 日志路径
log_dir = "./tensorboard_logs/"
new_logger = configure(log_dir, ["stdout", "tensorboard"])

# 创建 PPO 模型
model = PPO("MlpPolicy", env, verbose=1, tensorboard_log=log_dir)

# 设置回调函数
checkpoint_callback = CheckpointCallback(save_freq=1000, save_path="./models/", name_prefix="ppo_cartpole")
eval_callback = EvalCallback(env, best_model_save_path="./models/best_model/",
                              log_path="./models/eval_logs/", eval_freq=500)
callback = CallbackList([checkpoint_callback, eval_callback])

# 设置自定义日志器
model.set_logger(new_logger)

# 训练模型
model.learn(total_timesteps=100000, callback=callback)

# 保存模型
model.save("ppo_cartpole")




model = PPO.load("ppo_cartpole")
# 测试模型
env = gym.make("CartPole-v1", render_mode="human")
obs, _ = env.reset()
for _ in range(1000):
    action, _ = model.predict(obs)
    obs, reward, done, truncated, _ = env.step(action)
    if done or truncated:
        obs, _ = env.reset()

env.close()