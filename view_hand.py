import gymnasium as gym
import gymnasium_robotics
import time

gym.register_envs(gymnasium_robotics)

env = gym.make("HandManipulateBlockRotateXYZ-v1", render_mode="human")
obs, info = env.reset()

print("視窗已開啟，看看 Shadow Hand 和 cube！")
print("按 Ctrl+C 可以停止")

for i in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    time.sleep(0.01)
    if terminated or truncated:
        obs, info = env.reset()

env.close()