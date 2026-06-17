import gymnasium as gym
import gymnasium_robotics

gym.register_envs(gymnasium_robotics)

env = gym.make("FetchPickAndPlace-v4", render_mode="human")

obs, info = env.reset()
print("環境啟動成功！")
print("obs shape:", obs["observation"].shape)
print("action shape:", env.action_space.shape)

for _ in range(500):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()

env.close()
print("測試完成！")