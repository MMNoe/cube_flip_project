import gymnasium as gym
import gymnasium_robotics
import numpy as np

gym.register_envs(gymnasium_robotics)

env = gym.make("FetchPickAndPlace-v4", render_mode=None)
obs, info = env.reset()

print("=" * 50)
print("obs 裡面有哪些 key：")
for key, value in obs.items():
    print(f"  {key}: shape={value.shape}")

print()
print("=" * 50)
print("observation 全部數字：")
o = obs["observation"]
print(f"  總共有 {len(o)} 個數字")
print()
for i, val in enumerate(o):
    print(f"  [{i}] = {val:.6f}")

print()
print("=" * 50)
print("achieved_goal：")
print(f"  {obs['achieved_goal']}")
print("desired_goal：")
print(f"  {obs['desired_goal']}")

env.close()