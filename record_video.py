import gymnasium as gym
import gymnasium_robotics
import numpy as np
from stable_baselines3 import SAC
from cube_flip_env import CubeFlipWrapper
import glob
import os

gym.register_envs(gymnasium_robotics)

# 找最新的 checkpoint
checkpoints = glob.glob("./checkpoints_her/*.zip") + glob.glob("./checkpoints/*.zip")
if checkpoints:
    checkpoint = sorted(checkpoints)[-1]
    print(f"使用 checkpoint: {checkpoint}")
else:
    checkpoint = None
    print("使用隨機 policy")

# 錄影環境
base_env = gym.make(
    "HandManipulateBlockRotateXYZ-v1",
    render_mode="rgb_array"
)
env = CubeFlipWrapper(base_env, success_threshold_deg=20.0)

if checkpoint:
    model = SAC.load(checkpoint, env=env)
else:
    model = None

# 收集畫面
print("錄製中...")
frames = []
obs, info = env.reset()

for step in range(300):
    if model:
        action, _ = model.predict(obs, deterministic=True)
    else:
        action = env.action_space.sample()

    obs, reward, terminated, truncated, info = env.step(action)
    frame = env.render()
    frames.append(frame)

    if terminated or truncated:
        obs, info = env.reset()

env.close()

# 存成影片
print(f"共收集 {len(frames)} 幀，存成影片...")
import imageio
imageio.mimsave("cube_flip_demo.gif", frames, fps=30)
print("影片已存到 cube_flip_demo.gif")

# 存幾張截圖
print("存截圖...")
import PIL.Image
for i, idx in enumerate([0, 50, 100, 150, 200, 250]):
    if idx < len(frames):
        img = PIL.Image.fromarray(frames[idx])
        img.save(f"screenshot_{i+1}.png")
        print(f"截圖 {i+1} 已存到 screenshot_{i+1}.png")

print("完成！")