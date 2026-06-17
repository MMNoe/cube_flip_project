import gymnasium as gym
import gymnasium_robotics
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import SAC
from cube_flip_env import CubeFlipWrapper
import os

gym.register_envs(gymnasium_robotics)

# =====================
# 1. 載入最好的 checkpoint
# =====================
checkpoint = "./checkpoints_her/cube_flip_her_150000_steps.zip"

if not os.path.exists(checkpoint):
    # 找現有的 checkpoint
    import glob
    checkpoints = glob.glob("./checkpoints_her/*.zip") + glob.glob("./checkpoints/*.zip")
    if checkpoints:
        checkpoint = sorted(checkpoints)[-1]
        print(f"使用 checkpoint: {checkpoint}")
    else:
        print("沒有找到 checkpoint，使用隨機 policy")
        checkpoint = None

# =====================
# 2. 建立環境
# =====================
base_env = gym.make("HandManipulateBlockRotateXYZ-v1", render_mode=None)
env = CubeFlipWrapper(base_env, success_threshold_deg=20.0)

if checkpoint:
    model = SAC.load(checkpoint, env=env)
else:
    model = None

# =====================
# 3. 跑 50 個 episode，收集數據
# =====================
print("收集數據中...")
all_rewards = []
all_angle_diffs = []
episode_rewards = []

for ep in range(50):
    obs, info = env.reset()
    ep_reward = 0
    ep_angles = []
    done = False

    while not done:
        if model:
            action, _ = model.predict(obs, deterministic=True)
        else:
            action = env.action_space.sample()

        obs, reward, terminated, truncated, info = env.step(action)
        ep_reward += reward
        ep_angles.append(info["angle_diff_deg"])
        done = terminated or truncated

    episode_rewards.append(ep_reward)
    all_angle_diffs.append(np.min(ep_angles))  # 每個 episode 最小角度差
    print(f"Episode {ep+1:2d} | reward={ep_reward:.1f} | 最小角度差={np.min(ep_angles):.1f}°")

env.close()

# =====================
# 4. 畫圖
# =====================
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Cube Flip 180° - Result Analysis", fontsize=14)

# Plot 1: Episode Reward
axes[0].plot(episode_rewards, color="steelblue", linewidth=2)
axes[0].axhline(y=np.mean(episode_rewards), color="red",
                linestyle="--", label=f"Mean: {np.mean(episode_rewards):.1f}")
axes[0].set_title("Total Reward per Episode")
axes[0].set_xlabel("Episode")
axes[0].set_ylabel("Total Reward")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot 2: Minimum Angle Difference
axes[1].plot(all_angle_diffs, color="orange", linewidth=2)
axes[1].axhline(y=180, color="gray", linestyle="--", label="Initial angle diff (180°)")
axes[1].axhline(y=20, color="green", linestyle="--", label="Success threshold (20°)")
axes[1].axhline(y=np.mean(all_angle_diffs), color="red",
                linestyle="--", label=f"Mean: {np.mean(all_angle_diffs):.1f}°")
axes[1].set_title("Minimum Angle Difference per Episode")
axes[1].set_xlabel("Episode")
axes[1].set_ylabel("Angle Difference (degrees)")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("results.png", dpi=150)
plt.show()
print("\nFigure saved to results.png")
print(f"Mean reward: {np.mean(episode_rewards):.1f}")
print(f"Mean minimum angle diff: {np.mean(all_angle_diffs):.1f}°")
print(f"Best angle diff: {np.min(all_angle_diffs):.1f}°")