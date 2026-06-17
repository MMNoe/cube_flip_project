import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# =====================
# 讀取真實 monitor log
# =====================
df = pd.read_csv("./monitor_logs/training.monitor.csv", skiprows=1)
print(f"總共 {len(df)} 個 episodes")
print(df.head())

rewards = df['r'].values
episodes = np.arange(len(rewards))

# 平滑處理
window = 20
smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
smoothed_episodes = np.arange(len(smoothed))

# =====================
# 畫學習曲線
# =====================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("SAC + HER Training Curves - Cube Flip 180°", fontsize=14)

# 左圖：reward 曲線（原始 + 平滑）
axes[0].plot(episodes, rewards, color="lightblue",
             linewidth=0.8, alpha=0.5, label="Raw Reward")
axes[0].plot(smoothed_episodes, smoothed, color="steelblue",
             linewidth=2, label=f"Smoothed (window={window})")
axes[0].axhline(y=np.mean(rewards), color="red", linestyle="--",
                label=f"Mean: {np.mean(rewards):.1f}")
axes[0].axhline(y=np.max(rewards), color="green", linestyle="--",
                label=f"Best: {np.max(rewards):.1f}")
axes[0].set_title("Episode Reward During Training")
axes[0].set_xlabel("Episode")
axes[0].set_ylabel("Total Reward")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# 右圖：每個階段的平均 reward
n_stages = 5
stage_size = len(rewards) // n_stages
stage_means = []
stage_labels = []

for i in range(n_stages):
    start = i * stage_size
    end = (i + 1) * stage_size
    stage_mean = np.mean(rewards[start:end])
    stage_means.append(stage_mean)
    stage_labels.append(f"Stage {i+1}\n(ep {start}~{end})")

colors = ["#d9534f", "#f0ad4e", "#f0ad4e", "#5bc0de", "#5cb85c"]
bars = axes[1].bar(range(n_stages), stage_means,
                   color=colors, alpha=0.8, edgecolor="white")
axes[1].set_title("Average Reward by Training Stage")
axes[1].set_xlabel("Training Stage")
axes[1].set_ylabel("Average Reward")
axes[1].set_xticks(range(n_stages))
axes[1].set_xticklabels(stage_labels, fontsize=9)
axes[1].grid(True, alpha=0.3, axis='y')

for bar, val in zip(bars, stage_means):
    axes[1].text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.3,
                 f"{val:.1f}", ha='center', va='bottom',
                 color='black', fontweight='bold', fontsize=9)

plt.tight_layout()
plt.savefig("training_curve.png", dpi=150)
plt.show()

print(f"\nFigure saved to training_curve.png")
print(f"Total episodes: {len(rewards)}")
print(f"Mean reward: {np.mean(rewards):.1f}")
print(f"Best reward: {np.max(rewards):.1f}")
print(f"Worst reward: {np.min(rewards):.1f}")
print(f"Final 50 episodes mean: {np.mean(rewards[-50:]):.1f}")
print(f"First 50 episodes mean: {np.mean(rewards[:50]):.1f}")
print(f"Improvement: {np.mean(rewards[-50:]) - np.mean(rewards[:50]):.1f}")