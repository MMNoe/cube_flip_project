import os
import gymnasium as gym
import gymnasium_robotics
from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from cube_flip_env import CubeFlipWrapper

gym.register_envs(gymnasium_robotics)

# =====================
# 建立 log 資料夾
# =====================
LOG_DIR = "./monitor_logs/"
CHECKPOINT_DIR = "./checkpoints_her/"
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# =====================
# 建立訓練環境（Monitor 指定存檔位置）
# =====================
def make_env():
    base_env = gym.make("HandManipulateBlockRotateXYZ-v1", render_mode=None)
    env = CubeFlipWrapper(base_env, success_threshold_deg=20.0)
    env = Monitor(env, filename=os.path.join(LOG_DIR, "training"))
    return env

train_env = make_env()

# =====================
# 建立 SAC + HER 模型
# =====================
checkpoint_callback = CheckpointCallback(
    save_freq=10_000,
    save_path=CHECKPOINT_DIR,
    name_prefix="cube_flip_her"
)

model = SAC(
    "MultiInputPolicy",
    train_env,
    verbose=1,
    learning_rate=1e-3,
    buffer_size=1_000_000,
    batch_size=256,
    learning_starts=1_000,
    replay_buffer_class=HerReplayBuffer,
    replay_buffer_kwargs=dict(
        n_sampled_goal=4,
        goal_selection_strategy="future",
    ),
    tensorboard_log="./logs_her/"
)

print("開始訓練（30 分鐘版本，50,000 步）")
print("=" * 50)

model.learn(
    total_timesteps=50_000,
    callback=checkpoint_callback,
    progress_bar=True
)

model.save("cube_flip_her_30min")
print("訓練完成！模型已存到 cube_flip_her_30min.zip")
train_env.close()