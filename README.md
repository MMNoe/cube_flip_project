# Cube Flipping with Dexterous Manipulation in MuJoCo Simulation

> Independent Study Project | June 2026  
> Simulator: MuJoCo | Framework: Gymnasium-Robotics | Algorithm: SAC + HER

---

## Project Overview

This project trains a reinforcement learning agent to flip a cube 180 degrees around the Y-axis using a Shadow Dexterous Hand (24 DoF) in MuJoCo simulation. It serves as a simulation-first foundation for future sim-to-real transfer to the YAM robotic arm with a dexterous hand.

The core contribution is a custom `CubeFlipWrapper` that redefines the Gymnasium-Robotics manipulation environment as a specific 180-degree flip task, with a dense quaternion-based reward function designed to guide learning through the high-dimensional action space.

---

## Demo

![Cube Flip Demo](cube_flip_demo.gif)

---

## Project Structure

```
cube_flip_project/
│
├── cube_flip_env.py          # Custom CubeFlipWrapper (core contribution)
├── train.py                  # SAC + HER training script
├── generate_results.py       # Evaluate policy and generate result plots
├── plot_training_curve.py    # Plot training curves from monitor logs
├── record_video.py           # Record GIF and screenshots of trained policy
│
├── checkpoints_her/          # Model checkpoints saved during training
├── logs_her/                 # TensorBoard training logs (HER)
├── monitor_logs/             # Episode reward logs (training.monitor.csv)
│
├── results.png               # Evaluation result plots
├── training_curve.png        # Training curve plots
├── cube_flip_demo.gif        # Simulation demo video
└── screenshot_1.png          # Simulation screenshot
```

---

## Environment

| Component | Details |
|---|---|
| Simulator | MuJoCo 3.9.0 |
| Framework | Gymnasium-Robotics 1.4.2 |
| Base environment | `HandManipulateBlockRotateXYZ-v1` |
| Robot | Shadow Dexterous Hand (24 DoF) |
| Observation space | 61-dimensional |
| Action space | 20-dimensional continuous |
| Goal representation | 7-dimensional (xyz + quaternion) |

---

## Custom Task: CubeFlipWrapper

The base Gymnasium-Robotics environment defines the task as reaching a randomly sampled target orientation. `CubeFlipWrapper` redefines this as a specific **180-degree Y-axis flip**.

### How it works

1. At episode start, record the cube's initial quaternion `q0`
2. Compute the target quaternion by applying a 180-degree Y-axis rotation:
   ```
   q_Y180 = [0, 1, 0, 0]
   q_target = quat_multiply(q_Y180, q0)
   ```
3. At each timestep, compute the angular difference:
   ```
   angle_diff = 2 * arccos( |q_current . q_target| )
   ```

### Reward Function

| Component | Condition | Value |
|---|---|---|
| Main reward | Always | `-angle_diff / pi` (range: -1 to 0) |
| Near-target bonus | `angle_diff < 45°` | `+0.5` |
| Close bonus | `angle_diff < 20°` | `+1.0` |
| Success bonus | `angle_diff < 20°` | `+10.0` + terminate |

---

## Installation

```bash
# Create conda environment
conda create -n cube_flip python=3.10
conda activate cube_flip

# Install dependencies
pip install mujoco
pip install gymnasium-robotics
pip install stable-baselines3
pip install tensorboard tqdm rich
```

---

## Usage

### Test the environment
```bash
python cube_flip_env.py
```

### Train from scratch
```bash
python train.py
```

### Evaluate and generate result plots
```bash
python generate_results.py
```

### Plot training curves
```bash
python plot_training_curve.py
```

### Record demo video
```bash
python record_video.py
```

---

## Results

Training was conducted on CPU only (Intel, no GPU) for approximately 190,000 timesteps.

| Metric | Value |
|---|---|
| Total timesteps | 190,000 |
| Success rate | 0% |
| Mean reward (Stage 1) | -91.1 |
| Mean reward (Stage 5) | -88.2 |
| Reward improvement | +2.9 |
| Best angle difference (eval) | 68.7° |
| Equivalent rotation achieved | ~111° out of 180° |

Despite a 0% success rate, the agent demonstrated consistent learning: reward improved monotonically across all training stages, and the best evaluation episode achieved approximately 111 degrees of rotation toward the 180-degree target.

---

## Why Success Rate is 0%

The task requires compute resources far beyond what was available:

- **Required**: Hundreds of parallel CPU workers, billions of timesteps (per OpenAI 2018 paper)
- **Available**: Single CPU core, ~190,000 timesteps

The pipeline is fully functional and ready to scale when GPU resources become available.



---

## Dependencies

| Package | Version |
|---|---|
| Python | 3.10 |
| MuJoCo | 3.9.0 |
| Gymnasium-Robotics | 1.4.2 |
| Stable-Baselines3 | 2.8.0 |
| PyTorch | 2.12.0 |
| TensorBoard | latest |

---

## References

1. Andrychowicz, M. et al. (2020). Learning Dexterous In-Hand Manipulation. *IJRR*.
2. Gupta, A. et al. (2021). A System for General In-Hand Object Re-Orientation. *CoRL 2021*.
3. Dafle, N. C. et al. (2014). Extrinsic Dexterity: In-Hand Manipulation with External Forces. *ICRA 2014*.
4. Haarnoja, T. et al. (2018). Soft Actor-Critic. *ICML 2018*.
5. Andrychowicz, M. et al. (2017). Hindsight Experience Replay. *NeurIPS 2017*.
6. Farama Foundation. Gymnasium-Robotics. https://robotics.farama.org
