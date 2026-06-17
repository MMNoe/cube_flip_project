import numpy as np
import gymnasium as gym
import gymnasium_robotics

gym.register_envs(gymnasium_robotics)


def quat_multiply(q1, q2):
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2
    ])


def quat_angle_diff(q1, q2):
    q1 = q1 / np.linalg.norm(q1)
    q2 = q2 / np.linalg.norm(q2)
    dot = np.clip(np.abs(np.dot(q1, q2)), 0.0, 1.0)
    return 2.0 * np.arccos(dot)


def quat_rotate_y_180():
    return np.array([0.0, 1.0, 0.0, 0.0])


class CubeFlipWrapper(gym.Wrapper):

    def __init__(self, env, success_threshold_deg=20.0):
        super().__init__(env)
        self.success_threshold = np.radians(success_threshold_deg)
        self.initial_quat = None
        self.target_quat = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # achieved_goal = [x, y, z, qx, qy, qz, qw]
        self.initial_quat = obs["achieved_goal"][3:7].copy()
        self.initial_quat = self.initial_quat / np.linalg.norm(self.initial_quat)

        y180 = quat_rotate_y_180()
        self.target_quat = quat_multiply(y180, self.initial_quat)
        self.target_quat = self.target_quat / np.linalg.norm(self.target_quat)

        return obs, info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)

        current_quat = obs["achieved_goal"][3:7]
        current_quat = current_quat / np.linalg.norm(current_quat)

        angle_diff = quat_angle_diff(current_quat, self.target_quat)

        reward = -angle_diff / np.pi

        if angle_diff < np.radians(45):
            reward += 0.5
        if angle_diff < np.radians(20):
            reward += 1.0
        if angle_diff < self.success_threshold:
            reward += 10.0
            terminated = True
            info["flip_success"] = True
        else:
            info["flip_success"] = False

        info["angle_diff_deg"] = np.degrees(angle_diff)

        return obs, reward, terminated, truncated, info


if __name__ == "__main__":
    import time

    base_env = gym.make("HandManipulateBlockRotateXYZ-v1", render_mode="human")
    env = CubeFlipWrapper(base_env, success_threshold_deg=20.0)

    obs, info = env.reset()
    print("Wrapper 啟動成功！")
    print(f"初始 quaternion: {env.initial_quat.round(3)}")
    print(f"目標 quaternion: {env.target_quat.round(3)}")

    for i in range(500):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        time.sleep(0.01)

        if i % 50 == 0:
            print(f"Step {i:3d} | reward={reward:.3f} | "
                  f"角度差={info['angle_diff_deg']:.1f}°")

        if terminated or truncated:
            obs, info = env.reset()

    env.close()