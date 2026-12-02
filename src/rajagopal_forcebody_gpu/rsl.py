"""rsl-rl (6.x) interface of the Warp environment."""
import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict


class RslVecEnv(VecEnv):
    def __init__(self, env, cfg=None):
        self.env = env
        self.num_envs, self.num_actions, self.device = env.N, env.num_actions, env.device
        self.max_episode_length = env.horizon
        self.cfg = cfg or {}

    @property
    def episode_length_buf(self):
        return self.env.steps

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self.env.steps[:] = value

    def get_observations(self):
        return TensorDict({"policy": self.env.obs()}, batch_size=[self.num_envs])

    def step(self, actions):
        obs, rew, bad, trunc, info = self.env.step(actions)
        extras = {"time_outs": trunc, "log": {"/track/joint_err_max_deg": torch.nan_to_num(info["err_rot_deg"], nan=0.0, posinf=0.0).mean(), "/track/terminated_frac": bad.float().mean()}}
        return TensorDict({"policy": obs}, batch_size=[self.num_envs]), rew, (bad | trunc), extras
