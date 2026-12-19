"""
DQN with deadline-feasibility action masking (night-3 variant, revision).

A node is masked when its estimated latency for the current task exceeds the
task deadline. The estimate is already part of the state (features 15-18 hold
min(latency / deadline, 10) / 10), so the mask needs no extra information:
latency <= deadline  <=>  feature <= 0.1. When no node can meet the deadline,
no node is masked. The idea follows the SLA-aware action pruning of SLA-DRL
(Yamsani, Scientific Reports 2026, doi:10.1038/s41598-026-40237-8).

The mask is applied in three places so that training and acting agree:
  * the Q-network output (greedy action and the max in the TD target),
  * epsilon-greedy exploration (random actions are drawn among feasible nodes),
  * nothing else changes: same network, loss, replay and hyper-parameters as DQN.
During the first `learning_starts` steps SB3 draws uniform random actions; these
are left unmasked, exactly as for the unmasked DQN.
"""
import numpy as np
import torch as th
from stable_baselines3 import DQN
from stable_baselines3.dqn.policies import DQNPolicy, QNetwork

LAT_FEATURES = slice(15, 19)     # 5 one-hot + 3 attributes + 4 node + 3 link backlogs = 15
FEASIBLE_MAX = 0.1 + 1e-6        # feature value of latency == deadline (float32 tolerance)
MASK_VALUE = -1e6


def feasible_np(obs_row: np.ndarray) -> np.ndarray:
    ok = np.flatnonzero(np.asarray(obs_row)[LAT_FEATURES] <= FEASIBLE_MAX)
    return ok if len(ok) else np.arange(4)


class MaskedQNetwork(QNetwork):
    def forward(self, obs: th.Tensor) -> th.Tensor:
        q = super().forward(obs)
        feas = obs[:, LAT_FEATURES] <= FEASIBLE_MAX
        feas = feas | ~feas.any(dim=1, keepdim=True)      # nothing feasible -> allow all
        return q.masked_fill(~feas, MASK_VALUE)


class MaskedDQNPolicy(DQNPolicy):
    def make_q_net(self) -> QNetwork:
        net_args = self._update_features_extractor(self.net_args, features_extractor=None)
        return MaskedQNetwork(**net_args).to(self.device)


class MaskedDQN(DQN):
    def predict(self, observation, state=None, episode_start=None, deterministic=False):
        if not deterministic and np.random.rand() < self.exploration_rate:
            obs = np.asarray(observation)
            if obs.ndim == 2:
                action = np.array([np.random.choice(feasible_np(row)) for row in obs])
            else:
                action = np.array(np.random.choice(feasible_np(obs)))
            return action, state
        return self.policy.predict(observation, state, episode_start, deterministic)
