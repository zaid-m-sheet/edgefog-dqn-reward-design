"""Environment with four extra features and the Q-network that adds learned corrections to a rule."""
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.dqn.policies import DQNPolicy, QNetwork


def make_env_class(sim):
    calib = None
    if sim == "cal":
        import calib_env as calib
    import edge_fog_env as E

    def added(t, n):
        """Busy time (s) that the task adds to node n and its link."""
        comp = calib.COMP[n][t.ttype] if calib else t.mi / E.NODES[n]["mips"]
        link = E.LINKS[n]
        return comp + (0.0 if link is None else t.kb * 8 / (link["mbps"] * 1000))

    class Env(E.EdgeFogEnv):
        def __init__(self, *x, **k):
            super().__init__(*x, **k)
            self.observation_space = spaces.Box(0, 1, (27,), np.float32)

        def _obs(self):
            return np.concatenate([super()._obs(), [min(added(self.task, n) / 5, 1) for n in E.NODE_LIST]]).astype(np.float32)

    return Env, E


class GuidedQ(QNetwork):
    kappa = None

    def forward(self, obs):
        f = super().forward(obs)
        if self.kappa is None:
            return f
        o = obs.float()
        lat, ene, add = o[:, 15:19] * 10, o[:, 19:23] * 10, o[:, 23:27] * 5
        return f - (0.7 * lat + 0.3 * ene + (lat > 1.0).float() + self.kappa * add)


class GuidedPolicy(DQNPolicy):
    def __init__(self, *x, kappa=None, **k):
        self._kappa = kappa
        super().__init__(*x, **k)

    def make_q_net(self):
        n = GuidedQ(**self._update_features_extractor(self.net_args, features_extractor=None)).to(self.device)
        n.kappa = self._kappa
        if self._kappa is not None:
            with torch.no_grad():
                n.q_net[-1].weight.mul_(0.01)
                n.q_net[-1].bias.zero_()
        return n
