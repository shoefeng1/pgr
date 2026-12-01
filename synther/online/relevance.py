"""Relevance functions for prioritized generative replay.

A relevance function scores real transitions. The diffusion model is conditioned on that score, and
sampling asks for the top `cond_top_frac` of it (see CondDistri in synther/diffusion/elucidated_diffusion.py).

    score(obs, next_obs, act, rew, done) -> np.ndarray of shape (n,)     (numpy in, numpy out)

Selected with the gin binding `redq_sac.relevance`:
    'curiosity'            ICM forward-model error (the PGR paper's default; agent.cond_net)
    'td_error'             |y - mean_i Q_i(s, a)| with the agent's own REDQ target y
    'reward'               the environment reward
    'curiosity_penalized'  z(curiosity) - lam * z(disagreement), disagreement from a forward-model ensemble
                           (Step 4: "curious, but only where the model of the dynamics can be trusted")
    'constant'             all ones (conditioning carries no information; use cfg_scale = 0 for SynthER)

`ForwardEnsemble` is also used by the post-hoc filter (redq_sac.filter_frac) in online_cond.py.
"""
import gin
import numpy as np
import torch
import torch.nn as nn

BATCH = 4096


def _batched(n, fn):
    out = np.empty(n, dtype=np.float32)
    for i in range(0, n, BATCH):
        out[i:i + BATCH] = fn(slice(i, min(i + BATCH, n)))
    return out


def _zscore(x):
    return (x - x.mean()) / (x.std() + 1e-8)


class ForwardEnsemble(nn.Module):
    """K independent MLPs predicting the state change s' - s from (s, a), each trained on its own bootstrap
    minibatches. Disagreement = mean over state dims of the variance across members (in normalized units)."""

    def __init__(self, obs_dim, act_dim, k=5, hidden=256, device="cpu"):
        super().__init__()
        self.k, self.device = k, device
        self.members = nn.ModuleList([
            nn.Sequential(nn.Linear(obs_dim + act_dim, hidden), nn.SiLU(),
                          nn.Linear(hidden, hidden), nn.SiLU(),
                          nn.Linear(hidden, obs_dim)) for _ in range(k)])
        self.register_buffer("x_mu", torch.zeros(obs_dim + act_dim))
        self.register_buffer("x_sd", torch.ones(obs_dim + act_dim))
        self.register_buffer("y_mu", torch.zeros(obs_dim))
        self.register_buffer("y_sd", torch.ones(obs_dim))
        self.to(device)

    def _x(self, obs, act):
        x = torch.as_tensor(np.concatenate([obs, act], 1), dtype=torch.float32, device=self.device)
        return (x - self.x_mu) / self.x_sd

    def fit(self, buffer, steps=2000, batch_size=256, lr=1e-3):
        n = buffer.size
        obs, act, nxt = buffer.obs1_buf[:n], buffer.acts_buf[:n], buffer.obs2_buf[:n]
        x = np.concatenate([obs, act], 1)
        y = nxt - obs
        self.x_mu.copy_(torch.as_tensor(x.mean(0))); self.x_sd.copy_(torch.as_tensor(x.std(0) + 1e-6))
        self.y_mu.copy_(torch.as_tensor(y.mean(0))); self.y_sd.copy_(torch.as_tensor(y.std(0) + 1e-6))
        X = (torch.as_tensor(x, device=self.device) - self.x_mu) / self.x_sd
        Y = (torch.as_tensor(y, device=self.device) - self.y_mu) / self.y_sd
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        self.train()
        for _ in range(steps):
            idx = torch.randint(0, n, (self.k, batch_size), device=self.device)   # one bootstrap batch per member
            loss = sum(((m(X[i]) - Y[i]) ** 2).mean() for m, i in zip(self.members, idx))
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.eval()
        return float(loss) / self.k

    @torch.no_grad()
    def disagreement(self, obs, act):
        x = self._x(obs, act)
        preds = torch.stack([m(x) for m in self.members])           # (k, n, obs_dim), normalized units
        return preds.var(0).mean(1).cpu().numpy()

    @torch.no_grad()
    def predict_next(self, obs, act):
        x = self._x(obs, act)
        d = torch.stack([m(x) for m in self.members]).mean(0) * self.y_sd + self.y_mu
        return obs + d.cpu().numpy()


@gin.configurable
class Relevance:
    """Callable scorer bound to the agent (and an ensemble, for 'curiosity_penalized')."""

    def __init__(self, name, agent, ensemble=None, penalty=1.0):
        self.name, self.agent, self.ensemble, self.penalty = name, agent, ensemble, penalty
        if name == "curiosity_penalized" and ensemble is None:
            raise ValueError("'curiosity_penalized' needs a ForwardEnsemble")

    def _curiosity(self, obs, next_obs, act, rew, done):
        net = self.agent.cond_net
        net.eval()
        with torch.no_grad():
            return _batched(len(obs), lambda s: net.compute_reward(obs[s], next_obs[s], act[s], None, None)
                            .squeeze(1).cpu().numpy())

    def _td_error(self, obs, next_obs, act, rew, done):
        ag = self.agent

        def one(s):
            t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=ag.device)
            o, o2, a = t(obs[s]), t(next_obs[s]), t(act[s])
            r, d = t(rew[s])[:, None], t(done[s])[:, None]
            y, _ = ag.get_redq_q_target_no_grad(o2, r, d)
            with torch.no_grad():
                q = torch.cat([qn(torch.cat([o, a], 1)) for qn in ag.q_net_list], 1).mean(1, keepdim=True)
            return (y - q).abs().squeeze(1).cpu().numpy()
        return _batched(len(obs), one)

    def __call__(self, obs, next_obs, act, rew, done):
        if self.name == "curiosity":
            return self._curiosity(obs, next_obs, act, rew, done)
        if self.name == "td_error":
            return self._td_error(obs, next_obs, act, rew, done)
        if self.name == "reward":
            return np.asarray(rew, dtype=np.float32).copy()
        if self.name == "constant":
            return np.ones(len(obs), dtype=np.float32)
        if self.name == "curiosity_penalized":
            cur = self._curiosity(obs, next_obs, act, rew, done)
            dis = self.ensemble.disagreement(obs, act)
            return (_zscore(cur) - self.penalty * _zscore(dis)).astype(np.float32)
        raise ValueError(f"Unknown relevance {self.name!r}")
