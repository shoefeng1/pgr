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
    'path_frontier'        max(rank(curiosity), rank(G)), G = discounted return-to-go of the transition within
                           its own real episode (agent.rtg_buf, filled by online_cond.py at each episode end).
                           Ranks are the fraction of the buffer with a strictly smaller value, so G = 0 everywhere
                           (goal never reached) leaves the curiosity ranking unchanged. See docs/PLAN.md.
    'return_to_go'         rank(G) alone (ablation of 'path_frontier')
    'constant'             all ones (conditioning carries no information; use cfg_scale = 0 for SynthER)

The diffusion model is conditioned on the score VALUE (a continuous scalar); at sampling time the condition is
drawn from the scores of the top `cond_top_frac` transitions, then classifier-free guidance is applied.

`ForwardEnsemble` is also used by the post-hoc filters in online_cond.py: `filter_frac` (drop the most-uncertain
fraction) and `ValidityFilter` (drop transitions unlike any real one; redq_sac.filter_mode = 'validity').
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


def _rank01(x):
    """Fraction of entries strictly smaller than each entry (ties share the lowest rank; all-equal -> all 0)."""
    x = np.asarray(x)
    s = np.sort(x)
    return (np.searchsorted(s, x, side="left") / len(x)).astype(np.float32)


def episode_return_to_go(rews, gamma):
    """Discounted return-to-go within one episode: G_t = sum_{k>=t} gamma^(k-t) r_k."""
    g = np.empty(len(rews), dtype=np.float32)
    acc = 0.0
    for i in range(len(rews) - 1, -1, -1):
        acc = float(rews[i]) + gamma * acc
        g[i] = acc
    return g


def nn_distance(query, ref, device="cpu", chunk=4096):
    """Euclidean distance from each query row to its nearest row in ref (torch, chunked)."""
    r = torch.as_tensor(ref, dtype=torch.float32, device=device)
    out = np.empty(len(query), dtype=np.float32)
    for i in range(0, len(query), chunk):
        q = torch.as_tensor(query[i:i + chunk], dtype=torch.float32, device=device)
        out[i:i + chunk] = torch.cdist(q, r).min(1).values.cpu().numpy()
    return out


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

    def fit(self, buffer, steps=2000, batch_size=256, lr=1e-3, train_idx=None):
        """Fit on the filled buffer, or only on `train_idx` (e.g. to keep a held-out set for calibration)."""
        n = buffer.size
        obs, act, nxt = buffer.obs1_buf[:n], buffer.acts_buf[:n], buffer.obs2_buf[:n]
        if train_idx is not None:
            obs, act, nxt = obs[train_idx], act[train_idx], nxt[train_idx]
            n = len(train_idx)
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

    def residual(self, obs, act, next_obs):
        """|generated s' - ensemble-mean prediction|, per state dim in units of the real |s' - s| spread."""
        out = np.empty(len(obs), dtype=np.float32)
        sd = self.y_sd.cpu().numpy()
        for i in range(0, len(obs), BATCH):
            s = slice(i, i + BATCH)
            out[s] = np.linalg.norm((next_obs[s] - self.predict_next(obs[s], act[s])) / sd, axis=1)
        return out


class ValidityFilter:
    """Reject synthetic transitions that look unlike real ones (no maze map or goal information is used):

      nn   distance from the generated s' to the nearest real s' (state dims scaled by the real std):
           catches states the agent can never be in, e.g. inside walls
      res  distance from the generated s' to a forward-model prediction from the generated (s, a):
           catches transitions with the wrong dynamics

    Each threshold is the `quantile` of the same statistic on held-out REAL transitions (not tuned on results),
    so about (1 - quantile) of genuine transitions would fail each test.
    """

    def __init__(self, buffer, obs_dim, act_dim, device="cpu", k=5, steps=2000, quantile=0.99,
                 holdout_frac=0.05, seed=0, nn_dims=None):
        n = buffer.size
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        n_hold = max(1, int(holdout_frac * n))
        hold, train = np.sort(perm[:n_hold]), np.sort(perm[n_hold:])
        self.ensemble = ForwardEnsemble(obs_dim, act_dim, k=k, device=device)
        self.loss = self.ensemble.fit(buffer, steps=steps, train_idx=train)
        self.device = device
        self.dims = list(range(obs_dim)) if nn_dims is None else list(nn_dims)
        nxt = buffer.obs2_buf[:n][:, self.dims]
        self.scale = nxt[train].std(0) + 1e-6
        self.ref = nxt[train] / self.scale
        o, a, o2 = buffer.obs1_buf[:n][hold], buffer.acts_buf[:n][hold], buffer.obs2_buf[:n][hold]
        self.nn_thr = float(np.quantile(nn_distance(o2[:, self.dims] / self.scale, self.ref, device), quantile))
        self.res_thr = float(np.quantile(self.ensemble.residual(o, a, o2), quantile))

    def scores(self, obs, act, next_obs):
        """(nn distance, forward residual) for each synthetic transition."""
        nn_d = nn_distance(next_obs[:, self.dims] / self.scale, self.ref, self.device)
        return nn_d, self.ensemble.residual(obs, act, next_obs)

    def __call__(self, obs, act, next_obs, budget=None):
        """Returns (kept mask, nn distances, residuals).

        budget=None: keep transitions that pass both real-calibrated thresholds.
        budget=f:    drop the fraction f with the highest max(rank(nn), rank(residual)) (same budget semantics
                     as the disagreement filter, redq_sac.filter_frac).
        """
        nn_d, res = self.scores(obs, act, next_obs)
        if budget is None:
            return (nn_d <= self.nn_thr) & (res <= self.res_thr), nn_d, res
        sc = np.maximum(_rank01(nn_d), _rank01(res))
        kept = np.ones(len(sc), dtype=bool)
        n_drop = int(round(budget * len(sc)))
        if n_drop > 0:
            kept[np.argsort(sc, kind="stable")[-n_drop:]] = False   # exactly `budget`, even with tied scores
        return kept, nn_d, res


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
        if self.name in ("path_frontier", "return_to_go"):
            # Called by CondDistri on the whole filled buffer, in buffer order, so rows align with rtg_buf.
            g = self.agent.rtg_buf[:len(obs)]
            if self.name == "return_to_go":
                return _rank01(g)
            cur = self._curiosity(obs, next_obs, act, rew, done)
            return np.maximum(_rank01(cur), _rank01(g))
        raise ValueError(f"Unknown relevance {self.name!r}")
