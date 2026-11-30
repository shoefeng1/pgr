"""Alternative relevance/conditioning-signal scorers for REDQRLPDCondAgent.

Each scorer stands in for `Curiosity` (see `conditional_nets.py`) as `agent.cond_net`.
`CondDistri` (synther/diffusion/elucidated_diffusion.py) calls it one of two ways:
  - `compute_reward(obs, next_state, action, reward, done)` for a single minibatch
    (works when the score only needs the local transition, e.g. TD error), or
  - `compute_reward_full(buffer)` for the whole buffer at once (needed when the score
    depends on context beyond one transition, e.g. a return-to-go that needs the rest
    of the episode).
`CondDistri` prefers `compute_reward_full` when present.

Scorers with learnable parameters (`Curiosity`, `RNDRelevance`) are `nn.Module`s that
also implement `forward_loss(state, next_state, action)`; the agent trains them once per
environment step on real data only. Scorers without parameters (`TDErrorRelevance`,
`ReturnRelevance`, `QDisagreementRelevance`, `KNNNoveltyRelevance`) have no-op
`.train()`/`.eval()`. Leaving `agent.cond_optimizer = None` for these (see
`REDQRLPDCondAgent.__init__`) is what makes `REDQRLPDCondAgent.train()` skip the backward pass.

| relevance_type   | Score                                            | Signal type            |
| ---------------- | ------------------------------------------------ | ---------------------- |
| 'curiosity'      | ICM forward-model error in feature space          | novelty of dynamics    |
| 'rnd'            | Random network distillation error on s'           | novelty of states      |
| 'knn_novelty'    | Distance from s' to its k-th nearest neighbor     | sparsity of coverage   |
| 'q_disagreement' | Std of the Q ensemble at (s, a)                   | critic uncertainty     |
| 'td_error'       | |TD target - mean Q(s, a)|                        | critic error           |
| 'return'         | Discounted return-to-go within the episode        | task progress          |
"""
import gin
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from synther.device import get_device


class TDErrorRelevance:
    """Relevance = |TD target - mean ensemble Q(s, a)|, reusing the REDQ agent's own
    target computation (same q_target_mode, same num_min subsampling) so the signal
    matches what the critics are actually being trained against.
    """

    def __init__(self, agent):
        self.agent = agent

    def train(self):
        pass

    def eval(self):
        pass

    def compute_reward(self, state, next_state, action, reward, done):
        agent = self.agent
        state = torch.from_numpy(state).float().to(agent.device)
        next_state = torch.from_numpy(next_state).float().to(agent.device)
        action = torch.from_numpy(action).float().to(agent.device)
        reward = torch.from_numpy(reward).float().to(agent.device)
        done = torch.from_numpy(done).float().to(agent.device)

        with torch.no_grad():
            y_q, _ = agent.get_redq_q_target_no_grad(next_state, reward, done)
            q_pred = torch.cat(
                [q_net(torch.cat([state, action], 1)) for q_net in agent.q_net_list], dim=1
            ).mean(dim=1, keepdim=True)
            td_error = (y_q - q_pred).abs()

        return td_error


class ReturnRelevance:
    """Relevance = discounted Monte-Carlo return-to-go.

    Episode boundaries come from the buffer's own `done_buf | trunc_buf` (see
    TruncReplayBuffer in redq_rlpd_agent.py) rather than an assumed fixed episode length,
    so this is correct for early-terminating episodes and for runs that mix episode
    lengths.
    """

    def __init__(self, gamma):
        self.gamma = gamma

    def train(self):
        pass

    def eval(self):
        pass

    def compute_reward_full(self, buffer):
        n = buffer.size
        rews = buffer.rews_buf[:n]
        ep_end = (buffer.done_buf[:n] > 0) | (buffer.trunc_buf[:n] > 0)

        # Visit transitions newest -> oldest so the discounted sum only accumulates
        # within one episode. Once the buffer has wrapped (size == max_size), raw array
        # index no longer matches chronological order -- the oldest slot is `buffer.ptr`
        # (about to be overwritten next) -- so walk the ring in true time order instead.
        if buffer.size == buffer.max_size:
            order = np.concatenate([np.arange(buffer.ptr, buffer.max_size), np.arange(0, buffer.ptr)])
        else:
            order = np.arange(n)

        returns = np.zeros_like(buffer.rews_buf)
        rtg = 0.0
        for idx in order[::-1]:
            if ep_end[idx]:
                rtg = 0.0
            rtg = rews[idx] + self.gamma * rtg
            returns[idx] = rtg
        return returns


class QDisagreementRelevance:
    """Relevance = standard deviation of the critic ensemble's Q(s, a).

    This is an epistemic-uncertainty signal that costs nothing extra: the critics are
    already trained. It is high where the critics have seen few transitions, and it does
    not depend on how well the dynamics can be predicted, so wall contacts in a maze
    should not dominate it the way they dominate curiosity. With num_Q = 2 the score is
    |Q1 - Q2| / 2, which is noisy; it becomes smoother with the 10-critic REDQ setup.
    """

    def __init__(self, agent):
        self.agent = agent

    def train(self):
        pass

    def eval(self):
        pass

    def compute_reward(self, state, next_state, action, reward, done):
        agent = self.agent
        state = torch.from_numpy(state).float().to(agent.device)
        action = torch.from_numpy(action).float().to(agent.device)
        sa = torch.cat([state, action], 1)
        with torch.no_grad():
            qs = torch.cat([q_net(sa) for q_net in agent.q_net_list], dim=1)
        return qs.std(dim=1, unbiased=False, keepdim=True)


class _RunningMeanStd(nn.Module):
    """Running per-dimension mean and variance (parallel Welford update), kept as buffers."""

    def __init__(self, dim, eps=1e-4):
        super().__init__()
        self.register_buffer('mean', torch.zeros(dim))
        self.register_buffer('var', torch.ones(dim))
        self.register_buffer('count', torch.tensor(eps))

    @torch.no_grad()
    def update(self, x):
        batch_mean, batch_var, batch_count = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.mean += delta * batch_count / total
        m2 = self.var * self.count + batch_var * batch_count + delta.pow(2) * self.count * batch_count / total
        self.var = m2 / total
        self.count = total

    def normalize(self, x, clip=5.0):
        return ((x - self.mean) / (self.var.sqrt() + 1e-8)).clamp(-clip, clip)


def _mlp(in_dim, hidden, out_dim, n_hidden):
    layers, d = [], in_dim
    for _ in range(n_hidden):
        layers += [nn.Linear(d, hidden), nn.LeakyReLU()]
        d = hidden
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


@gin.configurable
class RNDRelevance(nn.Module):
    """Relevance = random network distillation error on the next state (Burda et al., 2019).

    A fixed, randomly initialized target network embeds s'. A predictor network learns to
    match that embedding on real transitions. States the agent has visited often get a
    small error; rarely visited states get a large one. Unlike ICM curiosity, RND scores
    the state alone, so it measures how often a state was visited, not how hard the
    dynamics there are to predict. That separation is the point of comparing the two in
    a maze, where curiosity peaks at walls.

    Inputs are whitened with running statistics (updated during `forward_loss`) and
    clipped to [-5, 5], as in the original paper; without this, RND on raw low-dimensional
    states mostly tracks the scale of each dimension.

    `obs_dims` restricts the input to a subset of observation dimensions, e.g. (0, 1) for
    the (x, y) position in a maze, so velocity does not inflate novelty.
    """

    def __init__(self, obs_dim, hidden_size=256, feature_dim=64, obs_dims=None):
        super().__init__()
        self.obs_dims = list(obs_dims) if obs_dims is not None else None
        in_dim = len(self.obs_dims) if self.obs_dims is not None else obs_dim
        self.obs_rms = _RunningMeanStd(in_dim)
        self.target = _mlp(in_dim, hidden_size, feature_dim, n_hidden=2)
        self.predictor = _mlp(in_dim, hidden_size, feature_dim, n_hidden=3)
        self.target.requires_grad_(False)

    @property
    def device(self):
        return next(self.parameters()).device

    def _select(self, x):
        return x[:, self.obs_dims] if self.obs_dims is not None else x

    def _errors(self, next_state):
        x = self.obs_rms.normalize(self._select(next_state))
        with torch.no_grad():
            target = self.target(x)
        return F.mse_loss(self.predictor(x), target, reduction='none').mean(1, keepdim=True)

    def forward_loss(self, state, next_state, action):
        self.obs_rms.update(self._select(next_state))
        return self._errors(next_state).mean()

    def compute_reward(self, state, next_state, action, reward, done):
        next_state = torch.from_numpy(next_state).float().to(self.device)
        with torch.no_grad():
            return self._errors(next_state)


@gin.configurable
class KNNNoveltyRelevance:
    """Relevance = distance from s' to its k-th nearest neighbor among buffer states.

    This is a particle-based density estimate (as in APT, Liu & Abbeel 2021): a large
    distance means the region around s' is sparsely covered by real data. It has no
    network to train, so it is reliable from the first diffusion retrain, and its
    meaning is easy to read in a maze when `obs_dims` selects the (x, y) position.

    Every buffer state is compared against a random reference subset of at most
    `num_reference` states, so the cost is O(buffer size * num_reference). Each
    dimension is standardized by its buffer standard deviation before measuring distance.
    """

    def __init__(self, k=10, num_reference=20_000, obs_dims=None, chunk_size=4096, seed=0):
        self.k = k
        self.num_reference = num_reference
        self.obs_dims = list(obs_dims) if obs_dims is not None else None
        self.chunk_size = chunk_size
        self.rng = np.random.default_rng(seed)

    def train(self):
        pass

    def eval(self):
        pass

    def compute_reward_full(self, buffer):
        n = buffer.size
        x = buffer.obs2_buf[:n]
        if self.obs_dims is not None:
            x = x[:, self.obs_dims]
        x = (x - x.mean(0)) / (x.std(0) + 1e-6)

        n_ref = min(n, self.num_reference)
        ref_idx = self.rng.choice(n, size=n_ref, replace=False)
        # ref_pos[i] = column of buffer row i in the reference set, or -1. Used to drop
        # each state's zero distance to itself.
        ref_pos = np.full(n, -1, dtype=np.int64)
        ref_pos[ref_idx] = np.arange(n_ref)
        k = min(self.k, n_ref - 1)

        device = get_device()
        x_t = torch.from_numpy(x).float().to(device)
        ref = x_t[torch.from_numpy(ref_idx).to(device)]
        ref_pos_t = torch.from_numpy(ref_pos).to(device)

        scores = np.zeros_like(buffer.rews_buf)
        with torch.no_grad():
            for start in range(0, n, self.chunk_size):
                stop = min(start + self.chunk_size, n)
                d = torch.cdist(x_t[start:stop], ref)
                pos = ref_pos_t[start:stop]
                rows = torch.nonzero(pos >= 0).squeeze(1)
                d[rows, pos[rows]] = float('inf')
                kth = d.topk(k, dim=1, largest=False).values[:, -1]
                scores[start:stop] = kth.cpu().numpy()
        return scores
