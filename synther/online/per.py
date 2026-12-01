"""Proportional prioritized experience replay (Schaul et al. 2016) over REDQ's real ReplayBuffer.

Only the sampling indices and importance weights live here; the transitions stay in the ReplayBuffer.
"""
import numpy as np


class SumTree:
    def __init__(self, capacity):
        # The vectorized descent in find() assumes every leaf is at the same depth, i.e. a power-of-two leaf count.
        # (With 1e6 leaves the tree has leaves at two depths and find() indexed past the array once the buffer
        # held more than 2**20 - 1e6 = 48,576 transitions.) Unused leaves keep priority 0 and are never sampled.
        self.capacity = 1 << int(np.ceil(np.log2(max(capacity, 2))))
        self.tree = np.zeros(2 * self.capacity, dtype=np.float64)   # leaves at [capacity, 2 * capacity)

    @property
    def total(self):
        return self.tree[1]

    def update(self, idxs, priorities):
        pos = np.asarray(idxs) + self.capacity
        self.tree[pos] = priorities
        pos = np.unique(pos // 2)
        while pos.size and pos[0] >= 1:
            self.tree[pos] = self.tree[2 * pos] + self.tree[2 * pos + 1]
            pos = np.unique(pos // 2)
            pos = pos[pos >= 1]

    def find(self, values):
        """Leaf index for each cumulative value (vectorized descent)."""
        pos = np.ones(len(values), dtype=np.int64)
        values = values.copy()
        while pos[0] < self.capacity:
            left = 2 * pos
            go_right = values > self.tree[left]
            values = np.where(go_right, values - self.tree[left], values)
            pos = np.where(go_right, left + 1, left)
        return pos - self.capacity


class PrioritizedIndex:
    def __init__(self, capacity, alpha=0.6, beta0=0.4, beta_steps=100_000, eps=1e-6):
        self.tree = SumTree(capacity)
        self.alpha, self.beta0, self.beta_steps, self.eps = alpha, beta0, beta_steps, eps
        self.max_priority = 1.0
        self.n_sampled = 0

    def add(self, idx):
        self.tree.update([idx], [self.max_priority ** self.alpha])

    def sample(self, batch_size, size):
        total = self.tree.total
        bounds = np.linspace(0, total, batch_size + 1)                      # stratified, as in the paper
        values = np.random.uniform(bounds[:-1], bounds[1:])
        idxs = np.clip(self.tree.find(np.minimum(values, total - 1e-9)), 0, size - 1)
        p = self.tree.tree[idxs + self.tree.capacity] / total
        beta = min(1.0, self.beta0 + (1 - self.beta0) * self.n_sampled / self.beta_steps)
        self.n_sampled += 1
        w = (size * np.maximum(p, 1e-12)) ** (-beta)
        return idxs, (w / w.max()).astype(np.float32)

    def update(self, idxs, td_errors):
        pr = np.abs(td_errors) + self.eps
        self.max_priority = max(self.max_priority, float(pr.max()))
        self.tree.update(idxs, pr ** self.alpha)
