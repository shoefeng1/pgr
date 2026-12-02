"""PointMaze (Gymnasium-Robotics) environments with a FIXED start and goal.

Env ids understood by `make_env` (synther/online/dmc_env.py):

    pointmaze-umaze           sparse reward, shortest path  6 cells, 300 steps
    pointmaze-medium          sparse reward, shortest path 11 cells, 600 steps
    pointmaze-large           sparse reward, shortest path 15 cells, 800 steps
    pointmaze-<size>-dense    same maze, dense reward exp(-dist to goal)
    pointmaze-<size>-rs       same maze and fixed goal, but the START cell is random each episode
    pointmaze-<size>-dense-rs (any free cell, as Gymnasium-Robotics does when the map has no 'r' cell).
                              Random starts let the agent occasionally begin near the goal, so the
                              sparse reward is actually observed and value can propagate back.

Design choices (keep these in the report):
  * Fixed start 'r' and goal 'g' cells, so "difficulty" means one thing per maze. The goal
    cell of each map is the cell farthest from the start by BFS shortest path.
  * continuing_task=True, reset_target=False: reaching the goal does NOT end the episode and
    the goal never moves. This means no terminal states (same as the DMC setup the code was
    tested on, so `modelled_terminals = False` stays valid). With the sparse reward, the
    episode return = number of steps spent within 0.45 of the goal, so return > 0 means success.
  * Observation = obs["observation"] = [x, y, vx, vy] only. With a fixed goal, the
    achieved/desired goal entries carry no extra information.

This module keeps its gymnasium imports inside functions, so the analysis scripts can import
MAZES / helpers without MuJoCo installed.
"""
import re

import numpy as np

# 1 = wall, 0 = free, 'r' = reset (start) cell, 'g' = goal cell.
MAZES = {
    "umaze": dict(
        map=[[1, 1, 1, 1, 1],
             [1, 'r', 0, 0, 1],
             [1, 1, 1, 0, 1],
             [1, 'g', 0, 0, 1],
             [1, 1, 1, 1, 1]],
        max_episode_steps=300, shortest_path=6),
    "medium": dict(
        map=[[1, 1, 1, 1, 1, 1, 1, 1],
             [1, 'r', 0, 1, 1, 0, 0, 1],
             [1, 0, 0, 1, 0, 0, 0, 1],
             [1, 1, 0, 0, 0, 1, 1, 1],
             [1, 0, 0, 1, 0, 0, 0, 1],
             [1, 0, 1, 0, 0, 1, 0, 1],
             [1, 0, 0, 0, 1, 'g', 0, 1],
             [1, 1, 1, 1, 1, 1, 1, 1]],
        max_episode_steps=600, shortest_path=11),
    "large": dict(
        map=[[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
             [1, 'r', 0, 0, 0, 1, 0, 0, 0, 0, 0, 1],
             [1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1],
             [1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1],
             [1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1],
             [1, 0, 0, 1, 'g', 1, 0, 0, 0, 0, 0, 1],
             [1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1],
             [1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1],
             [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]],
        max_episode_steps=800, shortest_path=15),
}

GOAL_RADIUS = 0.45      # PointMaze's success threshold
GOAL_NOISE = 0.25       # PointMaze moves the goal by U(-0.25, 0.25) in x and y at each reset (position_noise_range)
MAZE_SCALE = 1.0        # PointMaze default maze_size_scaling

_ID = re.compile(r"^pointmaze-(?P<size>[a-z]+)(?P<dense>-dense)?(?P<rs>-rs)?$")


def is_pointmaze(env_name: str) -> bool:
    return env_name.startswith("pointmaze-")


def parse_name(env_name: str):
    """-> (size, dense). Use parse_name_full for the random-start flag."""
    size, dense, _ = parse_name_full(env_name)
    return size, dense


def parse_name_full(env_name: str):
    m = _ID.match(env_name)
    if not m or m.group("size") not in MAZES:
        raise ValueError(f"Unknown PointMaze id {env_name!r}. Use pointmaze-<{'|'.join(MAZES)}>[-dense][-rs].")
    return m.group("size"), bool(m.group("dense")), bool(m.group("rs"))


# ---------------------------------------------------------------- geometry helpers (no gym needed)

def xy_to_cell(xy, maze_map, scale=MAZE_SCALE):
    """Continuous (x, y) -> integer (row, col), using PointMaze's convention
    (maze centered at the origin, row 0 at the top, +y up)."""
    xy = np.asarray(xy, dtype=np.float64)
    h, w = len(maze_map), len(maze_map[0])
    col = np.floor((xy[..., 0] + w * scale / 2) / scale).astype(int)
    row = np.floor((h * scale / 2 - xy[..., 1]) / scale).astype(int)
    return row, col


def cell_to_xy(row, col, maze_map, scale=MAZE_SCALE):
    h, w = len(maze_map), len(maze_map[0])
    return np.array([(col + 0.5) * scale - w * scale / 2, h * scale / 2 - (row + 0.5) * scale])


def wall_mask(maze_map):
    return np.array([[c == 1 for c in row] for row in maze_map], dtype=bool)


def in_wall(xy, maze_map, scale=MAZE_SCALE):
    """Boolean array: True where (x, y) lies in a wall cell or outside the map."""
    row, col = xy_to_cell(xy, maze_map, scale)
    walls = wall_mask(maze_map)
    h, w = walls.shape
    outside = (row < 0) | (row >= h) | (col < 0) | (col >= w)
    inside = np.zeros_like(outside)
    ok = ~outside
    inside[ok] = walls[row[ok], col[ok]]
    return inside | outside


def goal_xy(maze_map, scale=MAZE_SCALE):
    for i, row in enumerate(maze_map):
        for j, c in enumerate(row):
            if c == 'g':
                return cell_to_xy(i, j, maze_map, scale)
    raise ValueError("map has no goal cell")


def goal_distance_range(xy, maze_map, scale=MAZE_SCALE):
    """Smallest and largest possible distance from each (x, y) to the goal.

    The observation does not include the goal, and PointMaze places it uniformly in a square of
    half-width GOAL_NOISE around the goal cell center, so a reward is only known up to this range.
    """
    d = np.abs(np.asarray(xy) - goal_xy(maze_map, scale))
    half = GOAL_NOISE * scale
    d_min = np.linalg.norm(np.maximum(d - half, 0.0), axis=1)
    d_max = np.linalg.norm(d + half, axis=1)
    return d_min, d_max


def reward_possible(rew, next_xy, maze_map, dense=False, scale=MAZE_SCALE, dense_tol=0.1):
    """Boolean array: True where the reward can occur at next_xy for SOME goal position.

    Sparse: a reward > 0.5 needs the goal square within GOAL_RADIUS; a reward <= 0.5 needs part of
    the goal square outside it. Dense (exp(-distance)): the reward must lie in the range the goal
    square allows, within dense_tol.
    """
    rew = np.ravel(rew)
    d_min, d_max = goal_distance_range(next_xy, maze_map, scale)
    if dense:
        return (rew >= np.exp(-d_max) - dense_tol) & (rew <= np.exp(-d_min) + dense_tol)
    return np.where(rew > 0.5, d_min <= GOAL_RADIUS, d_max > GOAL_RADIUS)


# ---------------------------------------------------------------- env construction

def _latest_id(prefix: str) -> str:
    import gymnasium as gym
    ids = [k for k in gym.registry if k.startswith(prefix + "-v")]
    if not ids:
        raise RuntimeError(f"No {prefix} env registered. Is gymnasium-robotics installed?")
    return max(ids, key=lambda k: int(k.rsplit("-v", 1)[1]))


def make_pointmaze(env_name: str):
    import gymnasium as gym
    import gymnasium_robotics

    gym.register_envs(gymnasium_robotics)
    size, dense, random_start = parse_name_full(env_name)
    spec = MAZES[size]
    maze_map = spec["map"]
    if random_start:
        # No 'r' cell -> Gymnasium-Robotics samples the reset position from the free cells each episode.
        maze_map = [[0 if c == 'r' else c for c in row] for row in maze_map]
    env = gym.make(
        _latest_id("PointMaze_UMaze"),     # the class is the same for every map; maze_map overrides it
        maze_map=maze_map,
        reward_type="dense" if dense else "sparse",
        continuing_task=True,
        reset_target=False,
        max_episode_steps=spec["max_episode_steps"],
    )
    return ObservationOnly(env)


def _obs_only_wrapper():
    import gymnasium as gym

    class _ObservationOnly(gym.ObservationWrapper):
        """Dict obs -> obs['observation'] ([x, y, vx, vy]) as float32."""

        def __init__(self, env):
            super().__init__(env)
            box = env.observation_space["observation"]
            self.observation_space = gym.spaces.Box(
                low=box.low.astype(np.float32), high=box.high.astype(np.float32), dtype=np.float32)

        def observation(self, obs):
            return np.asarray(obs["observation"], dtype=np.float32)

    return _ObservationOnly


def ObservationOnly(env):
    return _obs_only_wrapper()(env)