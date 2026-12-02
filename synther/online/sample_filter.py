"""Filters that drop invalid synthetic transitions before they enter replay.

Set `redq_sac.sample_filter` to select one:

    'none'         keep every generated transition (default; PGR and SynthER as published).
    'maze_oracle'  PointMaze only. Use the known maze map and reward function to drop
                   transitions that cannot happen in the real environment. This is an upper
                   bound on what a learned validity filter can achieve, not a deployable method.

A filter returns a boolean keep mask and a dict of per-check reject rates (in %, may overlap).
"""
import numpy as np

from synther.online.maze_env import MAZES, in_wall, is_pointmaze, parse_name, reward_possible

FILTERS = ("none", "maze_oracle")


def maze_oracle_mask(env_name, obs, rew, next_obs, max_step):
    """Keep a transition only if it can happen in the maze.

    Rejects a transition when
      wall      the state or the next state (x, y) lies inside a wall or outside the map,
      reward    no goal position in PointMaze's goal noise square gives this reward at the
                next state (see maze_env.reward_possible),
      teleport  the position moves farther in one step than any real transition (max_step).
    """
    size, dense = parse_name(env_name)
    maze = MAZES[size]["map"]
    wall = in_wall(obs[:, :2], maze) | in_wall(next_obs[:, :2], maze)
    reward = ~reward_possible(rew, next_obs[:, :2], maze, dense=dense)
    teleport = np.linalg.norm(next_obs[:, :2] - obs[:, :2], axis=1) > max_step
    keep = ~(wall | reward | teleport)
    stats = dict(wall=100 * wall.mean(), reward=100 * reward.mean(), teleport=100 * teleport.mean())
    return keep, stats


def make_filter(name, env_name, replay_buffer):
    """Return f(obs, act, rew, next_obs, term) -> (keep mask, stats), or None for 'none'.

    The teleport threshold is read from the real replay buffer when the filter is made, so call
    this at each diffusion retrain.
    """
    if name not in FILTERS:
        raise ValueError(f"Unknown sample_filter {name!r}; choose from {FILTERS}")
    if name == "none":
        return None
    if not is_pointmaze(env_name):
        raise ValueError(f"sample_filter={name!r} needs the maze map; {env_name!r} is not a pointmaze-* env")
    n = replay_buffer.size
    real_step = np.linalg.norm(replay_buffer.obs2_buf[:n, :2] - replay_buffer.obs1_buf[:n, :2], axis=1)
    max_step = float(real_step.max()) if n else np.inf

    def f(obs, act, rew, next_obs, term):
        return maze_oracle_mask(env_name, obs, rew, next_obs, max_step)

    return f
