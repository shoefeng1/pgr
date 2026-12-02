import warnings

warnings.filterwarnings("ignore")

import os
import sys
import time

import gin
import gymnasium as gym
import numpy as np
import torch
from gymnasium.wrappers import FlattenObservation
from redq.algos.core import mbpo_epoches
from redq.utils.bias_utils import log_bias_evaluation
from redq.utils.logx import EpochLogger
from redq.utils.run_utils import setup_logger_kwargs
from synther.diffusion.elucidated_diffusion import REDQCondTrainer
from synther.diffusion.diffusion_generator import CondDiffusionGenerator
from synther.diffusion.utils import construct_diffusion_model
from synther.device import get_device, set_device
from synther.online.dmc_env import ClipToActionSpace, LegacyStepAPI, make_env
from synther.online.redq_rlpd_agent import REDQRLPDCondAgent
from synther.online.relevance import ForwardEnsemble, Relevance, ValidityFilter, episode_return_to_go


@gin.configurable
def redq_sac(
        env_name,
        seed=3,
        epochs=-1,
        steps_per_epoch=1000,
        max_ep_len=1000,
        n_evals_per_epoch=1,
        logger_kwargs=dict(),
        # following are agent related hyperparameters
        hidden_sizes=(256, 256),
        replay_size=int(1e6),
        batch_size=256,
        lr=3e-4,
        gamma=0.99,
        polyak=0.995,
        alpha=0.2,
        auto_alpha=True,
        target_entropy='mbpo',
        start_steps=5000,
        delay_update_steps='auto',
        utd_ratio=20,
        num_Q=10,
        num_min=2,
        q_target_mode='min',
        policy_update_delay=20,
        diffusion_buffer_size=int(1e6),
        diffusion_sample_ratio=0.5,
        # diffusion hyperparameters
        retrain_diffusion_every=10_000,
        num_samples=100_000,
        diffusion_start=0,
        disable_diffusion=True,
        print_buffer_stats=True,
        dump_samples=False,
        skip_reward_norm=True,
        model_terminals=False,
        # conditional generation hyperparameters
        cfg_dropout=0.25,
        cond_top_frac=0.05,
        cfg_scale=1.0,
        cond_hidden_size=128,
        # following are bias evaluation related
        evaluate_bias=True,
        n_mc_eval=1000,
        n_mc_cutoff=350,
        reseed_each_epoch=True,
        # evaluation: for random-start ('-rs') mazes, test from the fixed start cell instead
        eval_fixed_start=True,
        # relevance signal for conditioning (synther/online/relevance.py)
        relevance='curiosity',
        relevance_penalty=1.0,      # lambda for 'curiosity_penalized'
        # post-hoc filter: drop this fraction of synthetic transitions, ranked by
        #   filter_mode='disagreement': forward-ensemble disagreement (Step 4)
        #   filter_mode='validity':     max(rank(distance of s' to nearest real s' over validity_dims),
        #                                   rank(|s' - forward-model prediction|))   (ValidityFilter)
        filter_frac=0.0,
        filter_mode='disagreement',
        validity_dims=None,         # state dims for the nearest-real-state test (None = all)
        ensemble_size=5,
        ensemble_steps=2000,
        # prioritized replay on real data (real-data-only baseline)
        per=False,
):
    # cuda if available, else cpu (override with --device / SYNTHER_DEVICE, see synther/device.py)
    device = get_device()
    print(f"Training using device: {device}")
    # set number of epoch
    if epochs == 'mbpo' or epochs < 0:
        epochs = mbpo_epoches.get(env_name, 300)
    total_steps = steps_per_epoch * epochs + 1

    """set up logger"""
    logger = EpochLogger(**logger_kwargs)
    logger.save_config(locals())

    """set up environment and seeding"""
    env_fn = lambda name=env_name: LegacyStepAPI(wrap_gym(make_env(name)))
    # Random starts help exploration during training, but a test episode that starts next to the goal
    # scores for free. So '-rs' mazes are evaluated from the maze's fixed start cell.
    test_env_name = env_name[:-len('-rs')] if (eval_fixed_start and env_name.endswith('-rs')) else env_name
    print(f"Training env: {env_name}   test env: {test_env_name}")
    env, test_env, bias_eval_env = env_fn(), env_fn(test_env_name), env_fn()
    # seed torch and numpy
    torch.manual_seed(seed)
    np.random.seed(seed)

    # seed environment along with env action space so that everything is properly seeded for reproducibility
    def seed_all(epoch):
        seed_shift = epoch * 9999
        mod_value = 999999
        env_seed = (seed + seed_shift) % mod_value
        test_env_seed = (seed + 10000 + seed_shift) % mod_value
        bias_eval_env_seed = (seed + 20000 + seed_shift) % mod_value
        torch.manual_seed(env_seed)
        np.random.seed(env_seed)
        env.seed(env_seed)
        env.action_space.seed(env_seed)
        test_env.seed(test_env_seed)
        test_env.action_space.seed(test_env_seed)
        bias_eval_env.seed(bias_eval_env_seed)
        bias_eval_env.action_space.seed(bias_eval_env_seed)

    seed_all(epoch=0)

    """prepare to init agent"""
    # get obs and action dimensions
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    # if environment has a smaller max episode length, then use the environment's max episode length
    env_time_limit = get_time_limit(env)
    max_ep_len = env_time_limit if max_ep_len > env_time_limit else max_ep_len
    # Action limit for clamping: critically, assumes all dimensions share the same bound!
    # we need .item() to convert it from numpy float to python float
    act_limit = env.action_space.high[0].item()
    # keep track of run time
    start_time = time.time()
    # flush logger (optional)
    sys.stdout.flush()
    #################################################################################################

    """init agent + buffer and start training"""
    agent_config = {
        'env_name': env_name,
        'cond_hidden_size': cond_hidden_size,
        'hidden_sizes': hidden_sizes,
        'replay_size': replay_size,
        'batch_size': batch_size,
        'lr': lr,
        'gamma': gamma,
        'polyak': polyak,
        'alpha': alpha,
        'auto_alpha': auto_alpha,
        'target_entropy': target_entropy,
        'start_steps': start_steps,
        'delay_update_steps': delay_update_steps,
        'utd_ratio': utd_ratio,
        'num_Q': num_Q,
        'num_min': num_min,
        'q_target_mode': q_target_mode,
        'policy_update_delay': policy_update_delay,
    }
    agent = REDQRLPDCondAgent(cond_hidden_size, diffusion_buffer_size, diffusion_sample_ratio, env_name, obs_dim, act_dim, act_limit, device,
                              hidden_sizes, replay_size, batch_size,lr, gamma, polyak,
                              alpha, auto_alpha, target_entropy,
                              start_steps, delay_update_steps,
                              utd_ratio, num_Q, num_min, q_target_mode,
                              policy_update_delay, per=per)
    assert not (per and not disable_diffusion), "PER is implemented for the real-data-only baseline"
    assert filter_mode in ('disagreement', 'validity'), filter_mode
    need_ensemble = relevance == 'curiosity_penalized' or (filter_frac > 0 and filter_mode == 'disagreement')
    # discounted return-to-go of each real transition within its episode (for 'path_frontier' / 'return_to_go');
    # filled when an episode ends, so the episode in progress at a retrain still has 0 here
    agent.rtg_buf = np.zeros(agent.replay_buffer.max_size, dtype=np.float32)
    ep_start = agent.replay_buffer.ptr

    # set up diffusion model
    diff_dims = obs_dim + act_dim + 1 + obs_dim
    if model_terminals:
        diff_dims += 1
    inputs = torch.zeros((128, diff_dims)).float()
    if skip_reward_norm:
        skip_dims = [obs_dim + act_dim]
    else:
        skip_dims = []

    o, r, d, ep_ret, ep_len = env.reset(), 0, False, 0, 0

    for t in range(total_steps):
        # get action from agent
        a = agent.get_exploration_action(o, env)
        # Step the env, get next observation, reward and done signal
        o2, r, d, _ = env.step(a)

        # Very important: before we let agent store this transition,
        # Ignore the "done" signal if it comes from hitting the time
        # horizon (that is, when it's an artificial terminal signal
        # that isn't based on the agent's state)
        ep_len += 1
        d = False if ep_len == max_ep_len else d
        

        # give new data to replay buffer
        agent.store_data(o, a, r, o2, d)
        # let agent update
        agent.train(logger)
        # set obs to next obs
        o = o2
        ep_ret += r

        if d or (ep_len == max_ep_len):
            # store episode return and length to logger
            logger.store(EpRet=ep_ret, EpLen=ep_len)
            ep_end = agent.replay_buffer.ptr
            if ep_end > ep_start:   # (the replay buffer is far larger than any run, so it never wraps here)
                agent.rtg_buf[ep_start:ep_end] = episode_return_to_go(agent.replay_buffer.rews_buf[ep_start:ep_end],
                                                                      gamma)
            ep_start = ep_end
            # reset environment
            o, r, d, ep_ret, ep_len = env.reset(), 0, False, 0, 0

        if not disable_diffusion and (t + 1) % retrain_diffusion_every == 0 and (t + 1) >= diffusion_start:
            print(f'Retraining diffusion model at step {t + 1}')

            # import ipdb; ipdb.set_trace()

            # Train new diffusion model
            diffusion_trainer = REDQCondTrainer(
                construct_diffusion_model(
                    inputs=inputs,
                    skip_dims=skip_dims,
                    disable_terminal_norm=model_terminals,
                    cond_dim=1,
                    cfg_dropout=cfg_dropout,
                ),
                results_folder=args.results_folder,
                model_terminals=model_terminals,
            )
            diffusion_trainer.update_normalizer(agent.replay_buffer, device=device)
            ensemble = None
            if need_ensemble:
                ensemble = ForwardEnsemble(obs_dim, act_dim, k=ensemble_size, device=device)
                ens_loss = ensemble.fit(agent.replay_buffer, steps=ensemble_steps)
                print(f'Forward ensemble trained ({ensemble_steps} steps), loss {ens_loss:.4f}')
            relevance_fn = Relevance(relevance, agent, ensemble=ensemble, penalty=relevance_penalty)
            cond_distri = diffusion_trainer.train_from_redq_buffer(agent.replay_buffer, relevance_fn, top_frac=cond_top_frac,
                                                                   curr_epoch=(t // steps_per_epoch) + 1)
            agent.reset_diffusion_buffer()

            # Add samples to agent replay buffer
            generator = CondDiffusionGenerator(env=env, ema_model=diffusion_trainer.ema.ema_model, cond_distri=cond_distri)
            observations, actions, rewards, next_observations, terminals = generator.sample(num_samples=num_samples,
                                                                                            cfg_scale=cfg_scale)
            syn_disagreement = ensemble.disagreement(observations, actions) if ensemble is not None else None
            kept = np.ones(len(observations), dtype=bool)
            validity = {}
            if filter_frac > 0 and filter_mode == 'disagreement':
                # Post-hoc filter: drop the synthetic transitions the dynamics ensemble is least sure about.
                kept = syn_disagreement <= np.quantile(syn_disagreement, 1 - filter_frac)
                print(f'Filter: keeping {kept.sum()} / {len(kept)} synthetic transitions')
            elif filter_frac > 0 and filter_mode == 'validity':
                # Post-hoc filter: drop the synthetic transitions least like real ones (off the real state
                # manifold, or inconsistent with a forward model fit on real data).
                vf = ValidityFilter(agent.replay_buffer, obs_dim, act_dim, device=device, k=ensemble_size,
                                    steps=ensemble_steps, nn_dims=validity_dims)
                kept, nn_d, res = vf(observations, actions, next_observations, budget=filter_frac)
                validity = dict(syn_nn_dist=nn_d, syn_fwd_residual=res)
                print(f'Validity filter: keeping {kept.sum()} / {len(kept)} synthetic transitions '
                      f'(forward-model loss {vf.loss:.4f})')

            if dump_samples:
                # Snapshot of synthetic vs. real data for offline diagnostics (scripts/diagnose_samples.py).
                n_real = agent.replay_buffer.size
                os.makedirs(args.results_folder, exist_ok=True)
                dump_path = os.path.join(args.results_folder, f'samples_t{t + 1}.npz')
                np.savez_compressed(
                    dump_path,
                    env_name=env_name, t=t + 1, cfg_scale=cfg_scale, cond_top_frac=cond_top_frac,
                    syn_obs=observations, syn_act=actions, syn_rew=rewards, syn_next_obs=next_observations,
                    real_obs=agent.replay_buffer.obs1_buf[:n_real], real_act=agent.replay_buffer.acts_buf[:n_real],
                    real_rew=agent.replay_buffer.rews_buf[:n_real],
                    real_next_obs=agent.replay_buffer.obs2_buf[:n_real],
                    real_relevance=cond_distri.irews_buf[:n_real],
                    top_frac_idx=cond_distri.top_frac_indices,
                    relevance=relevance, filter_frac=filter_frac, filter_mode=filter_mode, kept=kept,
                    real_rtg=agent.rtg_buf[:n_real],
                    **({} if syn_disagreement is None else dict(syn_disagreement=syn_disagreement)),
                    **validity,
                )
                print(f'Saved diagnostic samples to {dump_path}')

            observations, actions, rewards = observations[kept], actions[kept], rewards[kept]
            next_observations, terminals = next_observations[kept], terminals[kept]
            print(f'Adding {len(observations)} samples to replay buffer.')
            for o_, a_, r_, o2_, term in zip(observations, actions, rewards, next_observations, terminals):
                agent.diffusion_buffer.store(o_, a_, r_, o2_, term)

            if print_buffer_stats:
                ptr_location = agent.replay_buffer.ptr
                real_observations = agent.replay_buffer.obs1_buf[:ptr_location]
                real_actions = agent.replay_buffer.acts_buf[:ptr_location]
                real_next_observations = agent.replay_buffer.obs2_buf[:ptr_location]
                real_rewards = agent.replay_buffer.rews_buf[:ptr_location]
                # Print min, max, mean, std of each dimension in the obs, rew and action
                print('Buffer stats:')
                for i in range(observations.shape[1]):
                    print(f'Diffusion Obs {i}: {np.mean(observations[:, i]):.2f} {np.std(observations[:, i]):.2f}')
                    print(
                        f'     Real Obs {i}: {np.mean(real_observations[:, i]):.2f} {np.std(real_observations[:, i]):.2f}')
                for i in range(actions.shape[1]):
                    print(f'Diffusion Action {i}: {np.mean(actions[:, i]):.2f} {np.std(actions[:, i]):.2f}')
                    print(f'     Real Action {i}: {np.mean(real_actions[:, i]):.2f} {np.std(real_actions[:, i]):.2f}')
                print(f'Diffusion Reward: {np.mean(rewards):.2f} {np.std(rewards):.2f}')
                print(f'     Real Reward: {np.mean(real_rewards):.2f} {np.std(real_rewards):.2f}')
                print(f'Replay buffer size: {ptr_location}')
                print(f'Diffusion buffer size: {agent.diffusion_buffer.ptr}')

        # End of epoch wrap-up
        if (t + 1) % steps_per_epoch == 0:
            epoch = t // steps_per_epoch

            # Test the performance of the deterministic version of the agent.
            evaluate(agent, test_env, max_ep_len, logger, n_evals_per_epoch)
            if evaluate_bias:
                log_bias_evaluation(bias_eval_env, agent, logger, max_ep_len, alpha, gamma, n_mc_eval, n_mc_cutoff)

            # reseed should improve reproducibility (should make results the same whether bias evaluation is on or not)
            if reseed_each_epoch:
                seed_all(epoch)

            """logging"""
            # Log info about epoch
            logger.log_tabular('Epoch', epoch)
            logger.log_tabular('TotalEnvInteracts', t)
            logger.log_tabular('Time', time.time() - start_time)
            logger.log_tabular('EpRet', with_min_and_max=True)
            logger.log_tabular('EpLen', average_only=True)
            logger.log_tabular('TestEpRet', with_min_and_max=True)
            logger.log_tabular('TestEpLen', average_only=True)
            logger.log_tabular('TestSuccess', average_only=True)
            logger.log_tabular('LossCond', with_min_and_max=True)
            logger.log_tabular('Q1Vals', with_min_and_max=True)
            logger.log_tabular('LossQ1', average_only=True)
            logger.log_tabular('LogPi', with_min_and_max=True)
            logger.log_tabular('LossPi', average_only=True)
            logger.log_tabular('Alpha', with_min_and_max=True)
            logger.log_tabular('LossAlpha', average_only=True)
            logger.log_tabular('PreTanh', with_min_and_max=True)

            if evaluate_bias:
                logger.log_tabular("MCDisRet", with_min_and_max=True)
                logger.log_tabular("MCDisRetEnt", with_min_and_max=True)
                logger.log_tabular("QPred", with_min_and_max=True)
                logger.log_tabular("QBias", with_min_and_max=True)
                logger.log_tabular("QBiasAbs", with_min_and_max=True)
                logger.log_tabular("NormQBias", with_min_and_max=True)
                logger.log_tabular("QBiasSqr", with_min_and_max=True)
                logger.log_tabular("NormQBiasSqr", with_min_and_max=True)
            logger.dump_tabular()

            # flush logged information to disk
            sys.stdout.flush()

def evaluate(agent, test_env, max_ep_len, logger, n_eval):
    """REDQ's test_agent plus a success flag per episode: 1 if any step reports info['success']
    (PointMaze: within 0.45 of the goal), else 0. Envs without that key log 0."""
    for _ in range(n_eval):
        o, d, ep_ret, ep_len, success = test_env.reset(), False, 0.0, 0, False
        while not (d or ep_len == max_ep_len):
            o, r, d, info = test_env.step(agent.get_test_action(o))
            ep_ret += r
            ep_len += 1
            success = success or bool(info.get('success', False))
        logger.store(TestEpRet=ep_ret, TestEpLen=ep_len, TestSuccess=float(success))


def wrap_gym(env: gym.Env, rescale_actions: bool = True) -> gym.Env:
    if rescale_actions:
        env = gym.wrappers.RescaleAction(env, min_action=-1, max_action=1)

    if isinstance(env.observation_space, gym.spaces.Dict):
        env = FlattenObservation(env)

    env = ClipToActionSpace(env)

    return env


def get_time_limit(env):
    # gymnasium.make() envs carry it in `spec`; DMCEnv exposes `max_episode_steps` directly.
    spec = getattr(env, 'spec', None)
    if spec is not None and getattr(spec, 'max_episode_steps', None) is not None:
        return spec.max_episode_steps
    limit = getattr(env.unwrapped, 'max_episode_steps', None)
    if limit is not None:
        return limit
    raise ValueError("Cannot find time limit for env")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--env', type=str, default='cheetah-run-v0')
    parser.add_argument('--log_dir', type=str, default='online_logs')
    parser.add_argument('--results_folder', type=str, default='./results')
    parser.add_argument('--gin_config_files', nargs='*', type=str,
                        default=['config/online/sac_cond_synther_dmc.gin'])
    parser.add_argument('--gin_params', nargs='*', type=str, default=[])
    parser.add_argument('--device', type=str, default=None,
                        help="auto (default: cuda if available, else cpu), cpu, cuda, or mps. "
                             "Can also be set with the SYNTHER_DEVICE environment variable.")
    args = parser.parse_args()
    set_device(args.device)

    logger_kwargs = setup_logger_kwargs(args.env, args.log_dir)

    gin.parse_config_files_and_bindings(args.gin_config_files, args.gin_params)

    redq_sac(args.env, target_entropy='auto', logger_kwargs=logger_kwargs)
