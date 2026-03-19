import argparse
import numpy as np
import tensorflow as tf
import time
import pickle
import os
import csv

import maddpg.common.tf_util as U
from maddpg.trainer.maddpg import MADDPGAgentTrainer

tf1 = tf.compat.v1
tf1.disable_eager_execution()


def dense(x, units, activation=None, name=None):
    with tf1.variable_scope(name or "dense"):
        in_dim = x.get_shape().as_list()[-1]
        if in_dim is None:
            raise ValueError("Dense layer input dimension must be known")
        w = tf1.get_variable(
            "kernel",
            shape=[in_dim, units],
            initializer=tf1.glorot_uniform_initializer()
        )
        b = tf1.get_variable(
            "bias",
            shape=[units],
            initializer=tf.zeros_initializer()
        )
        y = tf.matmul(x, w) + b
        if activation is not None:
            y = activation(y)
        return y

def parse_args():
    parser = argparse.ArgumentParser("Reinforcement Learning experiments for multiagent environments")
    # Environment
    parser.add_argument("--env", type=str, default="mpe", choices=["mpe", "battlefield"],
                        help="environment backend: mpe (multiagent-particle-envs) or battlefield (PettingZoo)")
    parser.add_argument("--scenario", type=str, default="simple", help="name of the scenario script")
    parser.add_argument("--max-episode-len", type=int, default=25, help="maximum episode length")
    parser.add_argument("--num-episodes", type=int, default=60000, help="number of episodes")
    parser.add_argument("--num-adversaries", type=int, default=0, help="number of adversaries")
    parser.add_argument("--good-policy", type=str, default="maddpg", help="policy for good agents")
    parser.add_argument("--adv-policy", type=str, default="maddpg", help="policy of adversaries")
    # Core training parameters
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate for Adam optimizer")
    parser.add_argument("--gamma", type=float, default=0.95, help="discount factor")
    parser.add_argument("--batch-size", type=int, default=1024, help="number of episodes to optimize at the same time")
    parser.add_argument("--num-units", type=int, default=64, help="number of units in the mlp")
    # Checkpointing
    parser.add_argument("--exp-name", type=str, default=None, help="name of the experiment")
    parser.add_argument("--save-dir", type=str, default="./policy/", help="directory in which training state and model should be saved")
    parser.add_argument("--save-rate", type=int, default=1000, help="save model once every time this many episodes are completed")
    parser.add_argument("--load-dir", type=str, default="", help="directory in which training state and model are loaded")
    # Evaluation
    parser.add_argument("--restore", action="store_true", default=False)
    parser.add_argument("--display", action="store_true", default=False)
    parser.add_argument("--benchmark", action="store_true", default=False)
    parser.add_argument("--benchmark-iters", type=int, default=100000, help="number of iterations run for benchmarking")
    parser.add_argument("--benchmark-dir", type=str, default="./benchmark_files/", help="directory where benchmark data is saved")
    parser.add_argument("--plots-dir", type=str, default="./learning_curves/", help="directory where plot data is saved")
    return parser.parse_args()

def mlp_model(input, num_outputs, scope, reuse=False, num_units=64, rnn_cell=None):
    # This model takes as input an observation and returns values of all actions
    with tf1.variable_scope(scope, reuse=reuse):
        out = tf.clip_by_value(input, -10.0, 10.0)
        out = dense(out, num_units, activation=tf.nn.relu, name="fc1")
        out = dense(out, num_units, activation=tf.nn.relu, name="fc2")
        out = dense(out, num_outputs, activation=None, name="fc3")
        return out


def _sanitize_obs(obs, shape):
    if obs is None:
        return np.zeros(shape, dtype=np.float32)
    arr = np.nan_to_num(np.asarray(obs, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    target = int(shape[0])
    if arr.shape[0] == target:
        return arr
    if arr.shape[0] < target:
        pad = np.zeros(target - arr.shape[0], dtype=np.float32)
        return np.concatenate([arr, pad], axis=0)
    return arr[:target]

def make_env(scenario_name, arglist, benchmark=False):
    if arglist.env == "battlefield":
        # PettingZoo ParallelEnv -> MADDPG adapter
        from battlefield_env import env as bf_env
        from battlefield_env.maddpg_wrapper import PettingZooParallelToMADDPG

        parallel = bf_env(render_mode=None, enable_respawn=False)
        return PettingZooParallelToMADDPG(parallel)

    # Default: MPE
    from multiagent.environment import MultiAgentEnv
    import multiagent.scenarios as scenarios

    # load scenario from script
    scenario = scenarios.load(scenario_name + ".py").Scenario()
    # create world
    world = scenario.make_world()
    # create multiagent environment
    removal_cb = getattr(scenario, "process_removals", None)
    # Always include info_callback so env.step returns per-agent info dicts.
    # This is useful for logging diagnostics (e.g., obstacle collisions) during training.
    env = MultiAgentEnv(world, scenario.reset_world, scenario.reward, scenario.observation,
                        scenario.benchmark_data, scenario.done, removal_callback=removal_cb)
    return env

def get_trainers(env, num_adversaries, obs_shape_n, arglist):
    trainers = []
    model = mlp_model
    trainer = MADDPGAgentTrainer
    for i in range(num_adversaries):
        trainers.append(trainer(
            "agent_%d" % i, model, obs_shape_n, env.action_space, i, arglist,
            local_q_func=(arglist.adv_policy=='ddpg')))
    for i in range(num_adversaries, env.n):
        trainers.append(trainer(
            "agent_%d" % i, model, obs_shape_n, env.action_space, i, arglist,
            local_q_func=(arglist.good_policy=='ddpg')))
    return trainers


def train(arglist):
    with U.single_threaded_session():
        # Create environment
        env = make_env(arglist.scenario, arglist, arglist.benchmark)
        # Create agent trainers
        obs_n = env.reset()
        obs_shape_n = [obs.shape for obs in obs_n]
        obs_n = [
            _sanitize_obs(obs_n[i] if i < len(obs_n) else None, obs_shape_n[i])
            for i in range(len(obs_shape_n))
        ]
        # Determine number of adversaries (blue agents).
        # For MPE scenarios we can infer from world agent flags if user didn't pass --num-adversaries.
        inferred_num_adversaries = 0
        if getattr(arglist, 'env', None) == 'mpe' and hasattr(env, 'world') and hasattr(env.world, 'agents'):
            try:
                inferred_num_adversaries = sum(1 for a in env.world.agents if getattr(a, 'adversary', False))
            except Exception:
                inferred_num_adversaries = 0
        requested_num_adversaries = int(getattr(arglist, 'num_adversaries', 0) or 0)
        if requested_num_adversaries <= 0 and inferred_num_adversaries > 0:
            num_adversaries = min(env.n, inferred_num_adversaries)
        else:
            num_adversaries = min(env.n, requested_num_adversaries)
        trainers = get_trainers(env, num_adversaries, obs_shape_n, arglist)
        print('Using good policy {} and adv policy {}'.format(arglist.good_policy, arglist.adv_policy))

        # Initialize
        U.initialize()

        # Load previous results, if necessary
        if arglist.load_dir == "":
            arglist.load_dir = arglist.save_dir
        if arglist.display or arglist.restore or arglist.benchmark:
            print('Loading previous state...')
            U.load_state(arglist.load_dir)

        # Reward logging
        # We log ONLY adversary (blue) rewards.
        # Assumption consistent with MPE simple_tag: adversaries are indices [0, num_adversaries).
        adv_indices = list(range(num_adversaries))
        episode_count = 0  # number of completed episodes (done OR terminal)
        adv_episode_rewards = [0.0]  # sum of rewards for adversary agents (current episode)
        adv_agent_rewards = [[0.0] for _ in adv_indices]  # per-adversary agent reward (current episode)
        adv_index_to_slot = {idx: slot for slot, idx in enumerate(adv_indices)}
        final_ep_rewards = []  # adversary-only episode rewards for training curve
        final_ep_ag_rewards = []  # adversary-only per-agent rewards for training curve
        final_ep_adv_obs_collisions = []  # avg adversary obstacle collisions per episode (windowed)
        agent_info = [[[]]]  # placeholder for benchmarking info
        saver = tf1.train.Saver()
        obs_n = obs_n
        episode_step = 0
        train_step = 0
        t_start = time.time()

        os.makedirs(arglist.plots_dir, exist_ok=True)
        # 【修改1】替换f-string为format
        log_csv_path = os.path.join(arglist.plots_dir, "{}_train_log.csv".format(arglist.exp_name))
        with open(log_csv_path, "w", newline="", encoding="utf-8") as fp:
            writer = csv.writer(fp)
            writer.writerow([
                "train_step",
                "episode",
                "mean_adv_episode_reward",
                "adv_agent_reward_means",
                "mean_adv_obstacle_collisions_per_episode",
                "elapsed_sec",
            ])

        adv_obs_collisions_ep = 0  # total adversary-obstacle collisions in current episode
        adv_obs_collisions_hist = []  # per-episode totals

        print('Starting iterations...')
        while True:
            obs_n = [
                _sanitize_obs(obs_n[i] if i < len(obs_n) else None, obs_shape_n[i])
                for i in range(len(obs_shape_n))
            ]
            # get action
            action_n = [agent.action(obs) for agent, obs in zip(trainers,obs_n)]
            # environment step
            new_obs_n, rew_n, done_n, info_n = env.step(action_n)
            # sanitize NaN/Inf from env
            new_obs_n = [
                _sanitize_obs(new_obs_n[i] if i < len(new_obs_n) else None, obs_shape_n[i])
                for i in range(len(obs_shape_n))
            ]
            rew_n = [float(np.nan_to_num(rew, nan=0.0, posinf=0.0, neginf=0.0)) for rew in rew_n]
            episode_step += 1
            done = all(done_n)
            terminal = (episode_step >= arglist.max_episode_len)
            # collect experience
            for i, agent in enumerate(trainers):
                agent.experience(obs_n[i], action_n[i], rew_n[i], new_obs_n[i], done_n[i], terminal)
            obs_n = new_obs_n

            for i, rew in enumerate(rew_n):
                slot = adv_index_to_slot.get(i, None)
                if slot is not None:
                    adv_episode_rewards[-1] += rew
                    adv_agent_rewards[slot][-1] += rew

            # accumulate adversary obstacle collisions for this step from info_n
            if info_n is not None:
                # Common MultiAgentEnv format: info_n = {'n': [info_agent0, info_agent1, ...]}
                info_list = None
                if isinstance(info_n, dict) and isinstance(info_n.get('n', None), (list, tuple)):
                    info_list = info_n.get('n')

                for i in adv_indices:
                    info = None
                    if info_list is not None:
                        if 0 <= i < len(info_list):
                            info = info_list[i]
                    elif isinstance(info_n, (list, tuple)):
                        if 0 <= i < len(info_n):
                            info = info_n[i]
                    elif isinstance(info_n, dict):
                        if i in info_n:
                            info = info_n.get(i)
                        else:
                            # 【修改2】替换f-string为format
                            info = info_n.get("agent_{}".format(i))

                    if isinstance(info, dict):
                        val = info.get("obstacle_collisions", 0)
                        try:
                            adv_obs_collisions_ep += int(val)
                        except Exception:
                            pass

            if done or terminal:
                obs_n = env.reset()
                obs_n = [
                    _sanitize_obs(obs_n[i] if i < len(obs_n) else None, obs_shape_n[i])
                    for i in range(len(obs_shape_n))
                ]
                episode_step = 0
                episode_count += 1
                adv_obs_collisions_hist.append(adv_obs_collisions_ep)
                adv_obs_collisions_ep = 0
                adv_episode_rewards.append(0)
                for a in adv_agent_rewards:
                    a.append(0)
                agent_info.append([[]])

            # increment global step counter
            train_step += 1

            # for benchmarking learned policies
            if arglist.benchmark:
                for i, info in enumerate(info_n):
                    # keep raw per-agent info dict
                    agent_info[-1][i].append(info)
                if train_step > arglist.benchmark_iters and (done or terminal):
                    file_name = arglist.benchmark_dir + arglist.exp_name + '.pkl'
                    print('Finished benchmarking, now saving...')
                    with open(file_name, 'wb') as fp:
                        pickle.dump(agent_info[:-1], fp)
                    break
                continue

            # for displaying learned policies
            if arglist.display:
                time.sleep(0.1)
                env.render()
                continue

            # update all trainers, if not in display or benchmark mode
            loss = None
            for agent in trainers:
                agent.preupdate()
            for agent in trainers:
                loss = agent.update(trainers, train_step)

            # save model, display training output
            # Trigger on completed episodes (done OR terminal), not only max_episode_len.
            if (done or terminal) and (episode_count % arglist.save_rate == 0):
                U.save_state(arglist.save_dir, saver=saver)
                elapsed = round(time.time() - t_start, 3)
                mean_adv_obs_col = float(np.mean(adv_obs_collisions_hist[-arglist.save_rate:])) if adv_obs_collisions_hist else 0.0
                if num_adversaries == 0:
                    mean_adv_ep_rew = 0.0
                    print("steps: {}, episodes: {}, mean adversary episode reward: {}, time: {}".format(
                        train_step, episode_count, mean_adv_ep_rew, elapsed))
                    adv_agent_means = []
                else:
                    mean_adv_ep_rew = float(np.mean(adv_episode_rewards[-arglist.save_rate:]))
                    adv_agent_means = [float(np.mean(rew[-arglist.save_rate:])) for rew in adv_agent_rewards]
                    print("steps: {}, episodes: {}, mean adversary episode reward: {}, adversary agent reward: {}, time: {}".format(
                        train_step,
                        episode_count,
                        mean_adv_ep_rew,
                        adv_agent_means,
                        elapsed))

                print("mean adversary obstacle collisions per episode (window={}): {}".format(
                    arglist.save_rate, mean_adv_obs_col))

                with open(log_csv_path, "a", newline="", encoding="utf-8") as fp:
                    writer = csv.writer(fp)
                    writer.writerow([train_step, episode_count, mean_adv_ep_rew, repr(adv_agent_means), mean_adv_obs_col, elapsed])

                t_start = time.time()
                # Keep track of final episode reward
                if num_adversaries == 0:
                    final_ep_rewards.append(0.0)
                else:
                    final_ep_rewards.append(np.mean(adv_episode_rewards[-arglist.save_rate:]))
                    for rew in adv_agent_rewards:
                        final_ep_ag_rewards.append(np.mean(rew[-arglist.save_rate:]))
                final_ep_adv_obs_collisions.append(mean_adv_obs_col)

            # saves final episode reward for plotting training curve later
            if episode_count >= arglist.num_episodes:
                os.makedirs(arglist.plots_dir, exist_ok=True)
                rew_file_name = arglist.plots_dir + arglist.exp_name + '_rewards.pkl'
                with open(rew_file_name, 'wb') as fp:
                    pickle.dump(final_ep_rewards, fp)
                agrew_file_name = arglist.plots_dir + arglist.exp_name + '_agrewards.pkl'
                with open(agrew_file_name, 'wb') as fp:
                    pickle.dump(final_ep_ag_rewards, fp)

                # Generate a simple learning curve plot from the CSV log.
                try:
                    import matplotlib
                    matplotlib.use("Agg")
                    import matplotlib.pyplot as plt

                    episodes = []
                    mean_rewards = []
                    mean_obs_cols = []
                    with open(log_csv_path, "r", newline="", encoding="utf-8") as fp:
                        reader = csv.DictReader(fp)
                        for row in reader:
                            try:
                                episodes.append(int(row["episode"]))
                                mean_rewards.append(float(row["mean_adv_episode_reward"]))
                                mean_obs_cols.append(float(row["mean_adv_obstacle_collisions_per_episode"]))
                            except Exception:
                                continue

                    if episodes:
                        fig, ax1 = plt.subplots(figsize=(8, 4))
                        ax1.plot(episodes, mean_rewards, label="mean_adv_ep_reward")
                        ax1.set_xlabel("Episodes")
                        # 【修改3】替换f-string为format
                        ax1.set_ylabel("Mean adversary episode reward (window={})".format(arglist.save_rate))
                        ax1.grid(True, alpha=0.3)

                        if mean_obs_cols:
                            ax2 = ax1.twinx()
                            ax2.plot(episodes, mean_obs_cols, color="tab:orange", label="mean_adv_obstacle_collisions")
                            # 【修改4】替换f-string为format
                            ax2.set_ylabel("Mean adversary obstacle collisions per episode (window={})".format(arglist.save_rate))

                        # 【修改5】替换f-string为format
                        plt.title("Training curve: {}".format(arglist.exp_name))
                        # 【修改6】替换f-string为format
                        fig_path = os.path.join(arglist.plots_dir, "{}_learning_curve.png".format(arglist.exp_name))
                        fig.tight_layout()
                        plt.savefig(fig_path, dpi=150)
                        plt.close(fig)
                except ImportError:
                    pass

                print('...Finished total of {} episodes.'.format(episode_count))
                break

if __name__ == '__main__':
    arglist = parse_args()
    train(arglist)