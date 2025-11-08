"""
# @Time    : 2021/7/1 7:15 下午
# @Author  : hezhiqiang01
# @Email   : hezhiqiang01@baidu.com
# @File    : env_runner.py
"""

import time
import os
import numpy as np
from itertools import chain
import torch

# Optional dependency used only when saving GIFs
try:
    import imageio  # type: ignore
except Exception:
    imageio = None

from utils.util import update_linear_schedule
from runner.shared.base_runner import Runner


def _t2n(x):
    return x.detach().cpu().numpy()


class EnvRunner(Runner):
    """Runner class to perform training, evaluation. and data collection for the MPEs. See parent class for details."""

    def __init__(self, config):
        super(EnvRunner, self).__init__(config)
        # Track blue team episode reward sums for plotting
        self._blue_avg_history = []  # store episode reward sums per log step
        self._blue_ep_index = []     # corresponding episode indices
        # --- Real-episode stats & window diagnostics ---
        from typing import List
        import numpy as _np
        self._ep_blue_return_acc = _np.zeros((self.n_rollout_threads,), dtype=_np.float64)
        self._ep_blue_returns_since_log: List[float] = []
        self._win_blue_nz = 0
        self._win_blue_total = 0
        self._win_capture_steps = 0
        self._win_breach_events = 0
        # blue collision / improver counters (window)
        self._win_blue_collisions = 0
        self._win_improver_interventions = 0
        # red success per-episode tracking (per env thread) and last-5 window
        from collections import deque
        self._ep_red_success = _np.zeros((self.n_rollout_threads,), dtype=_np.int32)
        self._last5_red_success = deque(maxlen=5)
        # Capture statistics: per-env episode accumulator and windowed totals
        self._ep_captures = _np.zeros((self.n_rollout_threads,), dtype=_np.int32)
        # Finished-episode aggregates collected since last log
        self._ep_captures_since_log: List[int] = []
        self._ep_red_success_since_log: List[int] = []
        self._win_total_captures = 0
        # Cache blue agent indices if available
        try:
            agent_names = getattr(self.envs.envs[0], "agent_names", None)
            if agent_names:
                self._blue_idx = [i for i, n in enumerate(agent_names) if str(n).startswith("blue")]
            else:
                self._blue_idx = []
        except Exception:
            self._blue_idx = []

        # --- Lagrangian Safe RL settings ---
        args = getattr(self, 'all_args', None)
        self.use_lagrangian_cost = bool(getattr(args, 'use_lagrangian_cost', False))
        self.cost_budget = float(getattr(args, 'cost_budget', 0.05))
        self.lambda_lr = float(getattr(args, 'lambda_lr', 0.01))
        self.lagrange_lambda = 0.0  # non-negative dual variable
        self._roll_cost_sum = 0.0
        self._roll_cost_count = 0
        self._last_avg_cost = 0.0
        # Optional: count protection (green ring) breach events
        self._win_protection_breach_events = 0

    def run(self):
        self.warmup()

        start = time.time()
        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads

        for episode in range(episodes):
            if self.use_linear_lr_decay:
                # Shared runner uses a single trainer/policy
                try:
                    self.trainer.policy.lr_decay(episode, episodes)
                except Exception:
                    pass

            for step in range(self.episode_length):
                # Sample actions
                (
                    values,
                    actions,
                    action_log_probs,
                    rnn_states,
                    rnn_states_critic,
                    actions_env,
                ) = self.collect(step)

                # Obser reward and next obs
                obs, rewards, dones, infos = self.envs.step(actions_env)

                # Apply Lagrangian penalty to rewards using per-agent safety_cost from infos
                if self.use_lagrangian_cost and hasattr(self, "_blue_idx"):
                    try:
                        # rewards shape: [E, A, 1]; infos: list length E, each is list of len A
                        E = rewards.shape[0]
                        A = rewards.shape[1]
                        for ei in range(E):
                            info_list = infos[ei] if isinstance(infos, (list, tuple)) else []
                            for aj in (self._blue_idx if len(self._blue_idx) > 0 else range(A)):
                                # guard index
                                cost = 0.0
                                if isinstance(info_list, (list, tuple)) and aj < len(info_list):
                                    info = info_list[aj] or {}
                                    if isinstance(info, dict):
                                        cost = float(info.get("safety_cost", 0.0))
                                # subtract lambda * cost
                                rewards[ei, aj, 0] = rewards[ei, aj, 0] - (self.lagrange_lambda * cost)
                                # accumulate cost stats per blue agent-step
                                self._roll_cost_sum += float(cost)
                                self._roll_cost_count += 1
                    except Exception:
                        pass

                # --- accumulate real-episode metrics & window diagnostics ---
                try:
                    import numpy as _np
                    if hasattr(self, "_blue_idx") and len(self._blue_idx) > 0:
                        step_blue_sum_per_env = _np.sum(rewards[:, self._blue_idx, 0], axis=1)
                        self._ep_blue_return_acc += step_blue_sum_per_env.astype(_np.float64)

                        blue_step_entries = rewards[:, self._blue_idx, 0]
                        self._win_blue_nz += int(_np.count_nonzero(blue_step_entries))
                        self._win_blue_total += int(blue_step_entries.size)
                        self._win_capture_steps += int(_np.sum(blue_step_entries >= 9.0))

                    try:
                        # infos can be either a Python list of length E (each is list[dict] per agent)
                        # or a numpy object-array with shape (E, A). Normalize to a Python list for processing.
                        for i in range(len(infos)):
                            info_list = infos[i]
                            # Accept numpy arrays as sequences too
                            if isinstance(info_list, np.ndarray):
                                info_list = info_list.tolist()
                            if not isinstance(info_list, (list, tuple)) or len(info_list) == 0:
                                continue
                            # Aggregate across all agent infos for step-level events
                            # Global step-events are duplicated per agent in infos; use max across agents to avoid overcounting
                            try:
                                red_succ = int(max(int(d.get("red_attack_success", 0)) for d in info_list if isinstance(d, dict)))
                            except Exception:
                                red_succ = 0
                            try:
                                ev = int(max(int(d.get("red_breach_events", 0)) for d in info_list if isinstance(d, dict)))
                            except Exception:
                                ev = 0
                            try:
                                gev = int(max(int(d.get("protection_breach_events", 0)) for d in info_list if isinstance(d, dict)))
                            except Exception:
                                gev = 0
                            # captures_total duplicated: take max
                            try:
                                cap_total = int(max(int(d.get("captures_total", 0)) for d in info_list if isinstance(d, dict)))
                            except Exception:
                                cap_total = 0

                            self._ep_red_success[i] += red_succ
                            self._win_breach_events += ev
                            self._win_protection_breach_events += gev
                            if cap_total > 0:
                                self._win_total_captures += cap_total
                                self._ep_captures[i] += cap_total

                            # blue collisions & improver interventions: sum over blue indices
                            if hasattr(self, "_blue_idx") and len(self._blue_idx) > 0:
                                for aj in self._blue_idx:
                                    if aj < len(info_list) and isinstance(info_list[aj], dict):
                                        self._win_blue_collisions += int(info_list[aj].get("collision", 0))
                                        self._win_improver_interventions += int(info_list[aj].get("action_improver", 0))
                    except Exception:
                        pass

                    if dones is not None:
                        dones_all = _np.all(dones, axis=1)
                        for i, ended in enumerate(dones_all.tolist()):
                            if ended:
                                self._ep_blue_returns_since_log.append(float(self._ep_blue_return_acc[i]))
                                self._ep_blue_return_acc[i] = 0.0
                                # push red success count for this finished episode
                                try:
                                    self._last5_red_success.append(int(self._ep_red_success[i]))
                                except Exception:
                                    pass
                                # push captures & red success counts for this finished episode
                                try:
                                    self._ep_captures_since_log.append(int(self._ep_captures[i]))
                                except Exception:
                                    pass
                                try:
                                    self._ep_red_success_since_log.append(int(self._ep_red_success[i]))
                                except Exception:
                                    pass
                                self._ep_captures[i] = 0
                                self._ep_red_success[i] = 0
                except Exception:
                    pass

                data = (
                    obs,
                    rewards,
                    dones,
                    infos,
                    values,
                    actions,
                    action_log_probs,
                    rnn_states,
                    rnn_states_critic,
                )

                # insert data into buffer
                self.insert(data)

            # compute return and update network
            self.compute()
            train_infos = self.train()

            # --- After each rollout, update Lagrangian dual variable ---
            if self.use_lagrangian_cost and self._roll_cost_count > 0:
                avg_cost = float(self._roll_cost_sum / max(1, self._roll_cost_count))
                # projected gradient ascent on lambda: lambda <- [lambda + lr*(avg_cost - budget)]_+
                new_lambda = self.lagrange_lambda + self.lambda_lr * (avg_cost - self.cost_budget)
                self.lagrange_lambda = float(max(0.0, new_lambda))
                self._last_avg_cost = float(avg_cost)
                # reset accumulators for next rollout
                self._roll_cost_sum = 0.0
                self._roll_cost_count = 0

            # post process
            total_num_steps = (episode + 1) * self.episode_length * self.n_rollout_threads

            # save model
            if episode % self.save_interval == 0 or episode == episodes - 1:
                # save snapshot with episode tag for persistent checkpoints
                self.save(tag=episode)

            # log information
            if episode % self.log_interval == 0:
                end = time.time()

                # Minimal terminal logging when Lagrangian safety is enabled
                if self.use_lagrangian_cost:
                    # Prepare metrics but avoid noisy prints
                    blue_sum = None
                    try:
                        agent_names = getattr(self.envs.envs[0], "agent_names", None)
                        if agent_names:
                            blue_idx = [i for i, n in enumerate(agent_names) if str(n).startswith("blue")]
                            if len(blue_idx) > 0:
                                # self.buffer.rewards shape: [T, E, A, 1]
                                blue_values = []
                                for i in blue_idx:
                                    per_env_sum = np.sum(self.buffer.rewards[:, :, i, 0], axis=0)  # [E]
                                    blue_values.append(float(np.mean(per_env_sum)))
                                blue_sum = float(np.mean(blue_values)) if len(blue_values) > 0 else 0.0
                                # TensorBoard scalar
                                try:
                                    self.writter.add_scalar("blue/episode_reward_sum", blue_sum, total_num_steps)
                                except Exception:
                                    pass
                                # Keep in-memory curve
                                self._blue_ep_index.append(int(episode))
                                self._blue_avg_history.append(float(blue_sum))
                                try:
                                    self._export_blue_curve()
                                except Exception:
                                    pass
                    except Exception:
                        pass

                    # TensorBoard for safety stats
                    try:
                        if hasattr(self, 'writter') and self.writter is not None:
                            self.writter.add_scalar("safe/lambda", float(self.lagrange_lambda), total_num_steps)
                            self.writter.add_scalar("safe/budget", float(self.cost_budget), total_num_steps)
                            self.writter.add_scalar("safe/avg_cost", float(self._last_avg_cost), total_num_steps)
                            self.writter.add_scalar("events/window_protection_breach_events", int(self._win_protection_breach_events), total_num_steps)
                    except Exception:
                        pass

                    # Single-line concise terminal output (add updates/time/FPS)
                    try:
                        elapsed = max(1e-6, (end - start))
                        fps = int(total_num_steps / elapsed)
                        print(
                            "[safe] upd={}/{}  steps={}/{}  time={:.1f}s  fps={}  blue_reward_sum={:.6f}  cost_avg={:.6f}  lambda={:.4f}  protection_breaches={}".format(
                                int(episode),
                                int(episodes),
                                int(total_num_steps),
                                int(self.num_env_steps),
                                float(elapsed),
                                int(fps),
                                float(blue_sum) if blue_sum is not None else 0.0,
                                float(self._last_avg_cost),
                                float(self.lagrange_lambda),
                                int(self._win_protection_breach_events),
                            )
                        )
                    except Exception:
                        # Fallback minimal
                        print(
                            "[safe] cost_avg={:.6f}  lambda={:.4f}  protection_breaches={}".format(
                                float(self._last_avg_cost), float(self.lagrange_lambda), int(self._win_protection_breach_events)
                            )
                        )

                    # Reset only the counters we exposed
                    self._win_protection_breach_events = 0
                    # Also clear real-episode cache to avoid growth
                    try:
                        if hasattr(self, "_ep_blue_returns_since_log"):
                            self._ep_blue_returns_since_log.clear()
                    except Exception:
                        pass

                    # Note: We intentionally hide scenario headers and other diagnostics when safe mode is on.
                    # Still log training scalars to TensorBoard.
                    self.log_train(train_infos, total_num_steps)
                else:
                    # Original verbose logging (no Lagrangian safety)
                    print(
                        "\n Scenario {} Algo {} Exp {} updates {}/{} episodes, total num timesteps {}/{}, FPS {}.\n".format(
                            self.all_args.scenario_name,
                            self.algorithm_name,
                            self.experiment_name,
                            episode,
                            episodes,
                            total_num_steps,
                            self.num_env_steps,
                            int(total_num_steps / (end - start)),
                        )
                    )

                    if self.env_name == "MPE":
                        for agent_id in range(self.num_agents):
                            idv_rews = []
                            for info in infos:
                                if "individual_reward" in info[agent_id].keys():
                                    idv_rews.append(info[agent_id]["individual_reward"])
                            train_infos[agent_id].update({"individual_rewards": np.mean(idv_rews)})
                            # self.buffer.rewards shape: [T, E, A, 1]
                            ep_sum = float(np.mean(np.sum(self.buffer.rewards[:, :, agent_id, 0], axis=0)))
                            train_infos[agent_id].update({"sum_episode_rewards": ep_sum})
                    self.log_train(train_infos, total_num_steps)

                    # Team-specific logging for battlefield (verbose mode)
                    try:
                        agent_names = getattr(self.envs.envs[0], "agent_names", None)
                        if agent_names:
                            blue_idx = [i for i, n in enumerate(agent_names) if str(n).startswith("blue")]
                            if len(blue_idx) > 0:
                                blue_values = []
                                for i in blue_idx:
                                    per_env_sum = np.sum(self.buffer.rewards[:, :, i, 0], axis=0)  # [E]
                                    blue_values.append(float(np.mean(per_env_sum)))
                                blue_sum = float(np.mean(blue_values)) if len(blue_values) > 0 else 0.0
                                print("blue episode reward sum: {}".format(blue_sum))
                                try:
                                    self.writter.add_scalar("blue/episode_reward_sum", blue_sum, total_num_steps)
                                except Exception:
                                    pass
                                self._blue_ep_index.append(int(episode))
                                self._blue_avg_history.append(float(blue_sum))
                                try:
                                    self._export_blue_curve()
                                except Exception:
                                    pass
                        if hasattr(self, "_ep_blue_returns_since_log"):
                            if len(self._ep_blue_returns_since_log) > 0:
                                arr = np.asarray(self._ep_blue_returns_since_log, dtype=np.float32)
                                real_cnt = int(arr.size)
                                real_mean = float(arr.mean())
                                real_min = float(arr.min())
                                real_max = float(arr.max())
                            else:
                                real_cnt = 0
                                real_mean = real_min = real_max = 0.0
                            print(
                                "blue real-episode return: count={}, mean={:.3f}, min={:.3f}, max={:.3f}".format(
                                    real_cnt, real_mean, real_min, real_max
                                )
                            )
                            try:
                                self.writter.add_scalar("blue/real_ep_return_mean", real_mean, total_num_steps)
                                self.writter.add_scalar("blue/real_ep_return_count", real_cnt, total_num_steps)
                            except Exception:
                                pass
                            self._ep_blue_returns_since_log.clear()

                        nz_ratio = (self._win_blue_nz / self._win_blue_total) if self._win_blue_total > 0 else 0.0
                        last5_avg_red_succ = (float(np.mean(self._last5_red_success)) if len(self._last5_red_success) > 0 else 0.0)
                        avg_captures_per_ep = float(np.mean(self._ep_captures_since_log)) if len(self._ep_captures_since_log) > 0 else 0.0
                        avg_red_breach_per_ep = float(np.mean(self._ep_red_success_since_log)) if len(self._ep_red_success_since_log) > 0 else 0.0
                        print(
                            "window blue nonzero-reward ratio: {:.3%}  capture_steps≈{}  breach_events={}  protection_breach_events={}".format(
                                nz_ratio, int(self._win_capture_steps), int(self._win_breach_events), int(self._win_protection_breach_events)
                            )
                        )
                        print(
                            "window blue_collisions={}  improver_interventions={}  last5_avg_red_success={:.3f}".format(
                                int(self._win_blue_collisions), int(self._win_improver_interventions), last5_avg_red_succ
                            )
                        )
                        print(
                            "avg captures/episode={:.3f}  avg red_breaks/episode={:.3f}".format(
                                avg_captures_per_ep, avg_red_breach_per_ep
                            )
                        )
                        try:
                            self.writter.add_scalar("blue/window_nonzero_ratio", nz_ratio, total_num_steps)
                            self.writter.add_scalar("events/window_capture_steps", int(self._win_capture_steps), total_num_steps)
                            self.writter.add_scalar("events/window_breach_events", int(self._win_breach_events), total_num_steps)
                            self.writter.add_scalar("events/window_protection_breach_events", int(self._win_protection_breach_events), total_num_steps)
                            self.writter.add_scalar("events/window_blue_collisions", int(self._win_blue_collisions), total_num_steps)
                            self.writter.add_scalar("events/window_improver_interventions", int(self._win_improver_interventions), total_num_steps)
                            self.writter.add_scalar("events/last5_red_success_avg", float(last5_avg_red_succ), total_num_steps)
                            self.writter.add_scalar("events/avg_captures_per_episode", float(avg_captures_per_ep), total_num_steps)
                            self.writter.add_scalar("events/avg_red_breaks_per_episode", float(avg_red_breach_per_ep), total_num_steps)
                        except Exception:
                            pass
                        self._win_blue_nz = 0
                        self._win_blue_total = 0
                        self._win_capture_steps = 0
                        self._win_breach_events = 0
                        self._win_protection_breach_events = 0
                        self._win_blue_collisions = 0
                        self._win_improver_interventions = 0
                        # reset episode-level windows
                        self._ep_captures_since_log.clear()
                        self._ep_red_success_since_log.clear()
                        self._win_total_captures = 0
                    except Exception:
                        pass

            # eval
            if episode % self.eval_interval == 0 and self.use_eval:
                self.eval(total_num_steps)

        # After training, persist blue team curve (CSV + PNG if available)
        self._export_blue_curve()

    def _export_blue_curve(self):
        if not (hasattr(self, "_blue_ep_index") and len(self._blue_ep_index) > 0):
            return
        import numpy as np
        save_dir = str(self.run_dir)
        # Save CSV
        try:
            csv_path = os.path.join(save_dir, "blue_episode_reward_sum.csv")
            data = np.column_stack([
                np.array(self._blue_ep_index, dtype=np.int32),
                np.array(self._blue_avg_history, dtype=np.float32)
            ])
            np.savetxt(csv_path, data, fmt=["%d", "%.6f"], delimiter=",", header="episode,blue_episode_reward_sum", comments="")
        except Exception:
            pass
        # Save PNG (optional)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            plt.figure(figsize=(8,4))
            plt.plot(self._blue_ep_index, self._blue_avg_history, label="Blue Episode Reward Sum")
            plt.xlabel("Episode")
            plt.ylabel("Reward Sum")
            plt.title("Blue Team Episode Reward Sum")
            plt.grid(True, alpha=0.3)
            plt.legend()
            png_path = os.path.join(save_dir, "blue_episode_reward_sum.png")
            plt.tight_layout()
            plt.savefig(png_path, dpi=150)
            plt.close()
        except Exception:
            pass

    def warmup(self):
        # reset env
        obs = self.envs.reset()  # shape = [env_num, agent_num, obs_dim]

        # replay buffer
        if self.use_centralized_V:
            share_obs = obs.reshape(self.n_rollout_threads, -1)  # shape = [env_num, agent_num * obs_dim]
            share_obs = np.expand_dims(share_obs, 1).repeat(
                self.num_agents, axis=1
            )  # shape = shape = [env_num, agent_num， agent_num * obs_dim]
        else:
            share_obs = obs

        self.buffer.share_obs[0] = share_obs.copy()
        self.buffer.obs[0] = obs.copy()

    @torch.no_grad()
    def collect(self, step):
        self.trainer.prep_rollout()
        (
            value,
            action,
            action_log_prob,
            rnn_states,
            rnn_states_critic,
        ) = self.trainer.policy.get_actions(
            np.concatenate(self.buffer.share_obs[step]),
            np.concatenate(self.buffer.obs[step]),
            np.concatenate(self.buffer.rnn_states[step]),
            np.concatenate(self.buffer.rnn_states_critic[step]),
            np.concatenate(self.buffer.masks[step]),
        )
        # [self.envs, agents, dim]
        values = np.array(np.split(_t2n(value), self.n_rollout_threads))  # [env_num, agent_num, 1]
        actions = np.array(np.split(_t2n(action), self.n_rollout_threads))  # [env_num, agent_num, action_dim]
        action_log_probs = np.array(
            np.split(_t2n(action_log_prob), self.n_rollout_threads)
        )  # [env_num, agent_num, 1]
        rnn_states = np.array(
            np.split(_t2n(rnn_states), self.n_rollout_threads)
        )  # [env_num, agent_num, 1, hidden_size]
        rnn_states_critic = np.array(
            np.split(_t2n(rnn_states_critic), self.n_rollout_threads)
        )  # [env_num, agent_num, 1, hidden_size]
        # rearrange action
        if self.envs.action_space[0].__class__.__name__ == "MultiDiscrete":
            for i in range(self.envs.action_space[0].shape):
                uc_actions_env = np.eye(self.envs.action_space[0].high[i] + 1)[actions[:, :, i]]
                if i == 0:
                    actions_env = uc_actions_env
                else:
                    actions_env = np.concatenate((actions_env, uc_actions_env), axis=2)
        elif self.envs.action_space[0].__class__.__name__ == "Discrete":
            # actions  --> actions_env : shape:[10, 1] --> [5, 2, 5]
            actions_env = np.squeeze(np.eye(self.envs.action_space[0].n)[actions], 2)
        else:
            # TODO 这里改造成自己环境需要的形式即可
            # TODO Here, you can change the shape of actions_env to fit your environment
            actions_env = actions
            # raise NotImplementedError

        return (
            values,
            actions,
            action_log_probs,
            rnn_states,
            rnn_states_critic,
            actions_env,
        )

    def insert(self, data):
        (
            obs,
            rewards,
            dones,
            infos,
            values,
            actions,
            action_log_probs,
            rnn_states,
            rnn_states_critic,
        ) = data

        rnn_states[dones == True] = np.zeros(
            ((dones == True).sum(), self.recurrent_N, self.hidden_size),
            dtype=np.float32,
        )
        rnn_states_critic[dones == True] = np.zeros(
            ((dones == True).sum(), *self.buffer.rnn_states_critic.shape[3:]),
            dtype=np.float32,
        )
        masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        masks[dones == True] = np.zeros(((dones == True).sum(), 1), dtype=np.float32)

        if self.use_centralized_V:
            share_obs = obs.reshape(self.n_rollout_threads, -1)
            share_obs = np.expand_dims(share_obs, 1).repeat(self.num_agents, axis=1)
        else:
            share_obs = obs

        self.buffer.insert(
            share_obs,
            obs,
            rnn_states,
            rnn_states_critic,
            actions,
            action_log_probs,
            values,
            rewards,
            masks,
        )

    @torch.no_grad()
    def eval(self, total_num_steps):
        eval_episode_rewards = []
        eval_obs = self.eval_envs.reset()

        eval_rnn_states = np.zeros(
            (self.n_eval_rollout_threads, *self.buffer.rnn_states.shape[2:]),
            dtype=np.float32,
        )
        eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)

        for eval_step in range(self.episode_length):
            self.trainer.prep_rollout()
            eval_action, eval_rnn_states = self.trainer.policy.act(
                np.concatenate(eval_obs),
                np.concatenate(eval_rnn_states),
                np.concatenate(eval_masks),
                deterministic=True,
            )
            eval_actions = np.array(np.split(_t2n(eval_action), self.n_eval_rollout_threads))
            eval_rnn_states = np.array(np.split(_t2n(eval_rnn_states), self.n_eval_rollout_threads))

            if self.eval_envs.action_space[0].__class__.__name__ == "MultiDiscrete":
                for i in range(self.eval_envs.action_space[0].shape):
                    eval_uc_actions_env = np.eye(self.eval_envs.action_space[0].high[i] + 1)[
                        eval_actions[:, :, i]
                    ]
                    if i == 0:
                        eval_actions_env = eval_uc_actions_env
                    else:
                        eval_actions_env = np.concatenate((eval_actions_env, eval_uc_actions_env), axis=2)
            elif self.eval_envs.action_space[0].__class__.__name__ == "Discrete":
                eval_actions_env = np.squeeze(np.eye(self.eval_envs.action_space[0].n)[eval_actions], 2)
            else:
                # Continuous Box or other: pass through
                eval_actions_env = eval_actions

            # Obser reward and next obs
            eval_obs, eval_rewards, eval_dones, eval_infos = self.eval_envs.step(eval_actions_env)
            eval_episode_rewards.append(eval_rewards)

            eval_rnn_states[eval_dones == True] = np.zeros(
                ((eval_dones == True).sum(), self.recurrent_N, self.hidden_size),
                dtype=np.float32,
            )
            eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)
            eval_masks[eval_dones == True] = np.zeros(((eval_dones == True).sum(), 1), dtype=np.float32)

        eval_episode_rewards = np.array(eval_episode_rewards)
        eval_env_infos = {}
        eval_env_infos["eval_average_episode_rewards"] = np.sum(np.array(eval_episode_rewards), axis=0)
        eval_average_episode_rewards = np.mean(eval_env_infos["eval_average_episode_rewards"])
        print("eval average episode rewards of agent: " + str(eval_average_episode_rewards))
        self.log_env(eval_env_infos, total_num_steps)

    @torch.no_grad()
    def render(self):
        """Visualize the env."""
        envs = self.envs

        all_frames = []
        for episode in range(self.all_args.render_episodes):
            obs = envs.reset()
            if self.all_args.save_gifs:
                image = envs.render("rgb_array")[0][0]
                all_frames.append(image)
            else:
                envs.render("human")

            rnn_states = np.zeros(
                (
                    self.n_rollout_threads,
                    self.num_agents,
                    self.recurrent_N,
                    self.hidden_size,
                ),
                dtype=np.float32,
            )
            masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)

            episode_rewards = []

            for step in range(self.episode_length):
                calc_start = time.time()

                self.trainer.prep_rollout()
                action, rnn_states = self.trainer.policy.act(
                    np.concatenate(obs),
                    np.concatenate(rnn_states),
                    np.concatenate(masks),
                    deterministic=True,
                )
                actions = np.array(np.split(_t2n(action), self.n_rollout_threads))
                rnn_states = np.array(np.split(_t2n(rnn_states), self.n_rollout_threads))

                if envs.action_space[0].__class__.__name__ == "MultiDiscrete":
                    for i in range(envs.action_space[0].shape):
                        uc_actions_env = np.eye(envs.action_space[0].high[i] + 1)[actions[:, :, i]]
                        if i == 0:
                            actions_env = uc_actions_env
                        else:
                            actions_env = np.concatenate((actions_env, uc_actions_env), axis=2)
                elif envs.action_space[0].__class__.__name__ == "Discrete":
                    actions_env = np.squeeze(np.eye(envs.action_space[0].n)[actions], 2)
                else:
                    # Continuous Box or other: pass through
                    actions_env = actions

                # Obser reward and next obs
                obs, rewards, dones, infos = envs.step(actions_env)
                episode_rewards.append(rewards)

                rnn_states[dones == True] = np.zeros(
                    ((dones == True).sum(), self.recurrent_N, self.hidden_size),
                    dtype=np.float32,
                )
                masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
                masks[dones == True] = np.zeros(((dones == True).sum(), 1), dtype=np.float32)

                if self.all_args.save_gifs:
                    image = envs.render("rgb_array")[0][0]
                    all_frames.append(image)
                    calc_end = time.time()
                    elapsed = calc_end - calc_start
                    if elapsed < self.all_args.ifi:
                        time.sleep(self.all_args.ifi - elapsed)
                else:
                    envs.render("human")

            print("average episode rewards is: " + str(np.mean(np.sum(np.array(episode_rewards), axis=0))))

        # if self.all_args.save_gifs:
        #     imageio.mimsave(str(self.gif_dir) + '/render.gif', all_frames, duration=self.all_args.ifi)
