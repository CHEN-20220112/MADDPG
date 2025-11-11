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
from runner.separated.base_runner import Runner


def _t2n(x):
    return x.detach().cpu().numpy()


class EnvRunner(Runner):
    def __init__(self, config):
        super(EnvRunner, self).__init__(config)
        # Track blue team episode reward sums for plotting
        self._blue_avg_history = []  # store episode reward sums per log step
        self._blue_ep_index = []     # corresponding episode indices
        # Track additional per-log metrics for plotting
        self._avg_blue_collisions_history = []
        self._avg_improver_history = []
        self._avg_captures_history = []
        self._avg_red_breaks_history = []
        self._avg_coverage_history = []
        # Normalized coverage history (avg_coverage_per_episode / theoretical_max)
        self._normalized_coverage_history = []
        # Optional peak/last-k coverage histories per episode (averaged per log window)
        self._avg_cov_peak_history = []
        self._avg_cov_lastk_history = []
        # --- Real-episode stats & window diagnostics ---
        # Per-env accumulator of blue-team returns within the current real episode
        import numpy as _np
        self._ep_blue_return_acc = _np.zeros((self.n_rollout_threads,), dtype=_np.float64)
        # Completed real-episode blue returns collected since last log
        self._ep_blue_returns_since_log = []
        # Window diagnostics: count non-zero blue rewards and total blue reward entries
        self._win_blue_nz = 0
        self._win_blue_total = 0
        # Approx event counters per window
        self._win_capture_steps = 0  # heuristic: #blue rewards >= 9 in steps across threads
        self._win_breach_events = 0  # from infos['red_breach_events']
        # Additional window counters
        self._win_blue_collisions = 0
        self._win_improver_interventions = 0
        # Track red success per env episode and last-5-episode average
        from collections import deque
        self._ep_red_success = np.zeros((self.n_rollout_threads,), dtype=np.int32)
        self._last5_red_success = deque(maxlen=5)
        # Capture statistics: per-env episode accumulator and windowed totals
        self._ep_captures = np.zeros((self.n_rollout_threads,), dtype=np.int32)
        self._ep_captures_since_log = []
        # Per-episode intercept rate (captures / (captures + red_breaks)) collected since last log
        self._ep_intercept_since_log = []
        # red success per-episode since last log (for windowed averaging)
        self._ep_red_success_since_log = []
        self._win_total_captures = 0
        # Coverage accumulators (per env thread) and per-window finished-episode list
        self._ep_cov_sum = np.zeros((self.n_rollout_threads,), dtype=np.float64)
        self._ep_cov_cnt = np.zeros((self.n_rollout_threads,), dtype=np.int32)
        self._ep_coverage_since_log = []
        # Keep step-level coverage traces per env to compute peak/last-k stats
        self._cov_trace = [[] for _ in range(self.n_rollout_threads)]
        # Last-k window for end-of-episode coverage stat (default 50 steps)
        try:
            self._cov_lastk = int(float(os.environ.get("BF_COVERAGE_LASTK", 50)))
        except Exception:
            self._cov_lastk = 50
        # Theoretical maximum coverage fraction for normalization
        # Default uses current battlefield constants (n_blue=3, R_cap=1.5+0.5+10, R_prot=35) -> ~0.353
        try:
            _denv = float(os.environ.get("BF_COVERAGE_THEORETICAL_MAX", "nan"))
            if _denv == _denv:  # not NaN
                self._coverage_theoretical_max = float(max(1e-8, _denv))
            else:
                raise ValueError
        except Exception:
            n_blue = 3.0
            r_cap = 1.5 + 0.5 + 10.0
            r_prot = 35.0
            self._coverage_theoretical_max = float(min(1.0, n_blue * (r_cap / r_prot) ** 2))
        # Cache blue indices once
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
        self.lagrange_lambda = 0.0
        self._roll_cost_sum = 0.0
        self._roll_cost_count = 0
        self._last_avg_cost = 0.0
        self._win_protection_breach_events = 0
        # Track last log timestamp to compute interval between logs
        try:
            self._last_log_time = float(time.time())
        except Exception:
            self._last_log_time = None
        # History for exported per-log intercept rates
        self._avg_intercept_history = []

    def run(self):
        self.warmup()

        start = time.time()
        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads

        for episode in range(episodes):
            if self.use_linear_lr_decay:
                for agent_id in range(self.num_agents):
                    self.trainer[agent_id].policy.lr_decay(episode, episodes)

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

                # Apply Lagrangian penalty to rewards using per-agent safety_cost from infos (for blue agents)
                if self.use_lagrangian_cost and hasattr(self, "_blue_idx"):
                    try:
                        E = rewards.shape[0]
                        A = rewards.shape[1]
                        for ei in range(E):
                            info_list = infos[ei] if isinstance(infos, (list, tuple)) else []
                            for aj in (self._blue_idx if len(self._blue_idx) > 0 else range(A)):
                                cost = 0.0
                                if isinstance(info_list, (list, tuple)) and aj < len(info_list):
                                    info = info_list[aj] or {}
                                    if isinstance(info, dict):
                                        cost = float(info.get("safety_cost", 0.0))
                                rewards[ei, aj, 0] = rewards[ei, aj, 0] - (self.lagrange_lambda * cost)
                                self._roll_cost_sum += float(cost)
                                self._roll_cost_count += 1
                    except Exception:
                        pass

                # --- accumulate real-episode metrics & window diagnostics ---
                try:
                    import numpy as _np
                    # rewards shape: [E, A, 1]; dones: [E, A]
                    if hasattr(self, "_blue_idx") and len(self._blue_idx) > 0:
                        # Per-env sum of blue rewards for this step
                        step_blue_sum_per_env = _np.sum(rewards[:, self._blue_idx, 0], axis=1)  # [E]
                        self._ep_blue_return_acc += step_blue_sum_per_env.astype(_np.float64)

                        # Non-zero ratio accounting
                        blue_step_entries = rewards[:, self._blue_idx, 0]
                        self._win_blue_nz += int(_np.count_nonzero(blue_step_entries))
                        self._win_blue_total += int(blue_step_entries.size)

                        # Heuristic capture counting: reward spikes near +10
                        self._win_capture_steps += int(_np.sum(blue_step_entries >= 9.0))

                    # Breach events and other metrics from infos (duplicated per agent; read once per env)
                    try:
                        # infos is np.array/list of length E; each element is List[dict] per agent (ordered by agent_names)
                        for i in range(len(infos)):
                            info_list = infos[i]
                            # Normalize numpy arrays to Python lists for consistent processing
                            if isinstance(info_list, _np.ndarray):
                                info_list = info_list.tolist()
                            if not isinstance(info_list, (list, tuple)) or len(info_list) == 0:
                                continue
                            # Aggregate step-level events across all agent infos (some agents may be absent at this step)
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
                            # captures_total is duplicated across present agents; take max to avoid over-count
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

                            # blue collisions & improver interventions: sum over blue agent indices
                            if hasattr(self, "_blue_idx") and len(self._blue_idx) > 0:
                                for aj in self._blue_idx:
                                    if aj < len(info_list) and isinstance(info_list[aj], dict):
                                        self._win_blue_collisions += int(info_list[aj].get("collision", 0))
                                        self._win_improver_interventions += int(info_list[aj].get("action_improver", 0))
                            # coverage fraction (duplicated per agent): take max across agents
                            try:
                                cov = float(max(float(d.get("coverage_fraction", 0.0)) for d in info_list if isinstance(d, dict)))
                            except Exception:
                                cov = 0.0
                            # accumulate coverage step values per env thread
                            try:
                                self._ep_cov_sum[i] += float(cov)
                                self._ep_cov_cnt[i] += 1
                                # record step-level coverage for peak/last-k stats
                                self._cov_trace[i].append(float(cov))
                            except Exception:
                                pass
                    except Exception:
                        pass

                    # On real episode end for an env thread (all agents done), commit and reset accumulator
                    if dones is not None:
                        # dones shape [E, A]
                        dones_all = _np.all(dones, axis=1)  # [E]
                        for i, ended in enumerate(dones_all.tolist()):
                            if ended:
                                self._ep_blue_returns_since_log.append(float(self._ep_blue_return_acc[i]))
                                self._ep_blue_return_acc[i] = 0.0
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
                                # compute per-episode intercept rate = captures / (captures + red_breaks)
                                try:
                                    cap_val = int(self._ep_captures[i])
                                    red_val = int(self._ep_red_success[i])
                                    denom = cap_val + red_val
                                    if denom > 0:
                                        self._ep_intercept_since_log.append(float(cap_val) / float(denom))
                                    else:
                                        # No finished red outcome this episode: append 0.0 (will be ignored in averages if desired)
                                        self._ep_intercept_since_log.append(0.0)
                                except Exception:
                                    pass
                                self._ep_red_success[i] = 0
                                self._ep_captures[i] = 0
                                # finalize coverage average for this finished episode
                                try:
                                    if self._ep_cov_cnt[i] > 0:
                                        self._ep_coverage_since_log.append(float(self._ep_cov_sum[i] / float(self._ep_cov_cnt[i])))
                                except Exception:
                                    pass
                                # compute peak and last-k coverage for this finished episode
                                try:
                                    if isinstance(self._cov_trace[i], list) and len(self._cov_trace[i]) > 0:
                                        ep_cov_peak = float(max(self._cov_trace[i]))
                                        k = int(max(1, self._cov_lastk))
                                        arr = np.asarray(self._cov_trace[i], dtype=np.float32)
                                        ep_cov_lastk = float(np.mean(arr[-k:])) if arr.size > 0 else 0.0
                                    else:
                                        ep_cov_peak = 0.0
                                        ep_cov_lastk = 0.0
                                    # Initialize containers if missing
                                    if not hasattr(self, "_ep_cov_peak_since_log"):
                                        self._ep_cov_peak_since_log = []
                                    if not hasattr(self, "_ep_cov_lastk_since_log"):
                                        self._ep_cov_lastk_since_log = []
                                    self._ep_cov_peak_since_log.append(ep_cov_peak)
                                    self._ep_cov_lastk_since_log.append(ep_cov_lastk)
                                except Exception:
                                    pass
                                # reset per-episode coverage accumulators/traces
                                self._ep_cov_sum[i] = 0.0
                                self._ep_cov_cnt[i] = 0
                                try:
                                    self._cov_trace[i].clear()
                                except Exception:
                                    self._cov_trace[i] = []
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

            # Lagrangian dual update after rollout
            if self.use_lagrangian_cost and self._roll_cost_count > 0:
                avg_cost = float(self._roll_cost_sum / max(1, self._roll_cost_count))
                new_lambda = self.lagrange_lambda + self.lambda_lr * (avg_cost - self.cost_budget)
                self.lagrange_lambda = float(max(0.0, new_lambda))
                self._last_avg_cost = float(avg_cost)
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

                if self.use_lagrangian_cost:
                    # Minimal safe logging: only reward, cost, lambda, and protection breaches
                    blue_sum = None
                    try:
                        agent_names = getattr(self.envs.envs[0], "agent_names", None)
                        if agent_names:
                            blue_idx = [i for i, n in enumerate(agent_names) if str(n).startswith("blue")]
                            if len(blue_idx) > 0:
                                blue_values = []
                                for i in blue_idx:
                                    per_env_sum = np.sum(self.buffer[i].rewards, axis=0)  # [E, 1]
                                    blue_values.append(float(np.mean(per_env_sum)))
                                blue_sum = float(np.mean(blue_values))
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
                    except Exception:
                        pass

                    # TensorBoard: safety metrics
                    try:
                        if hasattr(self, 'writter') and self.writter is not None:
                            self.writter.add_scalar("safe/lambda", float(self.lagrange_lambda), total_num_steps)
                            self.writter.add_scalar("safe/budget", float(self.cost_budget), total_num_steps)
                            self.writter.add_scalar("safe/avg_cost", float(self._last_avg_cost), total_num_steps)
                            self.writter.add_scalar("events/window_protection_breach_events", int(self._win_protection_breach_events), total_num_steps)
                    except Exception:
                        pass

                    # Single concise terminal line (add updates/time/FPS)
                    try:
                        elapsed = max(1e-6, (end - start))
                        fps = int(total_num_steps / elapsed)
                        # interval since last log
                        try:
                            interval = float(end - self._last_log_time) if self._last_log_time is not None else float(elapsed)
                        except Exception:
                            interval = float(elapsed)
                        print(
                            "[safe] upd={}/{}  steps={}/{}  time={:.1f}s  intv={:.1f}s  fps={}  blue_reward_sum={:.6f}  cost_avg={:.6f}  lambda={:.4f}  protection_breaches={}".format(
                                int(episode),
                                int(episodes),
                                int(total_num_steps),
                                int(self.num_env_steps),
                                float(elapsed),
                                float(interval),
                                int(fps),
                                float(blue_sum) if blue_sum is not None else 0.0,
                                float(self._last_avg_cost),
                                float(self.lagrange_lambda),
                                int(self._win_protection_breach_events),
                            )
                        )
                        # write log-interval duration to TB
                        try:
                            if hasattr(self, 'writter') and self.writter is not None:
                                self.writter.add_scalar("train/log_interval_seconds", float(interval), total_num_steps)
                        except Exception:
                            pass
                        # update last log timestamp
                        try:
                            self._last_log_time = float(end)
                        except Exception:
                            pass
                    except Exception:
                        print(
                            "[safe] cost_avg={:.6f}  lambda={:.4f}  protection_breaches={}".format(
                                float(self._last_avg_cost), float(self.lagrange_lambda), int(self._win_protection_breach_events)
                            )
                        )

                    # Reset exposed counters
                    self._win_protection_breach_events = 0
                    try:
                        if hasattr(self, "_ep_blue_returns_since_log"):
                            self._ep_blue_returns_since_log.clear()
                    except Exception:
                        pass

                    # Still log training scalars silently
                    self.log_train(train_infos, total_num_steps)
                else:
                    # Verbose logging when safety disabled
                    # compute elapsed and interval for verbose branch
                    try:
                        elapsed = max(1e-6, (end - start))
                        fps = int(total_num_steps / elapsed)
                    except Exception:
                        elapsed = 0.0
                        fps = 0
                    try:
                        interval = float(end - self._last_log_time) if self._last_log_time is not None else float(elapsed)
                    except Exception:
                        interval = float(elapsed)
                    print(
                        "\n Scenario {} Algo {} Exp {} updates {}/{} episodes, total num timesteps {}/{}, time={:.1f}s  intv={:.1f}s  FPS {}.\n".format(
                            self.all_args.scenario_name,
                            self.algorithm_name,
                            self.experiment_name,
                            episode,
                            episodes,
                            total_num_steps,
                            self.num_env_steps,
                            float(elapsed),
                            float(interval),
                            int(fps),
                        )
                    )
                    # compute interval since last log
                    try:
                        interval = float(end - self._last_log_time) if self._last_log_time is not None else float(max(1e-6, (end - start)))
                    except Exception:
                        interval = float(max(1e-6, (end - start)))
                    try:
                        if hasattr(self, 'writter') and self.writter is not None:
                            self.writter.add_scalar("train/log_interval_seconds", float(interval), total_num_steps)
                    except Exception:
                        pass
                    try:
                        self._last_log_time = float(end)
                    except Exception:
                        pass

                    if self.env_name == "MPE":
                        for agent_id in range(self.num_agents):
                            idv_rews = []
                            for info in infos:
                                if "individual_reward" in info[agent_id].keys():
                                    idv_rews.append(info[agent_id]["individual_reward"])
                            train_infos[agent_id].update({"individual_rewards": np.mean(idv_rews)})
                            ep_sum = float(np.mean(np.sum(self.buffer[agent_id].rewards, axis=0)))
                            train_infos[agent_id].update({"sum_episode_rewards": ep_sum})
                    self.log_train(train_infos, total_num_steps)

                    # Battlefield verbose logging
                    try:
                        agent_names = getattr(self.envs.envs[0], "agent_names", None)
                        if agent_names:
                            blue_idx = [i for i, n in enumerate(agent_names) if str(n).startswith("blue")]
                            if len(blue_idx) > 0:
                                blue_values = []
                                for i in blue_idx:
                                    per_env_sum = np.sum(self.buffer[i].rewards, axis=0)  # [E, 1]
                                    blue_values.append(float(np.mean(per_env_sum)))
                                blue_sum = float(np.mean(blue_values))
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
                        # Suppress printing/logging of per-window blue real-episode return stats
                        # (was: blue real-episode return: count=..., mean=..., min=..., max=...)
                        # We still compute finished_count to allow per-episode averaging of other window counters.
                        if hasattr(self, "_ep_blue_returns_since_log"):
                            if len(self._ep_blue_returns_since_log) > 0:
                                arr = np.asarray(self._ep_blue_returns_since_log, dtype=np.float32)
                                finished_count = int(arr.size)
                                # Keep the per-episode lists cleared after sampling
                            else:
                                finished_count = 0
                            self._ep_blue_returns_since_log.clear()

                        # Suppress printing of window-level nonzero ratio, capture_steps, breach_events,
                        # protection_breach_events and last5_avg_red_success as requested.
                        # Compute per-finished-episode averages for blue collisions and improver interventions
                        finished = finished_count if 'finished_count' in locals() else 0
                        avg_blue_collisions_per_ep = float(self._win_blue_collisions) / float(finished) if finished > 0 else 0.0
                        avg_improver_interventions_per_ep = float(self._win_improver_interventions) / float(finished) if finished > 0 else 0.0
                        print(
                            "avg blue_collisions/episode={:.3f}  avg improver_interventions/episode={:.3f}".format(
                                avg_blue_collisions_per_ep, avg_improver_interventions_per_ep
                            )
                        )
                        # Average captures and red-breaks per finished episode in the last window
                        avg_captures_per_ep = float(np.mean(self._ep_captures_since_log)) if len(self._ep_captures_since_log) > 0 else 0.0
                        avg_red_breach_per_ep = float(np.mean(self._ep_red_success_since_log)) if len(self._ep_red_success_since_log) > 0 else 0.0
                        avg_coverage_per_ep = float(np.mean(self._ep_coverage_since_log)) if len(self._ep_coverage_since_log) > 0 else 0.0
                        # Average per-episode intercept rate for reds: captures / (captures + red_breaks)
                        avg_intercept_per_ep = float(np.mean(self._ep_intercept_since_log)) if len(self._ep_intercept_since_log) > 0 else 0.0
                        # peak and last-k coverage per episode
                        avg_cov_peak_per_ep = float(np.mean(getattr(self, "_ep_cov_peak_since_log", []))) if getattr(self, "_ep_cov_peak_since_log", None) and len(self._ep_cov_peak_since_log) > 0 else 0.0
                        avg_cov_lastk_per_ep = float(np.mean(getattr(self, "_ep_cov_lastk_since_log", []))) if getattr(self, "_ep_cov_lastk_since_log", None) and len(self._ep_cov_lastk_since_log) > 0 else 0.0
                        # normalized coverage (w.r.t. theoretical max)
                        try:
                            denom = float(max(1e-8, self._coverage_theoretical_max))
                            normalized_coverage_per_ep = float(min(1.0, max(0.0, avg_coverage_per_ep / denom)))
                        except Exception:
                            normalized_coverage_per_ep = 0.0
                        print(
                            "avg captures/episode={:.3f}  avg red_breaks/episode={:.3f}  avg intercept_rate={:.3f}  avg coverage/episode={:.2%}  norm_coverage={:.2%}  peak={:.2%}  last{}={:.2%}".format(
                                avg_captures_per_ep,
                                avg_red_breach_per_ep,
                                avg_intercept_per_ep,
                                avg_coverage_per_ep,
                                normalized_coverage_per_ep,
                                avg_cov_peak_per_ep,
                                int(self._cov_lastk),
                                avg_cov_lastk_per_ep,
                            )
                        )
                        try:
                            # Emit per-episode averaged collision/intervention scalars instead of window totals
                            self.writter.add_scalar("events/avg_blue_collisions_per_episode", float(avg_blue_collisions_per_ep), total_num_steps)
                            self.writter.add_scalar("events/avg_improver_interventions_per_episode", float(avg_improver_interventions_per_ep), total_num_steps)
                            self.writter.add_scalar("events/avg_captures_per_episode", float(avg_captures_per_ep), total_num_steps)
                            self.writter.add_scalar("events/avg_red_breaks_per_episode", float(avg_red_breach_per_ep), total_num_steps)
                            self.writter.add_scalar("events/avg_coverage_per_episode", float(avg_coverage_per_ep), total_num_steps)
                            self.writter.add_scalar("events/normalized_coverage_per_episode", float(normalized_coverage_per_ep), total_num_steps)
                            self.writter.add_scalar("events/avg_coverage_peak_per_episode", float(avg_cov_peak_per_ep), total_num_steps)
                            self.writter.add_scalar("events/avg_coverage_last{}_per_episode".format(int(self._cov_lastk)), float(avg_cov_lastk_per_ep), total_num_steps)
                            self.writter.add_scalar("events/avg_red_intercept_rate_per_episode", float(avg_intercept_per_ep), total_num_steps)
                        except Exception:
                            pass
                        # Persist per-log histories and export CSV/PNG
                        try:
                            self._avg_blue_collisions_history.append(avg_blue_collisions_per_ep)
                            self._avg_improver_history.append(avg_improver_interventions_per_ep)
                            self._avg_captures_history.append(avg_captures_per_ep)
                            self._avg_red_breaks_history.append(avg_red_breach_per_ep)
                            self._avg_coverage_history.append(avg_coverage_per_ep)
                            self._normalized_coverage_history.append(normalized_coverage_per_ep)
                            self._avg_cov_peak_history.append(avg_cov_peak_per_ep)
                            self._avg_cov_lastk_history.append(avg_cov_lastk_per_ep)
                            self._avg_intercept_history.append(avg_intercept_per_ep)
                            # Ensure episode index aligned
                            if not (hasattr(self, '_blue_ep_index') and len(self._blue_ep_index) > 0 and self._blue_ep_index[-1] == int(episode)):
                                self._blue_ep_index.append(int(episode))
                            try:
                                self._export_event_curves()
                            except Exception:
                                pass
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
                        try:
                            self._ep_captures_since_log.clear()
                        except Exception:
                            pass
                        try:
                            self._ep_intercept_since_log.clear()
                        except Exception:
                            pass
                        try:
                            self._ep_red_success_since_log.clear()
                        except Exception:
                            pass
                        try:
                            self._ep_coverage_since_log.clear()
                        except Exception:
                            pass
                        try:
                            if hasattr(self, "_ep_cov_peak_since_log"):
                                self._ep_cov_peak_since_log.clear()
                        except Exception:
                            pass
                        try:
                            if hasattr(self, "_ep_cov_lastk_since_log"):
                                self._ep_cov_lastk_since_log.clear()
                        except Exception:
                            pass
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

    def _export_event_curves(self):
        """Export CSV + PNG for collisions/improver/captures/red_breaks histories.
        Uses the same episode index series as `_blue_ep_index`.
        """
        if not (hasattr(self, "_blue_ep_index") and len(self._blue_ep_index) > 0):
            return
        import numpy as _np
        save_dir = str(self.run_dir)
        # Prepare data arrays
        idx = _np.array(self._blue_ep_index, dtype=_np.int32)
        try:
            # CSVs
            if len(self._avg_blue_collisions_history) == len(idx):
                csv_path = os.path.join(save_dir, "avg_blue_collisions_per_episode.csv")
                data = _np.column_stack([idx, _np.array(self._avg_blue_collisions_history, dtype=_np.float32)])
                _np.savetxt(csv_path, data, fmt=["%d", "%.6f"], delimiter=",", header="episode,avg_blue_collisions_per_episode", comments="")
            if len(self._avg_improver_history) == len(idx):
                csv_path = os.path.join(save_dir, "avg_improver_interventions_per_episode.csv")
                data = _np.column_stack([idx, _np.array(self._avg_improver_history, dtype=_np.float32)])
                _np.savetxt(csv_path, data, fmt=["%d", "%.6f"], delimiter=",", header="episode,avg_improver_interventions_per_episode", comments="")
            if len(self._avg_captures_history) == len(idx):
                csv_path = os.path.join(save_dir, "avg_captures_per_episode.csv")
                data = _np.column_stack([idx, _np.array(self._avg_captures_history, dtype=_np.float32)])
                _np.savetxt(csv_path, data, fmt=["%d", "%.6f"], delimiter=",", header="episode,avg_captures_per_episode", comments="")
            if len(self._avg_red_breaks_history) == len(idx):
                csv_path = os.path.join(save_dir, "avg_red_breaks_per_episode.csv")
                data = _np.column_stack([idx, _np.array(self._avg_red_breaks_history, dtype=_np.float32)])
                _np.savetxt(csv_path, data, fmt=["%d", "%.6f"], delimiter=",", header="episode,avg_red_breaks_per_episode", comments="")
            if len(self._avg_coverage_history) == len(idx):
                csv_path = os.path.join(save_dir, "avg_coverage_per_episode.csv")
                data = _np.column_stack([idx, _np.array(self._avg_coverage_history, dtype=_np.float32)])
                _np.savetxt(csv_path, data, fmt=["%d", "%.6f"], delimiter=",", header="episode,avg_coverage_per_episode", comments="")
            if len(self._normalized_coverage_history) == len(idx):
                csv_path = os.path.join(save_dir, "normalized_coverage_per_episode.csv")
                data = _np.column_stack([idx, _np.array(self._normalized_coverage_history, dtype=_np.float32)])
                _np.savetxt(csv_path, data, fmt=["%d", "%.6f"], delimiter=",", header="episode,normalized_coverage_per_episode", comments="")
            if len(self._avg_cov_peak_history) == len(idx):
                csv_path = os.path.join(save_dir, "avg_coverage_peak_per_episode.csv")
                data = _np.column_stack([idx, _np.array(self._avg_cov_peak_history, dtype=_np.float32)])
                _np.savetxt(csv_path, data, fmt=["%d", "%.6f"], delimiter=",", header="episode,avg_coverage_peak_per_episode", comments="")
            if len(self._avg_cov_lastk_history) == len(idx):
                csv_path = os.path.join(save_dir, f"avg_coverage_last{int(getattr(self,'_cov_lastk',50))}_per_episode.csv")
                data = _np.column_stack([idx, _np.array(self._avg_cov_lastk_history, dtype=_np.float32)])
                _np.savetxt(csv_path, data, fmt=["%d", "%.6f"], delimiter=",", header=f"episode,avg_coverage_last{int(getattr(self,'_cov_lastk',50))}_per_episode", comments="")
            if len(self._avg_intercept_history) == len(idx):
                csv_path = os.path.join(save_dir, "avg_red_intercept_rate_per_episode.csv")
                data = _np.column_stack([idx, _np.array(self._avg_intercept_history, dtype=_np.float32)])
                _np.savetxt(csv_path, data, fmt=["%d", "%.6f"], delimiter=",", header="episode,avg_red_intercept_rate_per_episode", comments="")
        except Exception:
            pass

        # PNG plots
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            # collisions
            if len(self._avg_blue_collisions_history) == len(idx):
                plt.figure(figsize=(8, 3))
                plt.plot(idx, self._avg_blue_collisions_history, label="avg_blue_collisions_per_episode")
                plt.xlabel("Episode")
                plt.ylabel("Avg Collisions / Episode")
                plt.grid(True, alpha=0.3)
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, "avg_blue_collisions_per_episode.png"), dpi=150)
                plt.close()
            # improver
            if len(self._avg_improver_history) == len(idx):
                plt.figure(figsize=(8, 3))
                plt.plot(idx, self._avg_improver_history, label="avg_improver_interventions_per_episode")
                plt.xlabel("Episode")
                plt.ylabel("Avg Improver Interventions / Episode")
                plt.grid(True, alpha=0.3)
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, "avg_improver_interventions_per_episode.png"), dpi=150)
                plt.close()
            # captures
            if len(self._avg_captures_history) == len(idx):
                plt.figure(figsize=(8, 3))
                plt.plot(idx, self._avg_captures_history, label="avg_captures_per_episode")
                plt.xlabel("Episode")
                plt.ylabel("Avg Captures / Episode")
                plt.grid(True, alpha=0.3)
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, "avg_captures_per_episode.png"), dpi=150)
                plt.close()
            # red breaks
            if len(self._avg_red_breaks_history) == len(idx):
                plt.figure(figsize=(8, 3))
                plt.plot(idx, self._avg_red_breaks_history, label="avg_red_breaks_per_episode")
                plt.xlabel("Episode")
                plt.ylabel("Avg Red Breaks / Episode")
                plt.grid(True, alpha=0.3)
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, "avg_red_breaks_per_episode.png"), dpi=150)
                plt.close()
            # coverage
            if len(self._avg_coverage_history) == len(idx):
                plt.figure(figsize=(8, 3))
                plt.plot(idx, self._avg_coverage_history, label="avg_coverage_per_episode")
                plt.xlabel("Episode")
                plt.ylabel("Avg Coverage Fraction / Episode")
                plt.grid(True, alpha=0.3)
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, "avg_coverage_per_episode.png"), dpi=150)
                plt.close()
            # normalized coverage
            if len(self._normalized_coverage_history) == len(idx):
                plt.figure(figsize=(8, 3))
                plt.plot(idx, self._normalized_coverage_history, label="normalized_coverage_per_episode")
                plt.xlabel("Episode")
                plt.ylabel("Normalized Coverage / Episode")
                plt.grid(True, alpha=0.3)
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, "normalized_coverage_per_episode.png"), dpi=150)
                plt.close()
            # peak coverage per episode (avg across window)
            if len(self._avg_cov_peak_history) == len(idx):
                plt.figure(figsize=(8, 3))
                plt.plot(idx, self._avg_cov_peak_history, label="avg_coverage_peak_per_episode")
                plt.xlabel("Episode")
                plt.ylabel("Peak Coverage / Episode")
                plt.grid(True, alpha=0.3)
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, "avg_coverage_peak_per_episode.png"), dpi=150)
                plt.close()
            # last-k coverage per episode (avg across window)
            if len(self._avg_cov_lastk_history) == len(idx):
                plt.figure(figsize=(8, 3))
                plt.plot(idx, self._avg_cov_lastk_history, label=f"avg_coverage_last{int(getattr(self,'_cov_lastk',50))}_per_episode")
                plt.xlabel("Episode")
                plt.ylabel(f"Last {int(getattr(self,'_cov_lastk',50))} Avg Coverage / Episode")
                plt.grid(True, alpha=0.3)
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, f"avg_coverage_last{int(getattr(self,'_cov_lastk',50))}_per_episode.png"), dpi=150)
                plt.close()
            # red intercept rate
            if len(self._avg_intercept_history) == len(idx):
                plt.figure(figsize=(8, 3))
                plt.plot(idx, self._avg_intercept_history, label="avg_red_intercept_rate_per_episode")
                plt.xlabel("Episode")
                plt.ylabel("Avg Red Intercept Rate / Episode")
                plt.grid(True, alpha=0.3)
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, "avg_red_intercept_rate_per_episode.png"), dpi=150)
                plt.close()
        except Exception:
            pass

    def warmup(self):
        # reset env
        obs = self.envs.reset()  # shape = [env_num, agent_num, obs_dim]

        share_obs = []
        for o in obs:
            share_obs.append(list(chain(*o)))
        share_obs = np.array(share_obs)  # shape = [env_num, agent_num * obs_dim]

        for agent_id in range(self.num_agents):
            if not self.use_centralized_V:
                share_obs = np.array(list(obs[:, agent_id]))
            self.buffer[agent_id].share_obs[0] = share_obs.copy()
            self.buffer[agent_id].obs[0] = np.array(list(obs[:, agent_id])).copy()

    @torch.no_grad()
    def collect(self, step):
        values = []
        actions = []
        temp_actions_env = []
        action_log_probs = []
        rnn_states = []
        rnn_states_critic = []

        for agent_id in range(self.num_agents):
            self.trainer[agent_id].prep_rollout()
            value, action, action_log_prob, rnn_state, rnn_state_critic = self.trainer[agent_id].policy.get_actions(
                self.buffer[agent_id].share_obs[step],
                self.buffer[agent_id].obs[step],
                self.buffer[agent_id].rnn_states[step],
                self.buffer[agent_id].rnn_states_critic[step],
                self.buffer[agent_id].masks[step],
            )
            # [agents, envs, dim]
            values.append(_t2n(value))
            action = _t2n(action)
            # rearrange action
            if self.envs.action_space[agent_id].__class__.__name__ == "MultiDiscrete":
                for i in range(self.envs.action_space[agent_id].shape):
                    uc_action_env = np.eye(self.envs.action_space[agent_id].high[i] + 1)[action[:, i]]
                    if i == 0:
                        action_env = uc_action_env
                    else:
                        action_env = np.concatenate((action_env, uc_action_env), axis=1)
            elif self.envs.action_space[agent_id].__class__.__name__ == "Discrete":
                action_env = np.squeeze(np.eye(self.envs.action_space[agent_id].n)[action], 1)
            else:
                # Continuous Box or other: pass through
                action_env = action

            actions.append(action)
            temp_actions_env.append(action_env)
            action_log_probs.append(_t2n(action_log_prob))
            rnn_states.append(_t2n(rnn_state))
            rnn_states_critic.append(_t2n(rnn_state_critic))

        # [envs, agents, dim]
        actions_env = []
        for i in range(self.n_rollout_threads):
            one_hot_action_env = []
            for temp_action_env in temp_actions_env:
                one_hot_action_env.append(temp_action_env[i])
            actions_env.append(one_hot_action_env)

        values = np.array(values).transpose(1, 0, 2)
        actions = np.array(actions).transpose(1, 0, 2)
        action_log_probs = np.array(action_log_probs).transpose(1, 0, 2)
        rnn_states = np.array(rnn_states).transpose(1, 0, 2, 3)
        rnn_states_critic = np.array(rnn_states_critic).transpose(1, 0, 2, 3)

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
            ((dones == True).sum(), self.recurrent_N, self.hidden_size),
            dtype=np.float32,
        )
        masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        masks[dones == True] = np.zeros(((dones == True).sum(), 1), dtype=np.float32)

        share_obs = []
        for o in obs:
            share_obs.append(list(chain(*o)))
        share_obs = np.array(share_obs)

        for agent_id in range(self.num_agents):
            if not self.use_centralized_V:
                share_obs = np.array(list(obs[:, agent_id]))

            self.buffer[agent_id].insert(
                share_obs,
                np.array(list(obs[:, agent_id])),
                rnn_states[:, agent_id],
                rnn_states_critic[:, agent_id],
                actions[:, agent_id],
                action_log_probs[:, agent_id],
                values[:, agent_id],
                rewards[:, agent_id],
                masks[:, agent_id],
            )

    @torch.no_grad()
    def eval(self, total_num_steps):
        eval_episode_rewards = []
        eval_obs = self.eval_envs.reset()

        eval_rnn_states = np.zeros(
            (
                self.n_eval_rollout_threads,
                self.num_agents,
                self.recurrent_N,
                self.hidden_size,
            ),
            dtype=np.float32,
        )
        eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)

        for eval_step in range(self.episode_length):
            eval_temp_actions_env = []
            for agent_id in range(self.num_agents):
                self.trainer[agent_id].prep_rollout()
                eval_action, eval_rnn_state = self.trainer[agent_id].policy.act(
                    np.array(list(eval_obs[:, agent_id])),
                    eval_rnn_states[:, agent_id],
                    eval_masks[:, agent_id],
                    deterministic=True,
                )

                eval_action = eval_action.detach().cpu().numpy()
                # rearrange action
                if self.eval_envs.action_space[agent_id].__class__.__name__ == "MultiDiscrete":
                    for i in range(self.eval_envs.action_space[agent_id].shape):
                        eval_uc_action_env = np.eye(self.eval_envs.action_space[agent_id].high[i] + 1)[
                            eval_action[:, i]
                        ]
                        if i == 0:
                            eval_action_env = eval_uc_action_env
                        else:
                            eval_action_env = np.concatenate((eval_action_env, eval_uc_action_env), axis=1)
                elif self.eval_envs.action_space[agent_id].__class__.__name__ == "Discrete":
                    eval_action_env = np.squeeze(
                        np.eye(self.eval_envs.action_space[agent_id].n)[eval_action], 1
                    )
                else:
                    # Continuous Box or other: pass through
                    eval_action_env = eval_action

                eval_temp_actions_env.append(eval_action_env)
                eval_rnn_states[:, agent_id] = _t2n(eval_rnn_state)

            # [envs, agents, dim]
            eval_actions_env = []
            for i in range(self.n_eval_rollout_threads):
                eval_one_hot_action_env = []
                for eval_temp_actions_env in eval_temp_actions_env:
                    eval_one_hot_action_env.append(eval_temp_actions_env[i])
                eval_actions_env.append(eval_one_hot_action_env)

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

        eval_train_infos = []
        for agent_id in range(self.num_agents):
            # Sum over time for each env thread, then average across threads
            ep_sum = float(np.mean(np.sum(eval_episode_rewards[:, :, agent_id], axis=0)))
            eval_train_infos.append({"eval_sum_episode_rewards": ep_sum})
            print("eval sum episode rewards of agent%i: " % agent_id + str(ep_sum))

        self.log_train(eval_train_infos, total_num_steps)

    @torch.no_grad()
    def render(self):
        all_frames = []
        for episode in range(self.all_args.render_episodes):
            episode_rewards = []
            obs = self.envs.reset()
            if self.all_args.save_gifs and imageio is not None:
                image = self.envs.render("rgb_array")[0][0]
                all_frames.append(image)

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

            for step in range(self.episode_length):
                calc_start = time.time()

                temp_actions_env = []
                for agent_id in range(self.num_agents):
                    if not self.use_centralized_V:
                        share_obs = np.array(list(obs[:, agent_id]))
                    self.trainer[agent_id].prep_rollout()
                    action, rnn_state = self.trainer[agent_id].policy.act(
                        np.array(list(obs[:, agent_id])),
                        rnn_states[:, agent_id],
                        masks[:, agent_id],
                        deterministic=True,
                    )

                    action = action.detach().cpu().numpy()
                    # rearrange action
                    if self.envs.action_space[agent_id].__class__.__name__ == "MultiDiscrete":
                        for i in range(self.envs.action_space[agent_id].shape):
                            uc_action_env = np.eye(self.envs.action_space[agent_id].high[i] + 1)[action[:, i]]
                            if i == 0:
                                action_env = uc_action_env
                            else:
                                action_env = np.concatenate((action_env, uc_action_env), axis=1)
                    elif self.envs.action_space[agent_id].__class__.__name__ == "Discrete":
                        action_env = np.squeeze(np.eye(self.envs.action_space[agent_id].n)[action], 1)
                    else:
                        # Continuous Box or other: pass through
                        action_env = action

                    temp_actions_env.append(action_env)
                    rnn_states[:, agent_id] = _t2n(rnn_state)

                # [envs, agents, dim]
                actions_env = []
                for i in range(self.n_rollout_threads):
                    one_hot_action_env = []
                    for temp_action_env in temp_actions_env:
                        one_hot_action_env.append(temp_action_env[i])
                    actions_env.append(one_hot_action_env)

                # Obser reward and next obs
                obs, rewards, dones, infos = self.envs.step(actions_env)
                episode_rewards.append(rewards)

                rnn_states[dones == True] = np.zeros(
                    ((dones == True).sum(), self.recurrent_N, self.hidden_size),
                    dtype=np.float32,
                )
                masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
                masks[dones == True] = np.zeros(((dones == True).sum(), 1), dtype=np.float32)

            episode_rewards = np.array(episode_rewards)
            total_reward = np.sum(episode_rewards, axis=0)
            print("Total episode rewards for rendering:", total_reward)

            if self.all_args.save_gifs and imageio is not None:
                image = self.envs.render("rgb_array")[0][0]
                all_frames.append(image)

        if self.all_args.save_gifs and imageio is not None:
            imageio.mimsave(self.gif_dir + "/render.gif", all_frames, duration=self.all_args.ifi)
