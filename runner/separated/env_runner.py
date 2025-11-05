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
        # --- Real-episode stats & window diagnostics ---
        # Per-env accumulator of blue-team returns within the current real episode
        from typing import List
        import numpy as _np
        self._ep_blue_return_acc = _np.zeros((self.n_rollout_threads,), dtype=_np.float64)
        # Completed real-episode blue returns collected since last log
        self._ep_blue_returns_since_log: List[float] = []
        # Window diagnostics: count non-zero blue rewards and total blue reward entries
        self._win_blue_nz = 0
        self._win_blue_total = 0
        # Approx event counters per window
        self._win_capture_steps = 0  # heuristic: #blue rewards >= 9 in steps across threads
        self._win_breach_events = 0  # from infos['red_breach_events']
        # Cache blue indices once
        try:
            agent_names = getattr(self.envs.envs[0], "agent_names", None)
            if agent_names:
                self._blue_idx = [i for i, n in enumerate(agent_names) if str(n).startswith("blue")]
            else:
                self._blue_idx = []
        except Exception:
            self._blue_idx = []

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

                    # Breach events from infos (duplicated per agent; read once per env)
                    try:
                        # infos is np.array of length E; each element is List[dict] per agent
                        for i in range(len(infos)):
                            info_list = infos[i]
                            if isinstance(info_list, (list, tuple)) and len(info_list) > 0:
                                ev = int(info_list[0].get("red_breach_events", 0)) if isinstance(info_list[0], dict) else 0
                                self._win_breach_events += ev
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

            # post process
            total_num_steps = (episode + 1) * self.episode_length * self.n_rollout_threads

            # save model
            if episode % self.save_interval == 0 or episode == episodes - 1:
                # save snapshot with episode tag for persistent checkpoints
                self.save(tag=episode)

            # log information
            if episode % self.log_interval == 0:
                end = time.time()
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
                        # Log sum of episode rewards (sum over time, then average over env threads)
                        # buffer.rewards shape: [T, E, 1]
                        ep_sum = float(np.mean(np.sum(self.buffer[agent_id].rewards, axis=0)))
                        train_infos[agent_id].update({"sum_episode_rewards": ep_sum})
                self.log_train(train_infos, total_num_steps)

                # Team-specific logging for battlefield: print and record blue team episode reward sums
                try:
                    agent_names = getattr(self.envs.envs[0], "agent_names", None)
                    if agent_names:
                        blue_idx = [i for i, n in enumerate(agent_names) if str(n).startswith("blue")]
                        if len(blue_idx) > 0:
                            blue_values = []
                            for i in blue_idx:
                                # Sum over time axis, then average across env threads -> episode reward sum per env, averaged
                                # self.buffer[i].rewards shape: [T, E, 1]
                                per_env_sum = np.sum(self.buffer[i].rewards, axis=0)  # [E, 1]
                                blue_values.append(float(np.mean(per_env_sum)))
                            blue_sum = float(np.mean(blue_values))
                            print("blue episode reward sum: {}".format(blue_sum))
                            # TensorBoard scalar
                            try:
                                self.writter.add_scalar("blue/episode_reward_sum", blue_sum, total_num_steps)
                            except Exception:
                                pass
                            # In-memory history for line plot
                            self._blue_ep_index.append(int(episode))
                            self._blue_avg_history.append(float(blue_sum))
                            # Incrementally export the curve so it exists even if interrupted
                            try:
                                self._export_blue_curve()
                            except Exception:
                                pass
                    # --- Real-episode stats (true episode segmentation) ---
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
                        # clear buffer for next log window
                        self._ep_blue_returns_since_log.clear()

                    # --- Window diagnostics: non-zero ratio & event counts ---
                    nz_ratio = (self._win_blue_nz / self._win_blue_total) if self._win_blue_total > 0 else 0.0
                    print(
                        "window blue nonzero-reward ratio: {:.3%}  capture_steps≈{}  breach_events={}".format(
                            nz_ratio, int(self._win_capture_steps), int(self._win_breach_events)
                        )
                    )
                    try:
                        self.writter.add_scalar("blue/window_nonzero_ratio", nz_ratio, total_num_steps)
                        self.writter.add_scalar("events/window_capture_steps", int(self._win_capture_steps), total_num_steps)
                        self.writter.add_scalar("events/window_breach_events", int(self._win_breach_events), total_num_steps)
                    except Exception:
                        pass
                    # reset window counters
                    self._win_blue_nz = 0
                    self._win_blue_total = 0
                    self._win_capture_steps = 0
                    self._win_breach_events = 0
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
