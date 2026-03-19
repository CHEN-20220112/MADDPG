import argparse
import os
import time

import numpy as np


def one_hot_discrete(n, idx):
    x = np.zeros(n, dtype=np.float32)
    x[int(idx)] = 1.0
    return x


def sample_discrete_action(action_space, rng):
    # MPE default: spaces.Discrete(world.dim_p*2+1) with discrete_action_input=False
    # MultiAgentEnv._set_action expects either an int (when discrete_action_input=True)
    # or a 1-hot vector (when discrete_action_input=False). In this codebase it's False.
    try:
        import gym
        from gym import spaces
    except Exception:
        spaces = None

    if spaces is not None and isinstance(action_space, spaces.Discrete):
        idx = rng.randint(0, action_space.n)
        return one_hot_discrete(action_space.n, idx)

    # Fallback: try .sample()
    a = action_space.sample()
    a = np.asarray(a)
    if a.ndim == 0:
        return int(a)
    return a


def make_mpe_env(scenario_name, benchmark=False):
    from multiagent.environment import MultiAgentEnv
    import multiagent.scenarios as scenarios

    scenario = scenarios.load(scenario_name + ".py").Scenario()
    world = scenario.make_world()
    removal_cb = getattr(scenario, "process_removals", None)
    if benchmark:
        env = MultiAgentEnv(world, scenario.reset_world, scenario.reward, scenario.observation,
                            scenario.benchmark_data, scenario.done, removal_callback=removal_cb)
    else:
        env = MultiAgentEnv(world, scenario.reset_world, scenario.reward, scenario.observation,
                            None, scenario.done, removal_callback=removal_cb)
    return env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", type=str, default="simple_tag")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--render", action="store_true", default=True)
    args = parser.parse_args()

    rng = np.random.RandomState(args.seed)

    env = make_mpe_env(args.scenario)

    obs_n = env.reset()
    print("env.n={}, scenario={}".format(env.n, args.scenario))
    print("obs shapes:", [np.asarray(o).shape for o in obs_n])

    dt = 1.0 / max(args.fps, 1e-6)

    for ep in range(args.episodes):
        obs_n = env.reset()
        ep_rew = None

        for t in range(args.max_steps):
            action_n = [sample_discrete_action(env.action_space[i], rng) for i in range(env.n)]
            obs_n, rew_n, done_n, info_n = env.step(action_n)
            rew_arr = np.asarray(rew_n, dtype=np.float32)
            if ep_rew is None or len(ep_rew) != len(rew_arr):
                ep_rew = np.zeros(len(rew_arr), dtype=np.float32)
            ep_rew += rew_arr

            # Print a compact per-step debug line
            done_any = any(done_n)
            info_sample = None
            try:
                info_sample = info_n.get("n", [None])[0]
            except Exception:
                info_sample = None
            print(
                "ep={} t={} rew(sum)={:.3f} done_any={} rew_n={} info0={}".format(
                    ep,
                    t,
                    float(np.sum(rew_n)),
                    done_any,
                    [round(float(r), 3) for r in rew_n],
                    info_sample,
                )
            )

            if args.render:
                try:
                    env.render(mode="human")
                except TypeError:
                    env.render()
                time.sleep(dt)

            if done_any:
                break

        if ep_rew is None:
            print("EP {} total_rew_n: []".format(ep))
        else:
            print("EP {} total_rew_n: {}".format(ep, [round(float(x), 3) for x in ep_rew]))

    try:
        env.render(close=True)
    except Exception:
        pass


if __name__ == "__main__":
    # Suppress MPE interactive prompt if present
    os.environ.setdefault("SUPPRESS_MA_PROMPT", "1")
    main()
