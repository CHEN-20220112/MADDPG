import os
import sys
import time
import numpy as np

# Ensure local package paths
ROOT = os.path.abspath(os.path.join(os.getcwd(), "."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

# Enable CBF-QP via env var
os.environ['BF_ENABLE_CBF_QP'] = '1'
# Make sure improver is disabled when using CBF-QP
os.environ['BF_ACTION_IMPROVER'] = '0'

from envs.env_battlefield import BattlefieldParallelEnv

NUM_EPISODES = 100
MAX_EPISODE_STEPS = 500

def run_episodes(num_episodes=NUM_EPISODES):
    env = BattlefieldParallelEnv(render_mode=None, enable_respawn=True)
    num_agents = env.num_agent
    act_dim = env.signal_action_dim

    interventions_total = 0
    episodes_with_intervention = 0
    episode_lengths = []
    collisions = 0
    start = time.time()

    for ep in range(num_episodes):
        obs = env.reset()
        done_flags = np.zeros(num_agents, dtype=bool)
        ep_intervened = False
        for t in range(MAX_EPISODE_STEPS):
            # Random continuous actions in [-1,1]
            acts = np.random.uniform(-1.0, 1.0, size=(num_agents, act_dim)).astype(np.float32)
            obs, rews, dones, infos = env.step(acts)
            # infos is list per agent
            step_interventions = 0
            for info in infos:
                if isinstance(info, dict) and info.get('cbf_qp', 0) == 1:
                    step_interventions += 1
            if step_interventions > 0:
                interventions_total += step_interventions
                ep_intervened = True
            if np.any(dones):
                # count as collision/termination
                collisions += int(np.any(dones))
                episode_lengths.append(t+1)
                break
            # continue
        else:
            # didn't break -> reached max steps
            episode_lengths.append(MAX_EPISODE_STEPS)
        if ep_intervened:
            episodes_with_intervention += 1
        if (ep+1) % 10 == 0:
            print(f"Completed {ep+1}/{num_episodes} episodes")
    elapsed = time.time() - start
    env.close()
    print("\n=== SUMMARY ===")
    print(f"Episodes: {num_episodes}")
    print(f"Total interventions (sum over steps/agents): {interventions_total}")
    print(f"Episodes with >=1 intervention: {episodes_with_intervention}")
    print(f"Avg episode length: {np.mean(episode_lengths):.2f}")
    print(f"Collisions/terminations observed: {collisions}")
    print(f"Elapsed wall time: {elapsed:.2f}s")

if __name__ == '__main__':
    run_episodes()
