#!/usr/bin/env python
import os
import sys
import argparse
import numpy as np
import torch
from pathlib import Path
from typing import Optional

# Ensure repo root on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.append(REPO_ROOT)

from config import get_config
from envs.env_wrappers import DummyVecEnv
from envs.env_battlefield import BattlefieldParallelEnv


def make_render_env(render_mode: str = "human"):
    def get_env_fn(rank):
        def init_env():
            # Enable human rendering at creation time for PettingZoo envs
            return BattlefieldParallelEnv(render_mode=render_mode)
        return init_env
    return DummyVecEnv([get_env_fn(0)])


def parse_args(argv):
    parser = get_config()
    # Defaults suitable for rendering only
    parser.set_defaults(env_name="battlefield",
                        scenario_name="battlefield_v0",
                        use_render=True,
                        n_render_rollout_threads=1,
                        n_rollout_threads=1,
                        episode_length=200,
                        save_gifs=False)
    parser.add_argument("--load_checkpoint", type=str, required=True,
                        help="Path to models directory (containing actor_agent{i}_*.pt), or a specific checkpoint tag path")
    parser.add_argument("--ep", type=str, default=None,
                        help="Optional episode tag like 02810 (loads *_ep02810.pt). If omitted, load latest actor_agent{i}.pt")
    parser.add_argument("--episodes", type=int, default=3,
                        help="Number of episodes to render")
    args = parser.parse_known_args(argv)[0]
    return args


def _find_ep_tag(model_dir: str, ep_hint: Optional[str]) -> Optional[str]:
    if ep_hint is None:
        return None
    ep_hint = str(ep_hint)
    if ep_hint.startswith("ep"):  # e.g., ep02810
        return ep_hint
    # accept numeric like 2810 -> ep02810 (pad to 5)
    digits = ''.join(ch for ch in ep_hint if ch.isdigit())
    if digits:
        return f"ep{int(digits):05d}"
    return None


def _load_tagged_checkpoints(runner, model_dir: str, ep_tag: Optional[str]):
    """Load actor/critic for each agent from tagged files if ep_tag provided,
    else rely on Runner's own restore() using latest actor_agent{i}.pt files.
    """
    if ep_tag is None:
        # Use latest per-agent checkpoints if available
        model_path = Path(model_dir)
        for agent_id in range(runner.num_agents):
            actor_latest = model_path / f"actor_agent{agent_id}.pt"
            critic_latest = model_path / f"critic_agent{agent_id}.pt"
            if actor_latest.exists():
                state = torch.load(actor_latest, map_location="cpu")
                runner.policy[agent_id].actor.load_state_dict(state)
            if critic_latest.exists():
                try:
                    state = torch.load(critic_latest, map_location="cpu")
                    runner.policy[agent_id].critic.load_state_dict(state)
                except Exception:
                    pass
        return

    # Load explicit episode tag
    model_path = Path(model_dir)
    for agent_id in range(runner.num_agents):
        actor_tag = model_path / f"actor_agent{agent_id}_{ep_tag}.pt"
        critic_tag = model_path / f"critic_agent{agent_id}_{ep_tag}.pt"
        if not actor_tag.exists():
            raise FileNotFoundError(f"Missing checkpoint: {actor_tag}")
        actor_state = torch.load(actor_tag, map_location="cpu")
        runner.policy[agent_id].actor.load_state_dict(actor_state)
        if critic_tag.exists():
            try:
                critic_state = torch.load(critic_tag, map_location="cpu")
                runner.policy[agent_id].critic.load_state_dict(critic_state)
            except Exception:
                pass


def main(argv=None):
    all_args = parse_args(sys.argv[1:] if argv is None else argv)

    # Minimal run dir for logs (no training)
    run_dir = Path(REPO_ROOT) / "results" / all_args.env_name / all_args.scenario_name / all_args.algorithm_name / (all_args.experiment_name or "render")
    run_dir.mkdir(parents=True, exist_ok=True)

    # Device
    if all_args.cuda and torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    # Seed
    np.random.seed(all_args.seed)
    torch.manual_seed(all_args.seed)

    # Build envs
    # If saving gifs/videos we need the env to return images (rgb_array) instead of human IA rendering.
    # Use rgb_array when --save_gifs is set to ensure runner.envs.render("rgb_array") returns frames.
    render_mode = "rgb_array" if all_args.save_gifs else "human"
    envs = make_render_env(render_mode=render_mode)

    # Build runner (separated if not sharing policy)
    from runner.separated.env_runner import EnvRunner as SepRunner
    config = {
        "all_args": all_args,
        "envs": envs,
        "eval_envs": None,
        "num_agents": getattr(envs.envs[0], "num_agent", len(getattr(envs.envs[0], "agent_names", []))),
        "device": device,
        "run_dir": run_dir,
    }
    # Avoid auto-restore inside runner; we'll load our target tag below
    all_args.model_dir = None
    runner = SepRunner(config)

    # Load checkpoints
    load_path = all_args.load_checkpoint
    ep_tag = _find_ep_tag(load_path, all_args.ep)
    model_dir = load_path
    # If user provided a full path containing ep tag component, strip to directory and parse tag
    if Path(load_path).is_file():
        # Not typical for this repo; expect directory. But try to derive parent and tag
        model_dir = str(Path(load_path).parent)
    else:
        # If hint like .../models and filename not given
        if ep_tag is None:
            # Try to detect tag from provided path suffix (e.g., endswith "ep02810")
            base = Path(load_path).name
            tag = _find_ep_tag("", base)
            if tag:
                ep_tag = tag
                model_dir = str(Path(load_path).parent)
    _load_tagged_checkpoints(runner, model_dir=model_dir, ep_tag=ep_tag)

    # Render episodes
    all_args.render_episodes = int(getattr(all_args, "render_episodes", 3)) if hasattr(all_args, "render_episodes") else 3
    runner.render()

    envs.close()


if __name__ == "__main__":
    main()
