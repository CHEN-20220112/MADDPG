"""
BattlefieldEnv wrapper to adapt a PettingZoo ParallelEnv (battlefield_env-1) to this project's
expected vectorized multi-agent environment interface.

Contract expected by DummyVecEnv and runners:
- Properties:
  - num_agent: int
  - action_space: List[gym.spaces.Space] length=num_agent
  - observation_space: List[gym.spaces.Space] length=num_agent
  - share_observation_space: List[gym.spaces.Space] length=num_agent (each has shape=(num_agent*obs_dim,))
- Methods:
  - reset() -> np.ndarray [num_agent, obs_dim]
  - step(actions: np.ndarray[num_agent, act_dim]) -> (obs, rews, dones, infos)
    where obs: [num_agent, obs_dim], rews: [num_agent, 1], dones: [num_agent], infos: List[dict]
  - seed(seed)

Notes:
- The underlying env lives in folder "battlefield_env-1/battlefield_env" (not an installed package).
  We append that directory to sys.path for import at runtime.
"""

import os
import sys
import numpy as np
from typing import List, Optional, Dict

try:
    from gym import spaces
except Exception:  # gym may not be preinstalled
    from gymnasium import spaces  # type: ignore


class BattlefieldParallelEnv(object):
    def __init__(self, render_mode: Optional[str] = None, enable_respawn: bool = True):
        # Ensure we can import the local PettingZoo env
        repo_root = os.path.abspath(os.path.join(os.getcwd(), "."))
        bf_pkg_root = os.path.join(repo_root, "battlefield_env-1")
        if bf_pkg_root not in sys.path:
            sys.path.append(bf_pkg_root)

        # Lazy import after sys.path update
        from battlefield_env.battlefield_v0 import env as battlefield_env  # type: ignore

        self._render_mode = render_mode
        self._seed = None
        # 训练场景默认启用重生；如需关闭，可在实例化时传入 enable_respawn=False
        try:
            # 允许通过环境变量覆盖（"0"/"false" 视为 False）
            env_flag = os.environ.get("BF_ENABLE_RESPAWN", None)
            if env_flag is not None:
                enable_respawn = (str(env_flag).lower() not in ["0", "false", "no"])  # type: ignore
        except Exception:
            pass
        self.env = battlefield_env(render_mode=render_mode, enable_respawn=bool(enable_respawn))

        # Initialize to get spaces and agent ordering
        init_obs, _ = self.env.reset()
        # Fixed agent order to keep consistency across steps
        self.agent_names: List[str] = list(self.env.possible_agents)
        self.num_agent = len(self.agent_names)

        # Infer dims from one observation and action spaces
        example_agent = self.agent_names[0]
        obs_dim = int(np.array(init_obs[example_agent]).shape[0])
        act_space = self.env.action_space(example_agent)
        if hasattr(act_space, "shape"):
            act_dim = int(np.prod(act_space.shape))
        else:
            raise RuntimeError("Unsupported action space in battlefield env.")

        self.signal_obs_dim = obs_dim
        self.signal_action_dim = act_dim
        self.discrete_action_input = False  # continuous actions
        self.movable = True

        # Configure per-agent spaces compatible with this repo
        self.action_space = [
            spaces.Box(low=-1.0, high=1.0, shape=(self.signal_action_dim,), dtype=np.float32)
            for _ in range(self.num_agent)
        ]
        self.observation_space = [
            spaces.Box(low=-np.inf, high=+np.inf, shape=(self.signal_obs_dim,), dtype=np.float32)
            for _ in range(self.num_agent)
        ]
        share_obs_dim = self.signal_obs_dim * self.num_agent
        self.share_observation_space = [
            spaces.Box(low=-np.inf, high=+np.inf, shape=(share_obs_dim,), dtype=np.float32)
            for _ in range(self.num_agent)
        ]

    def _dict_to_ordered_array(self, obs_dict: Dict[str, np.ndarray]) -> np.ndarray:
        out = []
        for name in self.agent_names:
            if name in obs_dict:
                val = np.asarray(obs_dict[name], dtype=np.float32)
            else:
                val = np.zeros((self.signal_obs_dim,), dtype=np.float32)
            out.append(val)
        return np.stack(out, axis=0)

    def _rewards_to_array(self, rew_dict: Dict[str, float]) -> np.ndarray:
        out = []
        for name in self.agent_names:
            r = float(rew_dict.get(name, 0.0))
            out.append([r])
        return np.asarray(out, dtype=np.float32)

    def _dones_to_array(self, terminations: Dict[str, bool], truncations: Dict[str, bool]) -> np.ndarray:
        out = []
        active = set(terminations.keys()) | set(truncations.keys())
        for name in self.agent_names:
            if name in active:
                done = bool(terminations.get(name, False) or truncations.get(name, False))
            else:
                # Agent not present in this step's outputs -> already terminated earlier
                done = True
            out.append(done)
        return np.asarray(out, dtype=bool)

    def step(self, actions: np.ndarray):
        # actions: [num_agent, act_dim]
        if actions is None:
            # No-op dict
            act_dict = {}
        else:
            actions = np.asarray(actions)
            act_dict = {}
            # Only pass actions for currently active agents
            active_set = set(getattr(self.env, "agents", self.agent_names))
            for idx, name in enumerate(self.agent_names):
                if name in active_set:
                    a = actions[idx]
                    # clip to env's Box range [-1, 1]
                    a = np.clip(a, -1.0, 1.0).astype(np.float32)
                    act_dict[name] = a

        obs, rewards, terminations, truncations, infos = self.env.step(act_dict)

        obs_arr = self._dict_to_ordered_array(obs)
        rews_arr = self._rewards_to_array(rewards)
        dones_arr = self._dones_to_array(terminations, truncations)

        # Convert infos dict-of-dict to list per-agent
        infos_list = []
        for name in self.agent_names:
            infos_list.append(infos.get(name, {}))

        return obs_arr, rews_arr, dones_arr, infos_list

    def reset(self):
        if self._seed is not None:
            obs, _ = self.env.reset(seed=int(self._seed))
        else:
            obs, _ = self.env.reset()
        obs_arr = self._dict_to_ordered_array(obs)
        return obs_arr

    def close(self):
        try:
            self.env.close()
        except Exception:
            pass

    def render(self, mode: str = "rgb_array"):
        # Defer to underlying env's renderer
        try:
            return self.env.render()
        except Exception:
            return None

    def seed(self, seed):
        # PettingZoo's ParallelEnv seeds via reset(seed=...)
        self._seed = int(seed) if seed is not None else None
