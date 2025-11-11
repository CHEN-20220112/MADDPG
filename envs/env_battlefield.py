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
        # Import constants from the underlying env implementation for geometry/safety calculations
        try:
            from battlefield_env.env import battlefield as BF  # type: ignore
        except Exception:
            BF = None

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

        # Action improver configuration (for blue agents obstacle avoidance)
        try:
            _en = os.environ.get("BF_ACTION_IMPROVER", "1")
            self._improver_enabled = (str(_en).lower() not in ["0", "false", "no"])  # type: ignore
        except Exception:
            self._improver_enabled = True
        # next-step margin retention coefficient η in (0,1]; can be overridden by env var BF_SAFE_ETA
        try:
            self._safe_eta: float = float(os.environ.get("BF_SAFE_ETA", "0.8"))
        except Exception:
            self._safe_eta = 0.8
        self._safe_eta = float(min(1.0, max(1e-3, self._safe_eta)))
        # backup action scale (small, pointing away from nearest constraint normal); 0 means full stop when s=0
        try:
            self._bkp_scale: float = float(os.environ.get("BF_BKP_SCALE", "0.2"))
        except Exception:
            self._bkp_scale = 0.2
        # More conservative options
        try:
            self._safe_steps: int = int(os.environ.get("BF_SAFE_STEPS", "2"))  # lookahead steps for prediction
        except Exception:
            self._safe_steps = 2
        self._safe_steps = int(max(1, min(5, self._safe_steps)))
        try:
            self._safe_margin_scale: float = float(os.environ.get("BF_SAFE_MARGIN_SCALE", "1.5"))
        except Exception:
            self._safe_margin_scale = 1.5
        self._safe_margin_scale = float(max(1.0, self._safe_margin_scale))
        try:
            self._safe_smax: float = float(os.environ.get("BF_SAFE_SMAX", "0.9"))  # cap on s*
        except Exception:
            self._safe_smax = 0.9
        self._safe_smax = float(min(1.0, max(0.0, self._safe_smax)))
        try:
            _ov = os.environ.get("BF_SAFE_OTHER_VEL", "1")
            self._safe_other_vel = (str(_ov).lower() not in ["0", "false", "no"])  # predict teammates with velocity
        except Exception:
            self._safe_other_vel = True
        # Strict stop switch: if no feasible blending coefficient s exists to satisfy constraints, force full stop.
        try:
            _strict = os.environ.get("BF_IMPROVER_STRICT_STOP", "1")
            self._strict_stop = (str(_strict).lower() not in ["0", "false", "no"])  # type: ignore
        except Exception:
            self._strict_stop = True
        # cache constants used by the safety filter
        self._BF = BF
        if BF is not None:
            self._MAP_SIZE = float(getattr(BF, "MAP_SIZE", 100.0))
            self._CENTER_X = float(getattr(BF, "CENTER_X", 50.0))
            self._CENTER_Y = float(getattr(BF, "CENTER_Y", 50.0))
            self._BUILDING_RADIUS = float(getattr(BF, "BUILDING_RADIUS", 5.0))
            self._RED_RADIUS = float(getattr(BF, "RED_RADIUS", 0.5))
            self._BLUE_RADIUS = float(getattr(BF, "BLUE_RADIUS", 1.5))
            self._OBSTACLE_RADIUS = float(getattr(BF, "OBSTACLE_RADIUS", 2.5))
            self._SAFE_MARGIN = float(getattr(BF, "SAFE_MARGIN", 0.5))
            self._MAX_SPEED = float(getattr(BF, "MAX_SPEED", 10.0))
            self._DT = float(getattr(BF, "DT", 0.1))
        else:
            # Reasonable defaults matching the env
            self._MAP_SIZE = 100.0
            self._CENTER_X = 50.0
            self._CENTER_Y = 50.0
            self._BUILDING_RADIUS = 5.0
            self._RED_RADIUS = 0.5
            self._BLUE_RADIUS = 1.5
            self._OBSTACLE_RADIUS = 2.5
            self._SAFE_MARGIN = 0.5
            self._MAX_SPEED = 10.0
            self._DT = 0.1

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

    # ----------------------- Action Improver Utilities -----------------------
    def _norm(self, v: np.ndarray, eps: float = 1e-8) -> float:
        return float(np.sqrt(float(v[0]) * float(v[0]) + float(v[1]) * float(v[1])) + 0.0)

    def _unit(self, v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        n = self._norm(v)
        if n < eps:
            return np.zeros(2, dtype=np.float32)
        return (v / n).astype(np.float32)

    def _predict_collision_blue(self, name: str, u: np.ndarray) -> bool:
        """One-step predictive collision check for a blue agent under raw action u.
        Approximate next position by p + L * normalize(u), L = MAX_SPEED * DT.
        Checks collisions wrt obstacles, building, and other blue agents using the
        same safety clearances as the underlying env.
        """
        if name not in getattr(self.env, "agents", []):
            return False
        pos = np.array(self.env.positions.get(name, (self._CENTER_X, self._CENTER_Y)), dtype=np.float32)
        u_dir = self._unit(np.array(u, dtype=np.float32))
        L = self._MAX_SPEED * self._DT * float(self._safe_steps)
        p_next = pos + L * u_dir

        # Obstacles (inflate margin)
        eff_margin = self._SAFE_MARGIN * self._safe_margin_scale
        safe_dist_obs = self._OBSTACLE_RADIUS + self._BLUE_RADIUS + eff_margin
        for (ox, oy) in getattr(self.env, "obstacles", []):
            if np.linalg.norm(p_next - np.array([ox, oy], dtype=np.float32)) < safe_dist_obs:
                return True

        # Building (inflate margin)
        safe_dist_build = self._BUILDING_RADIUS + self._BLUE_RADIUS + eff_margin
        if np.linalg.norm(p_next - np.array([self._CENTER_X, self._CENTER_Y], dtype=np.float32)) < safe_dist_build:
            return True

        # Other blue agents (inflate margin and optionally predict others' motion)
        safe_dist_blue = 2 * self._BLUE_RADIUS + eff_margin
        for other in getattr(self.env, "blue_agents", []):
            if other == name or other not in getattr(self.env, "agents", []):
                continue
            op = np.array(self.env.positions.get(other, (self._CENTER_X, self._CENTER_Y)), dtype=np.float32)
            if self._safe_other_vel:
                ov = np.array(self.env.velocities.get(other, (0.0, 0.0)), dtype=np.float32)
                # cap to MAX_SPEED (already should be), then predict k-step forward
                ov_norm = np.linalg.norm(ov)
                if ov_norm > 1e-8:
                    ov_dir = ov / ov_norm
                else:
                    ov_dir = np.zeros(2, dtype=np.float32)
                op_next = op + (self._MAX_SPEED * self._DT * float(self._safe_steps)) * ov_dir
            else:
                op_next = op
            if np.linalg.norm(p_next - op_next) < safe_dist_blue:
                return True
        return False

    def _collect_halfspace_constraints(self, p: np.ndarray) -> list:
        """Build list of half-spaces a^T u <= b to retain next-step margin >= eta*current.
        We approximate Δp ≈ L * u (without normalization), so set L = MAX_SPEED*DT.
        For a circular constraint with center c and clearance radius rc, define signed distance
        phi = ||p-c|| - rc, outward normal n = (p-c)/||p-c||, then the constraint becomes
        (-n)^T u <= (1-eta)*phi / L.
        Returns list of tuples (a, b, meta) where a in R^2, b scalar, and meta carries info for backup.
        """
        L = max(1e-6, self._MAX_SPEED * self._DT)
        eta = self._safe_eta
        constraints = []

        eff_margin = self._SAFE_MARGIN * self._safe_margin_scale
        # Obstacles
        for (ox, oy) in getattr(self.env, "obstacles", []):
            c = np.array([ox, oy], dtype=np.float32)
            v = p - c
            dist = float(np.linalg.norm(v))
            if dist < 1e-6:
                continue
            n = (v / dist).astype(np.float32)
            rc = self._OBSTACLE_RADIUS + self._BLUE_RADIUS + eff_margin
            phi = dist - rc
            a = -n  # a^T u <= b
            b = (1.0 - eta) * phi / L
            constraints.append((a, float(b), ("obstacle", c, n, phi)))

        # Building
        c_build = np.array([self._CENTER_X, self._CENTER_Y], dtype=np.float32)
        v = p - c_build
        dist = float(np.linalg.norm(v))
        if dist >= 1e-6:
            n = (v / dist).astype(np.float32)
            rc = self._BUILDING_RADIUS + self._BLUE_RADIUS + eff_margin
            phi = dist - rc
            a = -n
            b = (1.0 - eta) * phi / L
            constraints.append((a, float(b), ("building", c_build, n, phi)))

        # Other blue agents (treat their centers as circular obstacles)
        for other in getattr(self.env, "blue_agents", []):
            if other not in getattr(self.env, "agents", []):
                continue
            c = np.array(self.env.positions.get(other, (self._CENTER_X, self._CENTER_Y)), dtype=np.float32)
            # Skip self (handled by caller)
            if np.allclose(c, p):
                continue
            v = p - c
            dist = float(np.linalg.norm(v))
            if dist < 1e-6:
                continue
            n = (v / dist).astype(np.float32)
            rc = 2 * self._BLUE_RADIUS + eff_margin
            phi = dist - rc
            a = -n
            b = (1.0 - eta) * phi / L
            constraints.append((a, float(b), ("blue", c, n, phi)))

        return constraints

    def _compute_backup_action(self, p: np.ndarray, constraints: list) -> np.ndarray:
        """Backup action: decelerate + move away from nearest constraint normal.
        We pick the smallest margin phi constraint and move along its outward normal.
        If no constraints, return zero vector (stop).
        """
        if not constraints:
            return np.zeros(2, dtype=np.float32)
        # find constraint with minimal phi
        best = None
        min_phi = float("inf")
        for (_a, _b, meta) in constraints:
            # meta: (kind, center, n, phi)
            phi = float(meta[3]) if len(meta) >= 4 else float("inf")
            if phi < min_phi:
                min_phi = phi
                best = meta
        if best is None:
            return np.zeros(2, dtype=np.float32)
        n = np.array(best[2], dtype=np.float32)
        scale = float(max(0.0, self._bkp_scale))
        return (scale * n).astype(np.float32)

    def _apply_action_improver(self, act_dict: Dict[str, np.ndarray]) -> None:
        # Only filter blue agents that are active and have an action provided
        active_set = set(getattr(self.env, "agents", self.agent_names))
        for name in list(act_dict.keys()):
            if (not name.startswith("blue")) or (name not in active_set):
                continue
            u_raw = np.array(act_dict[name], dtype=np.float32)
            # Predictive collision check; if safe, keep raw action
            if not self._predict_collision_blue(name, u_raw):
                continue
            # record this intervention
            try:
                self._intervened_this_step.add(name)
            except Exception:
                self._intervened_this_step = set([name])

            # Build constraints at current position
            p = np.array(self.env.positions.get(name, (self._CENTER_X, self._CENTER_Y)), dtype=np.float32)
            constraints = self._collect_halfspace_constraints(p)
            u_bkp = self._compute_backup_action(p, constraints)

            # 1D blending: u(s) = s u_raw + (1 - s) u_bkp, s in [0,1]
            # For each constraint a^T u <= b, derive bounds on s and intersect
            s_low = 0.0
            s_high = 1.0
            a_raw = None
            a_bkp = None
            infeasible = False  # track whether constraints render blending impossible
            for (a, b, _meta) in constraints:
                a = np.array(a, dtype=np.float32)
                num = float(b - float(a.dot(u_bkp)))
                den = float(a.dot(u_raw - u_bkp))
                if abs(den) < 1e-8:
                    # No leverage on this constraint; require a^T u_bkp <= b
                    if float(a.dot(u_bkp)) <= b + 1e-9:
                        # Always satisfied; no effect
                        continue
                    else:
                        # Infeasible with this parameterization -> mark infeasible (will stop if strict)
                        s_high = 0.0
                        infeasible = True
                        break
                s_bound = num / den
                if den > 0:
                    # s <= s_bound
                    s_high = min(s_high, s_bound)
                else:
                    # s >= s_bound
                    s_low = max(s_low, s_bound)
                if s_low > s_high:
                    infeasible = True
                    break

            # Intersect with [0,1]
            s_low = max(0.0, s_low)
            s_high = min(self._safe_smax, s_high)
            if s_low > s_high:
                s_star = 0.0
                infeasible = True
            else:
                # pick the largest feasible s to stay as close to raw as possible
                s_star = s_high
            s_star = float(np.clip(s_star, 0.0, 1.0))

            u_safe = (s_star * u_raw + (1.0 - s_star) * u_bkp).astype(np.float32)
            # Strict stop conditions:
            # 1) infeasible constraint set and strict mode enabled
            # 2) resulting blended action still predicts collision
            # 3) extremely small magnitude (already near stop)
            if self._strict_stop and infeasible:
                u_safe = np.zeros(2, dtype=np.float32)
            else:
                # secondary safety check; if blended action still unsafe, force stop
                try:
                    if self._predict_collision_blue(name, u_safe):
                        u_safe = np.zeros(2, dtype=np.float32)
                except Exception:
                    pass
                if self._norm(u_safe) < 1e-6:
                    u_safe = np.zeros(2, dtype=np.float32)
            # clip back to [-1, 1]
            u_safe = np.clip(u_safe, -1.0, 1.0).astype(np.float32)
            act_dict[name] = u_safe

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

        # --- Action improver for blue agents (obstacle/vehicle avoidance via 1D blending) ---
        if self._improver_enabled and act_dict:
            try:
                # reset set tracking which agents were intervened this step
                self._intervened_this_step = set()
                self._apply_action_improver(act_dict)
            except Exception:
                # Fail-open: if safety filter errors, fallback to raw actions
                pass

        obs, rewards, terminations, truncations, infos = self.env.step(act_dict)

        # annotate infos with action improver interventions
        try:
            if hasattr(self, "_intervened_this_step") and isinstance(self._intervened_this_step, set):
                for name in list(self._intervened_this_step):
                    d = infos.get(name, {})
                    d["action_improver"] = 1
                    infos[name] = d
        except Exception:
            pass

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
