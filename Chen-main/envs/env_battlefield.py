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
    import cvxpy as cp  # CBF-QP solver backend (OSQP/SCS)
    _HAS_CVXPY = True
except Exception:
    _HAS_CVXPY = False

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

        # ------------------------------------------------------------------
        # Safety filter configuration
        # 1) Original 1D blending action improver (heuristic halfspace method)
        # 2) New CBF-QP filter (convex QP enforcing discrete-time CBF constraints)
        # If CBF-QP is enabled we automatically disable the improver.
        # ------------------------------------------------------------------
        try:
            _en = os.environ.get("BF_ACTION_IMPROVER", "1")
            self._improver_enabled = (str(_en).lower() not in ["0", "false", "no"])  # type: ignore
        except Exception:
            self._improver_enabled = True
        try:
            _cbf_en = os.environ.get("BF_ENABLE_CBF_QP", "0")
            self._cbf_qp_enabled = (str(_cbf_en).lower() not in ["0", "false", "no"])  # type: ignore
        except Exception:
            self._cbf_qp_enabled = False
        # If CBF-QP is enabled, turn off the improver to avoid double filtering
        if self._cbf_qp_enabled:
            self._improver_enabled = False
        # If cvxpy is unavailable, force-disable CBF-QP
        if self._cbf_qp_enabled and not _HAS_CVXPY:
            self._cbf_qp_enabled = False
            # fall back to improver if it was not explicitly disabled
            # (respect BF_ACTION_IMPROVER if user set it)
            # no exception raised to keep training running
        # CBF parameters (alpha gain and safety margin inflation)
        try:
            self._cbf_alpha = float(os.environ.get("BF_CBF_ALPHA", "1.0"))
        except Exception:
            self._cbf_alpha = 1.0
        try:
            self._cbf_margin_scale = float(os.environ.get("BF_CBF_MARGIN_SCALE", "1.0"))
        except Exception:
            self._cbf_margin_scale = 1.0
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

        # --- CBF-QP safety filter (replaces improver when enabled) ---
        if self._cbf_qp_enabled and act_dict:
            try:
                self._cbf_intervened_this_step = set()
                self._apply_cbf_qp_filter(act_dict)
            except Exception:
                # Fail-open: keep raw actions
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
        # annotate infos with cbf_qp interventions
        try:
            if hasattr(self, "_cbf_intervened_this_step") and isinstance(self._cbf_intervened_this_step, set):
                for name in list(self._cbf_intervened_this_step):
                    d = infos.get(name, {})
                    d["cbf_qp"] = 1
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
            # pass the render mode through so the underlying env can return rgb_array frames
            return self.env.render(mode=mode)
        except Exception:
            return None

    def seed(self, seed):
        # PettingZoo's ParallelEnv seeds via reset(seed=...)
        self._seed = int(seed) if seed is not None else None

    # ===================== CBF-QP Safety Filter =====================
    def _apply_cbf_qp_filter(self, act_dict: Dict[str, np.ndarray]) -> None:
        """Apply a per-agent convex CBF-QP to adjust planar velocity actions for blue agents.
        Model: Single Integrator p_dot = u (u in R^2 assumed: first two action dims).
        Barrier: h(p) = ||p - c||^2 - R_safe^2 for each circular region (obstacle/building/other agents).
        Constraint: dh/dt + alpha * h >= 0 => (2(p-c))^T u + alpha * (||p-c||^2 - R_safe^2) >= 0.
        We solve min ||u - u_raw||^2 s.t. constraints & |u_i| <= 1.
        If QP infeasible or fails, keep u_raw; if still predicted unsafe (inside any inflated radius) output zero.
        """
        alpha = float(self._cbf_alpha)
        eff_margin = self._SAFE_MARGIN * self._cbf_margin_scale
        active_set = set(getattr(self.env, "agents", self.agent_names))
        for name in list(act_dict.keys()):
            if (not name.startswith("blue")) or (name not in active_set):
                continue
            u_raw_full = np.array(act_dict[name], dtype=np.float32)
            if u_raw_full.size < 2:
                continue  # need at least 2 dims
            u_raw = u_raw_full[:2].astype(np.float32)
            # Current position
            p = np.array(self.env.positions.get(name, (self._CENTER_X, self._CENTER_Y)), dtype=np.float32)
            # Build constraint matrices
            A_rows = []
            b_rows = []
            # Obstacles
            for (ox, oy) in getattr(self.env, "obstacles", []):
                c = np.array([ox, oy], dtype=np.float32)
                v = p - c
                dist = float(np.linalg.norm(v))
                if dist < 1e-8:
                    continue
                R_safe = self._OBSTACLE_RADIUS + self._BLUE_RADIUS + eff_margin
                h = dist*dist - R_safe*R_safe
                dh_dx = 2.0 * v  # gradient
                A_rows.append(dh_dx.reshape(1, 2))
                b_rows.append(-alpha * h)  # convert to A u >= -alpha h
            # Building
            c_build = np.array([self._CENTER_X, self._CENTER_Y], dtype=np.float32)
            v = p - c_build
            dist = float(np.linalg.norm(v))
            if dist >= 1e-8:
                R_safe = self._BUILDING_RADIUS + self._BLUE_RADIUS + eff_margin
                h = dist*dist - R_safe*R_safe
                dh_dx = 2.0 * v
                A_rows.append(dh_dx.reshape(1, 2))
                b_rows.append(-alpha * h)
            # Other blue agents
            for other in getattr(self.env, "blue_agents", []):
                if other == name or other not in active_set:
                    continue
                c_o = np.array(self.env.positions.get(other, (self._CENTER_X, self._CENTER_Y)), dtype=np.float32)
                v = p - c_o
                dist = float(np.linalg.norm(v))
                if dist < 1e-8:
                    continue
                R_safe = 2.0 * self._BLUE_RADIUS + eff_margin
                h = dist*dist - R_safe*R_safe
                dh_dx = 2.0 * v
                A_rows.append(dh_dx.reshape(1, 2))
                b_rows.append(-alpha * h)
            if not A_rows:
                # No constraints: keep raw
                continue
            A = np.vstack(A_rows)  # shape (m,2)
            b = np.array(b_rows, dtype=np.float32).reshape(-1, 1)
            # We linearize the mapping from action->executed velocity by optimizing in
            # executed-velocity space v = executed velocity = normalize(u_action) * MAX_SPEED.
            # Construct reference executed velocity v_ref from u_raw. If u_raw is near zero,
            # v_ref is zero (stop).
            # QP variable v in R^2 (units: map velocity), objective minimize ||v - v_ref||^2.
            v = cp.Variable((2, 1))
            # build v_ref (numpy) for objective
            u_norm = np.linalg.norm(u_raw)
            if u_norm < 1e-8:
                v_ref_np = np.zeros((2, 1), dtype=np.float32)
            else:
                v_ref_np = (u_raw / float(max(u_norm, 1e-12)) * float(self._MAX_SPEED)).reshape(2, 1)
            v_ref = v_ref_np
            objective = cp.Minimize(cp.sum_squares(v - v_ref))
            # Constraints: A_rows (dh/dx) already represent 2*(p-c), so dh/dt = dh/dx^T v
            constraints = [A @ v + b >= 0,
                           cp.abs(v[0, 0]) <= float(self._MAX_SPEED),
                           cp.abs(v[1, 0]) <= float(self._MAX_SPEED)]
            prob = cp.Problem(objective, constraints)
            # Attempt to solve via cvxpy only if appropriate solvers are available.
            use_cvxpy = False
            try:
                import importlib
                has_scs = importlib.util.find_spec("scs") is not None
                has_osqp = importlib.util.find_spec("osqp") is not None
            except Exception:
                has_scs = False
                has_osqp = False

            if _HAS_CVXPY and (has_scs or has_osqp):
                use_cvxpy = True

            if use_cvxpy:
                try:
                    # Prefer SCS (more broadly available) else OSQP
                    if has_scs:
                        prob.solve(solver=cp.SCS)
                    else:
                        prob.solve(solver=cp.OSQP)
                except Exception:
                    # fall back to projection method below
                    use_cvxpy = False

            if not use_cvxpy:
                # Fallback: iterative projection of v_ref onto half-space intersection in velocity space
                v_proj = np.clip(v_ref.flatten(), -float(self._MAX_SPEED), float(self._MAX_SPEED)).astype(np.float32)
                A_mat = A if 'A' in locals() else None
                b_vec = b.flatten() if 'b' in locals() else None
                if A_mat is None or b_vec is None:
                    v_safe = v_ref.flatten().astype(np.float32)
                else:
                    max_iters = 40
                    tol = 1e-6
                    for _it in range(max_iters):
                        violated = False
                        for row_idx in range(A_mat.shape[0]):
                            arow = A_mat[row_idx, :].astype(np.float32)
                            brow = float(b_vec[row_idx])
                            val = arow.dot(v_proj) + brow
                            if val < -tol:
                                denom = arow.dot(arow) + 1e-12
                                delta = (-val) / denom
                                v_proj = v_proj + delta * arow
                                violated = True
                        # clip to box [-MAX_SPEED, MAX_SPEED]
                        v_proj = np.clip(v_proj, -float(self._MAX_SPEED), float(self._MAX_SPEED))
                        if not violated:
                            break
                    v_safe = v_proj.astype(np.float32)
            v_safe = None
            if prob.status == 'optimal' and v.value is not None:
                v_safe = np.array(v.value).reshape(-1)
            else:
                # fallback to reference velocity
                v_safe = v_ref.flatten().astype(np.float32)
            # Secondary check: if inside any safe radius for predicted next position using v_safe, optionally stop
            unsafe = False
            L = self._DT  # we'll use v_safe directly as delta per second scaled by DT when appropriate
            # compute next position p_next = p + v_safe * DT
            p_next = p + v_safe * float(self._DT)
            # Obstacles
            for (ox, oy) in getattr(self.env, "obstacles", []):
                c = np.array([ox, oy], dtype=np.float32)
                dist = np.linalg.norm(p_next - c)
                R_safe = self._OBSTACLE_RADIUS + self._BLUE_RADIUS + eff_margin
                if dist < R_safe:
                    unsafe = True
                    break
            # Building
            if not unsafe:
                dist_build = np.linalg.norm(p_next - c_build)
                R_safe_build = self._BUILDING_RADIUS + self._BLUE_RADIUS + eff_margin
                if dist_build < R_safe_build:
                    unsafe = True
            # Other agents
            if not unsafe:
                for other in getattr(self.env, "blue_agents", []):
                    if other == name or other not in active_set:
                        continue
                    c_o = np.array(self.env.positions.get(other, (self._CENTER_X, self._CENTER_Y)), dtype=np.float32)
                    dist_o = np.linalg.norm(p_next - c_o)
                    R_safe_o = 2.0 * self._BLUE_RADIUS + eff_margin
                    if dist_o < R_safe_o:
                        unsafe = True
                        break
            if unsafe:
                # emergency stop
                v_safe = np.zeros(2, dtype=np.float32)
            # map safe executed velocity back to action (direction vector expected by env)
            v_norm = np.linalg.norm(v_safe)
            if v_norm < 1e-8:
                action_dir = np.zeros(2, dtype=np.float32)
            else:
                action_dir = (v_safe / float(max(v_norm, 1e-12))).astype(np.float32)
            # Clip to action range [-1,1]
            action_dir = np.clip(action_dir, -1.0, 1.0)
            # mark intervention if changed significantly from raw action direction
            u_raw_dir = np.zeros(2, dtype=np.float32)
            if np.linalg.norm(u_raw) >= 1e-8:
                u_raw_dir = (u_raw / float(np.linalg.norm(u_raw))).astype(np.float32)
            if not np.allclose(action_dir, u_raw_dir, atol=1e-4):
                try:
                    self._cbf_intervened_this_step.add(name)
                except Exception:
                    self._cbf_intervened_this_step = set([name])
            u_new_full = u_raw_full.copy()
            u_new_full[0] = action_dir[0]
            u_new_full[1] = action_dir[1]
            act_dict[name] = u_new_full.astype(np.float32)
