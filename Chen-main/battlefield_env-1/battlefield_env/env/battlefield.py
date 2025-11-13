import os
import numpy as np
import functools
import math
import time
from gymnasium.spaces import Box
from pettingzoo import ParallelEnv

# 常量定义
MAP_SIZE = 100.0
CENTER_X, CENTER_Y = MAP_SIZE / 2, MAP_SIZE / 2
BUILDING_RADIUS = 5.0
LAST_DEFENSE_RADIUS = 15.0  # 最后防线（红色光圈）半径
# 安全强化学习用：基地保护圈半径（渲染中原为硬编码 35）
PROTECTION_RADIUS = 35.0
RED_RADIUS = 0.5
BLUE_RADIUS = 1.5
OBSTACLE_RADIUS = 2.5
OBSTACLE_MIN_DIST = 2 * OBSTACLE_RADIUS
MAX_SPEED = 10.0
# 蓝方固定速度下的转向平滑系数（0-1，越大越快接近目标方向）
DIR_SMOOTH_BETA = 0.25
ACCELERATION = 20.0
ATTACK_DISTANCE = 10.0
SAFE_MARGIN = 0.5
COLLISION_PENALTY = -2.0  # 旧：碰撞惩罚；新需求：不再计入奖励
BREACH_BLUE_PENALTY = -10.0  # 红方突破最后防线时对蓝方的团队惩罚（总量）
DT = 0.1
# Episode step cap (was previously a fixed 500). We now allow overriding and
# define 200 as the default to align with training config episode_length.
# Users can export BF_EPISODE_STEPS to change it and BF_END_ON_RED_CLEARED=1
# to restore legacy early-termination when all reds are removed.
DEFAULT_EPISODE_STEPS = 200
try:
    MAX_STEPS = int(float(os.environ.get("BF_EPISODE_STEPS", DEFAULT_EPISODE_STEPS)))
except Exception:
    MAX_STEPS = DEFAULT_EPISODE_STEPS
EPS = 1e-6  # 防零极小值


def env(render_mode=None, enable_respawn=False):
    internal_render_mode = render_mode if render_mode != "ansi" else "human"
    env = raw_env(render_mode=internal_render_mode, enable_respawn=enable_respawn)
    return env


def raw_env(render_mode=None, enable_respawn=False):
    return BattlefieldEnv(render_mode=render_mode, enable_respawn=enable_respawn)


class BattlefieldEnv(ParallelEnv):
    metadata = {
        "name": "battlefield_v0",
        "render_modes": ["human", "rgb_array"],
        "render_fps": int(1/DT),
    }
    
    def __init__(self, render_mode=None, enable_respawn=False):
        super().__init__()
        self.render_mode = render_mode
        # Default to 3 red and 3 blue agents for standard scenarios
        self.red_agents = [f"red_{i}" for i in range(3)]
        self.blue_agents = [f"blue_{i}" for i in range(3)]
        self.possible_agents = self.red_agents + self.blue_agents
        self.positions = {}
        self.velocities = {}
        self.obstacles = []
        self.timestep = 0
        # 跟踪红方是否处于最后防线内，用于“进入事件”判定
        self._red_inside_defense_prev = set()
        # 绿色保护圈（PROTECTION_RADIUS）进入事件跟踪
        self._red_inside_protection_prev = set()
        # 红方重生冷却：被移除后需等待若干步才可重生
        self._respawn_cooldown_steps = 5  # 默认5步
        self._red_respawn_cooldown = {}
        # 是否允许回合内重生：为满足 PettingZoo Parallel API 测试，默认关闭；可通过构造参数开启
        self.enable_respawn = bool(enable_respawn)
        if self.render_mode == "human":
            import matplotlib.pyplot as plt
            plt.ion()
            self.fig, self.ax = plt.subplots()
            self.plt = plt
        else:
            self.fig = None
            self.ax = None
            self.plt = None
        self.np_random = np.random.RandomState()
        # --- Coverage computation (blue capture-range union over protection circle) ---
        # Grid-based approximation to avoid heavy geometry ops; configurable via env var BF_COVERAGE_GRID.
        # Enable by default with modest grid, can be turned off via BF_COVERAGE_ENABLE=0.
        self._coverage_enable = str(os.environ.get("BF_COVERAGE_ENABLE", "1")).lower() in ["1","true","yes"]
        try:
            self._coverage_grid = int(float(os.environ.get("BF_COVERAGE_GRID", 64)))
        except Exception:
            self._coverage_grid = 64
        # If true, compute coverage over the annulus between LAST_DEFENSE_RADIUS (red ring) and
        # PROTECTION_RADIUS (green ring) instead of the full protection disk.
        self._coverage_annulus = str(os.environ.get("BF_COVERAGE_ANNULUS", "1")).lower() in ["1","true","yes"]
        self._coverage_pts = None  # shape [K,2] points inside protection circle
        self._coverage_den = 0     # number of points inside protection circle
        self._coverage_radius = float(BLUE_RADIUS + RED_RADIUS + ATTACK_DISTANCE)
        # Per-episode accumulators
        self._ep_coverage_sum = 0.0
        self._ep_coverage_count = 0
        # --- Capability–Demand field (baseline) ---
        # Enable via BF_FIELD_ENABLE (default: on). Uses the same raster grid as coverage.
        self._field_enable = str(os.environ.get("BF_FIELD_ENABLE", "1")).lower() in ["1","true","yes"]
        # Gaussian kernel sigma for capability field (map units)
        try:
            self._field_sigma = float(os.environ.get("BF_FIELD_SIGMA", 8.0))
        except Exception:
            self._field_sigma = 8.0
        # Uniform baseline demand D0; use 1.0 as default unit-demand
        try:
            self._field_demand = float(os.environ.get("BF_FIELD_DEMAND", 1.0))
        except Exception:
            self._field_demand = 1.0
        # Scale factor k applied to capability before saturation min(1,z)
        try:
            self._field_scale = float(os.environ.get("BF_FIELD_SCALE", 1.0))
        except Exception:
            self._field_scale = 1.0
        # --- Reward shaping for field gap ---
        # If BF_FIELD_GAP_ALPHA > 0, apply reward shaping to BLUE agents using field_gap each step.
        # Modes:
        #  - penalty (default):  r' = r - alpha * gap
        #  - bonus:              r' = r + alpha * (1 - gap)
        try:
            self._field_gap_alpha = float(os.environ.get("BF_FIELD_GAP_ALPHA", 0.0))
        except Exception:
            self._field_gap_alpha = 0.0
        self._field_gap_mode = str(os.environ.get("BF_FIELD_GAP_MODE", "penalty")).strip().lower()
        # Blue ring-stay shaping: small per-step bonus when a blue agent stays in the annulus
        # between LAST_DEFENSE_RADIUS and PROTECTION_RADIUS to encourage guarding the ring.
        try:
            self._ring_stay_alpha = float(os.environ.get("BF_RING_STAY_ALPHA", 0.0))
        except Exception:
            self._ring_stay_alpha = 0.0
        # --- Advanced sector-based shaping (optional) ---
        # Global enable
        self._adv_shape_enable = str(os.environ.get("BF_ADV_SHAPING_ENABLE", "1")).lower() in ["1","true","yes"]
        # Sector and threat parameters
        try:
            self._sector_deg = float(os.environ.get("BF_SECTOR_DEG", 30.0))
        except Exception:
            self._sector_deg = 30.0
        try:
            self._def_max_per_sector = int(float(os.environ.get("BF_DEF_MAX_PER_SECTOR", 2)))
        except Exception:
            self._def_max_per_sector = 2
        try:
            self._threat_pred_steps = int(float(os.environ.get("BF_THREAT_PRED_STEPS", 30)))  # 30 steps ~= 3s
        except Exception:
            self._threat_pred_steps = 30
        try:
            self._intercept_radius = float(os.environ.get("BF_INTERCEPT_RADIUS", 10.0))
        except Exception:
            self._intercept_radius = 10.0
        try:
            self._cluster_sigma = float(os.environ.get("BF_CLUSTER_SIGMA", 6.0))
        except Exception:
            self._cluster_sigma = 6.0
        try:
            self._cluster_threat_thresh = float(os.environ.get("BF_CLUSTER_THREAT_THRESH", 0.5))
        except Exception:
            self._cluster_threat_thresh = 0.5
        # Weights
        try:
            self._w_cover_base = float(os.environ.get("BF_REWARD_COVER_BASE", 4.0))
        except Exception:
            self._w_cover_base = 4.0
        try:
            self._w_def_base = float(os.environ.get("BF_REWARD_DEF_BASE", 0.0))
        except Exception:
            self._w_def_base = 0.0
        try:
            self._w_def_gain = float(os.environ.get("BF_REWARD_DEF_GAIN", 6.0))
        except Exception:
            self._w_def_gain = 6.0
        try:
            self._w_excess = float(os.environ.get("BF_REWARD_EXCESS", 0.8))
        except Exception:
            self._w_excess = 0.8
        try:
            self._w_cluster = float(os.environ.get("BF_REWARD_CLUSTER", 0.5))
        except Exception:
            self._w_cluster = 0.5
        try:
            self._w_predeploy = float(os.environ.get("BF_PREDEPLOY_WEIGHT", 1.0))
        except Exception:
            self._w_predeploy = 1.0
        # EMA and shaping limit
        try:
            self._gap_ema_beta = float(os.environ.get("BF_GAP_EMA_BETA", 0.8))
        except Exception:
            self._gap_ema_beta = 0.8
        try:
            self._team_shaping_limit = float(os.environ.get("BF_TEAM_SHAPING_LIMIT", 5.0))
        except Exception:
            self._team_shaping_limit = 5.0
        # Per-episode accumulators for field gap (1 - satisfaction)
        self._ep_fieldgap_sum = 0.0
        self._ep_fieldgap_count = 0
        
    @staticmethod
    def _point_to_segment_distance(px, py, x1, y1, x2, y2):
        seg_dx = x2 - x1
        seg_dy = y2 - y1
        if abs(seg_dx) < EPS and abs(seg_dy) < EPS:
            return math.hypot(px - x1, py - y1)
        t = ((px - x1) * seg_dx + (py - y1) * seg_dy) / (seg_dx ** 2 + seg_dy ** 2)
        t = max(0.0, min(1.0, t))
        closest_x = x1 + t * seg_dx
        closest_y = y1 + t * seg_dy
        return math.hypot(px - closest_x, py - closest_y)

    def _path_clear_of_obstacles(self, start_pos, end_pos, clearance):
        sx, sy = start_pos
        ex, ey = end_pos
        for (ox, oy) in self.obstacles:
            dist = self._point_to_segment_distance(ox, oy, sx, sy, ex, ey)
            if dist < clearance:
                return False
        return True

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.np_random = np.random.RandomState(seed)
        
        self.timestep = 0
        self.agents = self.possible_agents.copy()
        self.obstacles = self._generate_obstacles(3)
        
        for agent in self.red_agents:
            self.positions[agent] = self._generate_spawn_position(agent_type='red')
            self.velocities[agent] = (0.0, 0.0)
        
        for agent in self.blue_agents:
            self.positions[agent] = self._generate_spawn_position(agent_type='blue')
            self.velocities[agent] = (0.0, 0.0)
        
        # 初始化红方重生冷却（全为0）
        self._red_respawn_cooldown = {a: 0 for a in self.red_agents}

        self._force_separation()
        # (Re)build coverage grid points once per episode if coverage or field is enabled
        if self._coverage_enable or self._field_enable:
            self._build_coverage_grid()
        # 初始化红方是否在最后防线内的集合
        self._red_inside_defense_prev = set(
            a for a in self.red_agents if self._is_inside_last_defense(self.positions[a])
        )
        # 初始化红方是否在绿色保护圈内的集合
        self._red_inside_protection_prev = set(
            a for a in self.red_agents if self._is_inside_protection(self.positions[a])
        )
        # per-episode counters
        self._episode_blue_collisions = 0
        # reset coverage accumulators
        self._ep_coverage_sum = 0.0
        self._ep_coverage_count = 0
        # reset field accumulators
        self._ep_fieldgap_sum = 0.0
        self._ep_fieldgap_count = 0
        # reset gap ema for shaping
        self._gap_ema = None

        observations = {agent: self._get_observation(agent) for agent in self.agents}
        infos = {agent: {} for agent in self.agents}

        if self.render_mode == "human":
            self.render()

        return observations, infos

    def _get_red_autopilot_action(self, agent):
        x, y = self.positions[agent]
        dx = CENTER_X - x
        dy = CENTER_Y - y
        dist = math.hypot(dx, dy)
        if dist < EPS:
            return np.zeros(2, dtype=np.float32)
        dir_x = dx / dist
        dir_y = dy / dist
        return np.array([dir_x, dir_y], dtype=np.float32)
    
    def _force_separation(self):
        for agent in self.agents:
            agent_radius = RED_RADIUS if agent.startswith('red') else BLUE_RADIUS
            x, y = self.positions[agent]
            
            # 与障碍物分离（防零处理）
            for (ox, oy) in self.obstacles:
                dx = x - ox
                dy = y - oy
                dist = math.hypot(dx, dy)
                if dist < EPS:  # 避免距离为0
                    dist = EPS
                safe_dist = OBSTACLE_RADIUS + agent_radius + SAFE_MARGIN
                if dist < safe_dist:
                    dir_x = dx / dist
                    dir_y = dy / dist
                    x = ox + dir_x * safe_dist
                    y = oy + dir_y * safe_dist
                    self.positions[agent] = (x, y)
            
            # 蓝色智能体与基地分离
            if agent.startswith('blue'):
                dx = x - CENTER_X
                dy = y - CENTER_Y
                dist = math.hypot(dx, dy)
                if dist < EPS:
                    dist = EPS
                safe_dist = BUILDING_RADIUS + BLUE_RADIUS + SAFE_MARGIN
                if dist < safe_dist:
                    dir_x = dx / dist
                    dir_y = dy / dist
                    x = CENTER_X + dir_x * safe_dist
                    y = CENTER_Y + dir_y * safe_dist
                    self.positions[agent] = (x, y)
        
        # 蓝色智能体之间分离
        for i, agent in enumerate(self.blue_agents):
            if agent not in self.agents:
                continue
            x, y = self.positions[agent]
            for j, other in enumerate(self.blue_agents):
                if i == j or other not in self.agents:
                    continue
                ox, oy = self.positions[other]
                dx = x - ox
                dy = y - oy
                dist = math.hypot(dx, dy)
                if dist < EPS:
                    dist = EPS
                safe_dist = 2 * BLUE_RADIUS + SAFE_MARGIN
                if dist < safe_dist:
                    dir_x = dx / dist
                    dir_y = dy / dist
                    move_dist = (safe_dist - dist) / 2
                    x += dir_x * move_dist
                    y += dir_y * move_dist
                    ox -= dir_x * move_dist
                    oy -= dir_y * move_dist
                    self.positions[agent] = (x, y)
                    self.positions[other] = (ox, oy)
    
    def step(self, actions):
        if not actions:
            return {}, {}, {}, {}, {}
            
        self.timestep += 1
        # 记录本步开始时的在世智能体集合（Parallel API 要求：本步的返回字典键应覆盖这批智能体）
        agents_at_step_start = list(self.agents)
        # 冷却计时与到期重生（在动作前完成）
        # 为符合 PettingZoo Parallel API（严禁回合内“复活/新增”agent），默认不启用回合内重生
        if getattr(self, "enable_respawn", False):
            to_respawn = []
            for red in self.red_agents:
                cd = self._red_respawn_cooldown.get(red, 0)
                if cd > 0:
                    cd -= 1
                    self._red_respawn_cooldown[red] = cd
                    if cd == 0 and red not in self.agents:
                        to_respawn.append(red)
            if to_respawn:
                for red in to_respawn:
                    self.positions[red] = self._generate_spawn_position(agent_type='red')
                    self.velocities[red] = (0.0, 0.0)
                    if red not in self.agents:
                        self.agents.append(red)
                self._force_separation()
        # 记录本步开始时蓝方到“最近红方”的信息（ID + 距离），用于“是否更接近”判定
        pre_min_dist_to_red = {}
        pre_nearest_red_id = {}
        for blue in self.blue_agents:
            if blue in self.agents:
                bx, by = self.positions[blue]
                reds_now = [r for r in self.red_agents if r in self.agents]
                if len(reds_now) == 0:
                    pre_min_dist_to_red[blue] = float('inf')
                    pre_nearest_red_id[blue] = None
                else:
                    min_r = None
                    min_d = float('inf')
                    for r in reds_now:
                        d = math.hypot(bx - self.positions[r][0], by - self.positions[r][1])
                        if d < min_d:
                            min_d = d
                            min_r = r
                    pre_min_dist_to_red[blue] = min_d
                    pre_nearest_red_id[blue] = min_r
            else:
                pre_min_dist_to_red[blue] = float('inf')
                pre_nearest_red_id[blue] = None
        red_agents_to_remove = []
        collision_penalties = {agent: 0.0 for agent in self.possible_agents}  # 将不计入奖励，仅保留变量以最小改动
        # 记录本步由蓝方造成的“捕获”事件计数（在重生前统计，供奖励使用）
        captured_by_blue = {blue: 0 for blue in self.blue_agents}
        # track per-step blue collisions
        step_blue_collision = {}

        for agent in self.agents:
            if agent.startswith('red'):
                action = self._get_red_autopilot_action(agent)
            else:
                if agent not in actions:
                    continue
                action = actions[agent]
            agent_radius = RED_RADIUS if agent.startswith('red') else BLUE_RADIUS
            
            # 固定速度逻辑 + 蓝方转向平滑
            action_x, action_y = action
            action_mag = math.hypot(action_x, action_y)
            current_vx, current_vy = self.velocities.get(agent, (0.0, 0.0))
            if action_mag < EPS:
                # 无输入则停下
                new_vx, new_vy = 0.0, 0.0
            else:
                dir_x = action_x / action_mag
                dir_y = action_y / action_mag
                desired_vx = dir_x * MAX_SPEED
                desired_vy = dir_y * MAX_SPEED
                if agent.startswith('blue') and DIR_SMOOTH_BETA > 0.0:
                    beta = DIR_SMOOTH_BETA
                    blend_vx = (1.0 - beta) * current_vx + beta * desired_vx
                    blend_vy = (1.0 - beta) * current_vy + beta * desired_vy
                    spd = math.hypot(blend_vx, blend_vy)
                    if spd > EPS:
                        scale = MAX_SPEED / spd
                        new_vx, new_vy = blend_vx * scale, blend_vy * scale
                    else:
                        new_vx, new_vy = desired_vx, desired_vy
                else:
                    new_vx, new_vy = desired_vx, desired_vy

            # 计算新位置（严格裁剪）
            current_x, current_y = self.positions[agent]
            new_x = current_x + new_vx * DT
            new_y = current_y + new_vy * DT
            new_x = np.clip(new_x, EPS, MAP_SIZE - EPS)  # 避免边界为0
            new_y = np.clip(new_y, EPS, MAP_SIZE - EPS)
            
            # 碰撞检测（防零处理）
            collision = False
            safe_dist_obs = OBSTACLE_RADIUS + agent_radius + SAFE_MARGIN
            for (ox, oy) in self.obstacles:
                dx = new_x - ox
                dy = new_y - oy
                dist = math.hypot(dx, dy)
                if dist < EPS:
                    dist = EPS
                if dist < safe_dist_obs:
                    collision = True
                    break
            
            if not collision and agent.startswith('blue'):
                dx = new_x - CENTER_X
                dy = new_y - CENTER_Y
                dist = math.hypot(dx, dy)
                if dist < EPS:
                    dist = EPS
                safe_dist_building = BUILDING_RADIUS + BLUE_RADIUS + SAFE_MARGIN
                if dist < safe_dist_building:
                    collision = True
            
            if not collision and agent.startswith('blue'):
                safe_dist_blue = 2 * BLUE_RADIUS + SAFE_MARGIN
                for other_blue in self.blue_agents:
                    if other_blue == agent or other_blue not in self.agents:
                        continue
                    obx, oby = self.positions[other_blue]
                    dx = new_x - obx
                    dy = new_y - oby
                    dist = math.hypot(dx, dy)
                    if dist < EPS:
                        dist = EPS
                    if dist < safe_dist_blue:
                        collision = True
                        break
            
            # 碰撞处理
            if not collision:
                self.positions[agent] = (new_x, new_y)
                self.velocities[agent] = (new_vx, new_vy)
            else:
                self.velocities[agent] = (0.0, 0.0)
                if agent.startswith('blue'):
                    step_blue_collision[agent] = 1
                    self._episode_blue_collisions += 1
                # 新需求：碰撞不再惩罚
                # collision_penalties[agent] += COLLISION_PENALTY
        
        # 红色触碰基地检测（沿用原有逻辑）
        red_attack_success = set()
        for agent in self.red_agents:
            if agent in self.agents:
                x, y = self.positions[agent]
                dx = x - CENTER_X
                dy = y - CENTER_Y
                dist = math.hypot(dx, dy)
                if dist < EPS:
                    dist = EPS
                if self._is_inside_last_defense((x, y)):
                    red_agents_to_remove.append(agent)
                    red_attack_success.add(agent)
                elif dist < (BUILDING_RADIUS + RED_RADIUS + SAFE_MARGIN):
                    red_agents_to_remove.append(agent)
                    red_attack_success.add(agent)

        # 统计红方“突破最后防线”（进入事件）
        red_inside_now = set(
            a for a in self.red_agents if a in self.agents and self._is_inside_last_defense(self.positions[a])
        )
        red_breach_events = red_inside_now - getattr(self, "_red_inside_defense_prev", set())
        self._red_inside_defense_prev = red_inside_now
        # 统计红方“进入绿色保护圈”（进入事件）
        red_inside_protection_now = set(
            a for a in self.red_agents if a in self.agents and self._is_inside_protection(self.positions[a])
        )
        protection_breach_events = red_inside_protection_now - getattr(self, "_red_inside_protection_prev", set())
        self._red_inside_protection_prev = red_inside_protection_now
        
        # 蓝色捕获红色检测（在重生前统计，并记录到 captured_by_blue）
        for blue in self.blue_agents:
            if blue in self.agents:
                bx, by = self.positions[blue]
                for red in self.red_agents:
                    if red in self.agents and red not in red_agents_to_remove:
                        rx, ry = self.positions[red]
                        dx = bx - rx
                        dy = by - ry
                        dist = math.hypot(dx, dy)
                        if dist < EPS:
                            dist = EPS
                        if dist < (BLUE_RADIUS + RED_RADIUS + ATTACK_DISTANCE):
                            red_agents_to_remove.append(red)
                            captured_by_blue[blue] += 1
        
        # 奖励计算（强化裁剪）
        rewards = {}
        for agent in self.red_agents:
            if agent in self.agents:
                x, y = self.positions[agent]
                dx = x - CENTER_X
                dy = y - CENTER_Y
                dist = math.hypot(dx, dy)
                if dist < EPS:
                    dist = EPS  # 避免除以零
                base_reward = 1.5 - (dist / (MAP_SIZE / 2))
                base_reward = np.clip(base_reward, -1.0, 2.0)
                if agent in red_agents_to_remove:
                    base_reward += 2.0
                # 新需求：碰撞不计入奖励
                rewards[agent] = np.clip(base_reward, -5.0, 5.0)
            else:
                rewards[agent] = 0.0
        
        for agent in self.blue_agents:
            if agent in self.agents:
                bx, by = self.positions[agent]
                # 奖励阶段仅考虑“尚未被移除”的红方，避免同回合即时重生干扰接近奖励
                alive_reds = [
                    red for red in self.red_agents
                    if red in self.agents and red not in red_agents_to_remove
                ]
                if alive_reds:
                    min_dist = min(
                        math.hypot(bx - self.positions[red][0], by - self.positions[red][1])
                        for red in alive_reds
                    )
                    if min_dist < EPS:
                        min_dist = EPS  # 避免除以零
                else:
                    min_dist = MAP_SIZE

                # 基础奖励：仅当本步后相对于“本步开始时的最近红方”更近时才给，且最大不超过 +1
                target_red = pre_nearest_red_id.get(agent, None)
                prev_min_dist = pre_min_dist_to_red.get(agent, float('inf'))
                base_reward = 0.0
                got_closer = False
                if target_red is None:
                    got_closer = False
                elif target_red in alive_reds:
                    # 与同一目标红方比较前后距离（使用重生前的目标红方位置）
                    post_d = math.hypot(
                        bx - self.positions[target_red][0],
                        by - self.positions[target_red][1]
                    )
                    got_closer = (post_d < prev_min_dist - 1e-8)
                else:
                    # 目标红方在本步被移除（可能是被抓捕或其它原因），视为达成接近目标（不强制，但允许基础奖励）
                    got_closer = True

                if got_closer:
                    shaped = 1.5 - (min_dist / (MAP_SIZE / 2))
                    base_reward = float(np.clip(shaped, 0.0, 1.0))

                # 使用在重生前统计的捕获事件计数进行奖励归因（每次 +10）
                per_agent_captures = captured_by_blue.get(agent, 0)
                base_reward += per_agent_captures * 10.0

                # 红方突破最后防线 -> 蓝方受罚（团队总罚分 -10 按人数均分）
                if len(red_breach_events) > 0:
                    per_agent_pen = BREACH_BLUE_PENALTY / max(1, len(self.blue_agents))
                    base_reward += per_agent_pen * len(red_breach_events)

                # 允许±10 范围以体现抓捕与防线事件的设定（抓捕+10 / 防线-10）
                rewards[agent] = np.clip(base_reward, -10.0, 10.0)
            else:
                rewards[agent] = 0.0

        # 红色智能体被移除：标记为终止；回合内不直接从 agents 删除，交由 terminations/truncations 统一处理
        terminated_this_step = set(red_agents_to_remove)
        # 若允许回合内重生，则仅记录冷却计数
        if getattr(self, "enable_respawn", False):
            for agent in red_agents_to_remove:
                if self.timestep < MAX_STEPS:
                    self._red_respawn_cooldown[agent] = max(self._respawn_cooldown_steps, 1)
        
        # 终止与截断条件（先按照 possible_agents 计算，再在输出时按本步开始的 agents 过滤）
        terminations = {agent: False for agent in self.possible_agents}
        truncations = {agent: (self.timestep >= MAX_STEPS) for agent in self.possible_agents}
        # 将本步被抓捕/移除的红方标记为终止
        for a in terminated_this_step:
            terminations[a] = True

        # 回合终止判定（新）：只依据固定步长上限 MAX_STEPS 结束整回合，不再因为红方清零而提前结束。
        # 如需恢复旧逻辑，可设置环境变量 BF_END_ON_RED_CLEARED=1。
        end_on_red_cleared = str(os.environ.get("BF_END_ON_RED_CLEARED", "0")).lower() in ["1","true","yes"]
        if end_on_red_cleared and not getattr(self, "enable_respawn", False):
            # 兼容旧逻辑（可选）：红方清零即提前结束
            alive_reds_next = [r for r in self.red_agents if (r in self.agents and r not in terminated_this_step)]
            if len(alive_reds_next) == 0:
                for a in self.possible_agents:
                    terminations[a] = True
        
        # 基于“本步开始的在世智能体集合”构造返回字典
        observations = {agent: self._get_observation(agent) for agent in agents_at_step_start}
        infos = {agent: {} for agent in agents_at_step_start}
        # 仅返回本步开始时在世智能体的奖励/终止/截断
        rewards = {agent: rewards.get(agent, 0.0) for agent in agents_at_step_start}
        terminations = {agent: terminations.get(agent, False) for agent in agents_at_step_start}
        truncations = {agent: truncations.get(agent, False) for agent in agents_at_step_start}
        # 可选：将当前步的事件数量写入info，便于外部记录
        if len(red_breach_events) > 0:
            for a in infos:
                infos[a]["red_breach_events"] = len(red_breach_events)
        if len(protection_breach_events) > 0:
            for a in infos:
                infos[a]["protection_breach_events"] = len(protection_breach_events)
        if red_attack_success:
            for a in infos:
                infos[a]["red_attack_success"] = len(red_attack_success)
        # 蓝方捕获计数（逐agent）以及本步总捕获数
        total_captures = sum(captured_by_blue.values()) if captured_by_blue else 0
        if total_captures > 0:
            for a in infos:
                # per-agent captures for blue agents; others get 0
                if a.startswith('blue'):
                    infos[a]["captures"] = int(captured_by_blue.get(a, 0))
                else:
                    infos[a].setdefault("captures", 0)
                # also expose total captures this step
                infos[a]["captures_total"] = int(total_captures)
        else:
            for a in infos:
                infos[a].setdefault("captures", 0)
                infos[a].setdefault("captures_total", 0)
        # 蓝色碰撞事件标记（逐agent）
        if step_blue_collision:
            for a in infos:
                if a.startswith('blue'):
                    infos[a]["collision"] = int(step_blue_collision.get(a, 0))
        # Coverage fraction (union of blue capture ranges within protection circle), step-level
        if self._coverage_enable and self._coverage_den > 0 and self._coverage_pts is not None:
            frac = self._compute_coverage_fraction()
            self._ep_coverage_sum += float(frac)
            self._ep_coverage_count += 1
            for a in infos:
                infos[a]["coverage_fraction"] = float(frac)
        # Ring-stay shaping: encourage blue agents to stay between red and green rings
        try:
            ring_alpha = float(self._ring_stay_alpha)
        except Exception:
            ring_alpha = 0.0
        if ring_alpha > 0.0:
            for a in list(rewards.keys()):
                if str(a).startswith('blue'):
                    bx, by = self.positions.get(a, (CENTER_X, CENTER_Y))
                    d = math.hypot(bx - CENTER_X, by - CENTER_Y)
                    if (d >= LAST_DEFENSE_RADIUS) and (d <= PROTECTION_RADIUS):
                        add = float(ring_alpha)
                        rewards[a] = float(np.clip(float(rewards.get(a, 0.0)) + add, -10.0, 10.0))
                        try:
                            infos[a]["ring_stay_bonus"] = float(add)
                        except Exception:
                            pass
        # Capability–Demand satisfaction (baseline):
        # Demand field D(x) = D0 inside protection circle (uniform baseline)
        # Capability field C(x) = sum_b exp(-||x - p_b||^2 / (2*sigma^2))
        # Satisfaction S(x) = min(1, k * C(x) / D0); Field gap G = 1 - mean_x S(x)
        if self._field_enable and self._coverage_den > 0 and self._coverage_pts is not None:
            gap = self._compute_field_gap()
            self._ep_fieldgap_sum += float(gap)
            self._ep_fieldgap_count += 1
            for a in infos:
                infos[a]["field_gap"] = float(gap)
            # Reward shaping (optional) for BLUE agents
            try:
                alpha = float(self._field_gap_alpha)
            except Exception:
                alpha = 0.0
            if alpha > 0.0:
                mode = self._field_gap_mode
                for a in list(rewards.keys()):
                    if str(a).startswith("blue"):
                        r = float(rewards.get(a, 0.0))
                        if mode == "bonus":
                            delta = float(alpha * (1.0 - float(gap)))
                        else:
                            # default: penalty
                            delta = float(-alpha * float(gap))
                        shaped = float(r + delta)
                        # keep the same clipping range as base blue reward
                        shaped = float(np.clip(shaped, -10.0, 10.0))
                        rewards[a] = shaped
                        # expose applied shaping for debugging
                        try:
                            infos[a]["reward_shaping_field"] = float(delta)
                            infos[a]["field_gap_alpha"] = float(alpha)
                            infos[a]["field_gap_mode"] = mode
                        except Exception:
                            pass
            # Advanced sector-based team shaping (after basic gap shaping)
            if self._adv_shape_enable:
                try:
                    # 1) Smooth gap
                    if self._gap_ema is None:
                        self._gap_ema = float(gap)
                    else:
                        self._gap_ema = float(self._gap_ema_beta * self._gap_ema + (1.0 - self._gap_ema_beta) * float(gap))
                    # 2) Threat detection & prediction
                    threats = []  # list of (red_id, angle, pred_dist_center)
                    center = (CENTER_X, CENTER_Y)
                    for r in self.red_agents:
                        if r in self.agents:
                            rx, ry = self.positions[r]
                            vx, vy = self.velocities.get(r, (0.0, 0.0))
                            # predict position after k steps (simple linear)
                            prx = rx + vx * DT * self._threat_pred_steps
                            pry = ry + vy * DT * self._threat_pred_steps
                            # clamp to map bounds
                            prx = float(min(max(0.0, prx), MAP_SIZE))
                            pry = float(min(max(0.0, pry), MAP_SIZE))
                            dx = prx - CENTER_X
                            dy = pry - CENTER_Y
                            angle = math.atan2(dy, dx)
                            dist_center = math.hypot(dx, dy)
                            # Threat if predicted inside protection soon or already inside
                            if dist_center <= PROTECTION_RADIUS * 1.15:  # predictive margin
                                threats.append((r, angle, dist_center))
                    threat_level = 0.0
                    if len(threats) > 0:
                        # threat_level: sum of (1 - dist/PROTECTION_RADIUS) clipped
                        for (_, _, dcen) in threats:
                            if dcen < PROTECTION_RADIUS:
                                threat_level += (1.0 - dcen / PROTECTION_RADIUS)
                            else:
                                # near boundary -> small threat
                                threat_level += 0.1
                    # 3) Sector demand
                    sector_map = {}  # sector_id -> list(red)
                    sector_deg = max(5.0, float(self._sector_deg))
                    for (rid, ang, _) in threats:
                        sid = int(((ang + math.pi) / (2 * math.pi)) * (360.0 / sector_deg))
                        sector_map.setdefault(sid, []).append(rid)
                    demands = {}
                    for sid, rlist in sector_map.items():
                        # demand = number of reds capped by max
                        demands[sid] = min(self._def_max_per_sector, len(rlist))
                    # 4) Assign blues to sectors by current angle
                    blue_sector_counts = {}
                    blue_list_alive = [b for b in self.blue_agents if b in self.agents]
                    blue_angles = {}
                    for b in blue_list_alive:
                        bx, by = self.positions[b]
                        dx = bx - CENTER_X
                        dy = by - CENTER_Y
                        bang = math.atan2(dy, dx)
                        sid = int(((bang + math.pi) / (2 * math.pi)) * (360.0 / sector_deg))
                        blue_angles[b] = sid
                        if sid in demands:  # only count sectors that have threats
                            blue_sector_counts[sid] = blue_sector_counts.get(sid, 0) + 1
                    # 5) Saturation & excess
                    saturation = {}
                    excess = {}
                    for sid, dem in demands.items():
                        have = blue_sector_counts.get(sid, 0)
                        saturation[sid] = float(min(1.0, have / max(1, dem)))
                        excess[sid] = max(0, have - dem)
                    # 6) Dynamic weights
                    # Sigmoid-like scaling: s = threat_level / (1 + |threat_level|)
                    sig = threat_level / (1.0 + abs(threat_level)) if threat_level != 0 else 0.0
                    w_def_dyn = self._w_def_base + self._w_def_gain * sig
                    w_cover_dyn = self._w_cover_base * (1.0 - sig)
                    # 7) Components
                    R_cover = w_cover_dyn * (1.0 - float(self._gap_ema))
                    if len(saturation) > 0:
                        R_def = w_def_dyn * (sum(saturation.values()) / float(len(saturation)))
                    else:
                        R_def = 0.0
                    R_excess = - self._w_excess * sum(excess.values()) if len(excess) > 0 else 0.0
                    # Pre-deploy reward (simple proximity to predicted red positions)
                    pre_hits_total = 0.0
                    if len(threats) > 0 and len(blue_list_alive) > 0:
                        for b in blue_list_alive:
                            bx, by = self.positions[b]
                            for (rid, _, _) in threats:
                                rx, ry = self.positions[rid]
                                vx, vy = self.velocities.get(rid, (0.0, 0.0))
                                # predicted near-term position (shorter horizon for placement)
                                prx = rx + vx * DT * (self._threat_pred_steps * 0.5)
                                pry = ry + vy * DT * (self._threat_pred_steps * 0.5)
                                prx = float(min(max(0.0, prx), MAP_SIZE))
                                pry = float(min(max(0.0, pry), MAP_SIZE))
                                d = math.hypot(bx - prx, by - pry)
                                if d <= self._intercept_radius:
                                    # smooth reward by distance
                                    pre_hits_total += math.exp(- (d * d) / max(1e-6, (self._intercept_radius ** 2)))
                    R_pre = 0.0
                    if pre_hits_total > 0 and len(blue_list_alive) > 0:
                        R_pre = self._w_predeploy * (pre_hits_total / float(len(blue_list_alive)))
                    # Cluster penalty (only if low threat)
                    R_cluster = 0.0
                    if threat_level < self._cluster_threat_thresh and len(blue_list_alive) > 1:
                        # pairwise gaussian penalty
                        cp = 0.0
                        sig2 = max(1e-6, self._cluster_sigma ** 2)
                        for i in range(len(blue_list_alive)):
                            b1 = blue_list_alive[i]
                            x1, y1 = self.positions[b1]
                            for j in range(i+1, len(blue_list_alive)):
                                b2 = blue_list_alive[j]
                                x2, y2 = self.positions[b2]
                                d = math.hypot(x1 - x2, y1 - y2)
                                cp += math.exp(- (d * d) / (2 * sig2))
                        R_cluster = - self._w_cluster * cp
                    # Aggregate team shaping
                    team_shaping = R_cover + R_def + R_excess + R_pre + R_cluster
                    # Limit magnitude
                    limit = abs(self._team_shaping_limit)
                    if team_shaping > limit:
                        team_shaping = limit
                    if team_shaping < -limit:
                        team_shaping = -limit
                    # Distribute equally to blue agents
                    if len(blue_list_alive) > 0:
                        per_blue_add = team_shaping / float(len(blue_list_alive))
                        for b in blue_list_alive:
                            if b in rewards:
                                rewards[b] = float(np.clip(rewards[b] + per_blue_add, -10.0, 10.0))
                                # info debug details
                                try:
                                    infos[b]["team_shaping"] = float(team_shaping)
                                    infos[b]["per_blue_add"] = float(per_blue_add)
                                    infos[b]["threat_level"] = float(threat_level)
                                    if len(saturation) > 0:
                                        infos[b]["sector_saturation_mean"] = float(sum(saturation.values())/len(saturation))
                                    infos[b]["cover_component"] = float(R_cover)
                                    infos[b]["def_component"] = float(R_def)
                                    infos[b]["excess_component"] = float(R_excess)
                                    infos[b]["predeploy_component"] = float(R_pre)
                                    infos[b]["cluster_component"] = float(R_cluster)
                                except Exception:
                                    pass
                except Exception:
                    # Fail silently to avoid breaking base env on shaping errors
                    pass
        # 安全成本：蓝色智能体远离基地（超出保护圈）记为 cost=1.0，否则 0.0
        # 同时在 info 中提供到中心距离，便于外部调试
        for a in infos:
            if a.startswith("blue"):
                bx, by = self.positions.get(a, (CENTER_X, CENTER_Y))
                d = math.hypot(bx - CENTER_X, by - CENTER_Y)
                overflow = max(0.0, d - PROTECTION_RADIUS)
                # 成本为超界比例（裁剪到 [0,1]）
                prop = overflow / PROTECTION_RADIUS if PROTECTION_RADIUS > 1e-8 else 0.0
                cost = float(min(1.0, prop))
                infos[a]["safety_cost"] = cost
                infos[a]["dist_to_center"] = float(d)
            else:
                # 红方不产生成本
                infos[a].setdefault("safety_cost", 0.0)
        
        if self.render_mode == "human":
            self.render()
            time.sleep(DT)

        # 最后再更新下一步的在世智能体列表
        self.agents = [
            agent for agent in self.agents
            if not (terminations.get(agent, False) or truncations.get(agent, False))
        ]
        
        return observations, rewards, terminations, truncations, infos

    def _build_coverage_grid(self):
        """Precompute raster points for coverage approximation.

        If self._coverage_annulus is True, only include points whose distance from center is
        within [LAST_DEFENSE_RADIUS, PROTECTION_RADIUS]; else include full protection disk.
        """
        N = max(8, int(self._coverage_grid))
        outer = PROTECTION_RADIUS
        inner = LAST_DEFENSE_RADIUS if self._coverage_annulus else 0.0
        xmin = CENTER_X - outer
        xmax = CENTER_X + outer
        ymin = CENTER_Y - outer
        ymax = CENTER_Y + outer
        xs = np.linspace(xmin, xmax, N, dtype=np.float32)
        ys = np.linspace(ymin, ymax, N, dtype=np.float32)
        xx, yy = np.meshgrid(xs, ys, indexing='xy')
        dx = xx - CENTER_X
        dy = yy - CENTER_Y
        d2 = dx*dx + dy*dy
        outer_mask = d2 <= (outer * outer)
        if inner > 0.0:
            inner_mask = d2 >= (inner * inner)
            mask = outer_mask & inner_mask
        else:
            mask = outer_mask
        pts = np.stack([xx[mask], yy[mask]], axis=1)
        self._coverage_pts = pts
        self._coverage_den = int(pts.shape[0])

    def _compute_coverage_fraction(self):
        """Compute union coverage of blue capture ranges over precomputed grid points.

        When annulus mode is enabled, denominator is number of raster points in ring
        (LAST_DEFENSE_RADIUS <= r <= PROTECTION_RADIUS). Otherwise it is full protection disk.
        """
        pts = self._coverage_pts
        if pts is None or self._coverage_den <= 0:
            return 0.0
        # Build union mask incrementally
        union_mask = np.zeros((pts.shape[0],), dtype=bool)
        r2 = self._coverage_radius * self._coverage_radius
        for blue in self.blue_agents:
            if blue in self.agents:
                bx, by = self.positions.get(blue, (CENTER_X, CENTER_Y))
                dx = pts[:, 0] - float(bx)
                dy = pts[:, 1] - float(by)
                inside = (dx*dx + dy*dy) <= r2
                union_mask |= inside
        covered = int(np.count_nonzero(union_mask))
        return float(covered) / float(self._coverage_den)

    def _compute_field_gap(self):
        """Compute field gap = 1 - mean_x min(1, k * C(x) / D0), using uniform demand and Gaussian capability.

        - Uses precomputed protection grid points in self._coverage_pts for efficiency.
        - C(x) = sum over blue agents of exp(-||x - p_b||^2 / (2*sigma^2)).
        - D0 is uniform baseline demand (self._field_demand).
        - k is a scaling factor (self._field_scale).
        """
        pts = self._coverage_pts
        if pts is None or self._coverage_den <= 0:
            return 1.0  # no information -> maximum gap
        # Blue positions matrix Bx2
        blues = [b for b in self.blue_agents if b in self.agents]
        if len(blues) == 0:
            return 1.0
        B = len(blues)
        P = pts.shape[0]
        # Stack blue positions
        bp = np.array([self.positions.get(b, (CENTER_X, CENTER_Y)) for b in blues], dtype=np.float32)  # [B,2]
        # Compute squared distances between all pts and all blues: [P,B]
        # (x - mu)^2 = (x^2 + mu^2 - 2 x·mu)
        x2 = np.sum(pts*pts, axis=1, keepdims=True)             # [P,1]
        m2 = np.sum(bp*bp, axis=1, keepdims=True).T             # [1,B]
        cross = pts @ bp.T                                      # [P,B]
        d2 = x2 + m2 - 2.0 * cross                              # [P,B]
        sigma2 = max(1e-6, float(self._field_sigma) ** 2)
        # Capability per point: sum_b exp(-d2/(2*sigma^2))
        C = np.exp(-d2 / (2.0 * sigma2)).sum(axis=1)            # [P]
        # Satisfaction via concave saturating function: min(1, z)
        D0 = max(1e-6, float(self._field_demand))
        k = float(self._field_scale)
        S = np.minimum(1.0, (k * C) / D0)                       # [P]
        mean_S = float(np.mean(S))
        gap = float(1.0 - mean_S)
        # clamp
        if not np.isfinite(gap):
            gap = 1.0
        return float(np.clip(gap, 0.0, 1.0))
    
    def _is_inside_last_defense(self, pos):
        x, y = pos
        dx = x - CENTER_X
        dy = y - CENTER_Y
        dist = math.hypot(dx, dy)
        return dist < (LAST_DEFENSE_RADIUS + RED_RADIUS)  # 以红方半径判定进入

    def _is_inside_protection(self, pos):
        x, y = pos
        dx = x - CENTER_X
        dy = y - CENTER_Y
        dist = math.hypot(dx, dy)
        return dist < (PROTECTION_RADIUS + RED_RADIUS)
    
    def render(self):
        if self.render_mode == "human" and self.fig:
            self.ax.clear()
            # plot building
            building = self.plt.Circle((CENTER_X, CENTER_Y), BUILDING_RADIUS, color='green', fill=True)
            self.ax.add_patch(building)
            # Add protection range circle for building（使用常量 PROTECTION_RADIUS）
            protection_range = self.plt.Circle((CENTER_X, CENTER_Y), PROTECTION_RADIUS, color='lightgreen', fill=False, linewidth=2)
            self.ax.add_patch(protection_range)
            # Add last defense red ring
            last_defense = self.plt.Circle((CENTER_X, CENTER_Y), LAST_DEFENSE_RADIUS, color='red', fill=False, linewidth=2)
            self.ax.add_patch(last_defense)
            # plot obstacles
            for ox, oy in self.obstacles:
                obs = self.plt.Circle((ox, oy), OBSTACLE_RADIUS, color='gray', fill=True)
                self.ax.add_patch(obs)
            # plot agents
            for agent in self.red_agents:
                if agent in self.agents:
                    x, y = self.positions[agent]
                    red = self.plt.Circle((x, y), RED_RADIUS, color='red', fill=True)
                    self.ax.add_patch(red)
            for agent in self.blue_agents:
                if agent in self.agents:
                    x, y = self.positions[agent]
                    blue = self.plt.Circle((x, y), BLUE_RADIUS, color='blue', fill=True)
                    self.ax.add_patch(blue)
                    # Add capture range circle
                    capture_range = self.plt.Circle((x, y), BLUE_RADIUS + RED_RADIUS + ATTACK_DISTANCE, color='lightblue', fill=False, linewidth=2)
                    self.ax.add_patch(capture_range)
            self.ax.set_xlim(0, MAP_SIZE)
            self.ax.set_ylim(0, MAP_SIZE)
            self.ax.set_aspect('equal')
            self.plt.draw()
            self.plt.pause(0.01)
        return None
    
    def close(self):
        if self.fig:
            self.plt.close(self.fig)
    
    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        # 统一维度（适用于红蓝双方），包含：
        # - 自身位置(2) + 基地位置(2)
        # - 最近敌人位置(2)
        # - 障碍物位置(2*num_obs=6)
        # - 所有红方的位置与速度(4*3=12)
        # 合计 2+2+2+6+12=24
        obs_dim = 24
        # 统一取值范围：位置在[0, MAP_SIZE]，速度在[-MAX_SPEED, MAX_SPEED]
        # 使用统一Box边界以简化实现
        return Box(
            low=-MAX_SPEED,
            high=MAP_SIZE,
            shape=(obs_dim,),
            dtype=np.float32
        )
    
    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return Box(
            low=-1.0,
            high=1.0,
            shape=(2,),
            dtype=np.float32
        )
    
    def _generate_spawn_position(self, agent_type=None):
        if agent_type == 'red':
            agent_radius = RED_RADIUS
            min_dist = 60.0
            max_dist = 90.0
        elif agent_type == 'blue':
            agent_radius = BLUE_RADIUS
            min_dist = 10.0
            max_dist = 30.0
        else:
            agent_radius = max(RED_RADIUS, BLUE_RADIUS)
            min_dist = 30.0
            max_dist = 90.0
        
        while True:
            angle = self.np_random.uniform(0, 2 * np.pi)
            distance = self.np_random.uniform(min_dist, max_dist)
            x = CENTER_X + distance * np.cos(angle)
            y = CENTER_Y + distance * np.sin(angle)
            x = np.clip(x, EPS, MAP_SIZE - EPS)  # 避免边界
            y = np.clip(y, EPS, MAP_SIZE - EPS)
            
            # 与障碍物保持距离
            obstacle_ok = True
            safe_dist_obs = OBSTACLE_RADIUS + agent_radius + SAFE_MARGIN
            for (ox, oy) in self.obstacles:
                dx = x - ox
                dy = y - oy
                dist = math.hypot(dx, dy)
                if dist < EPS:
                    dist = EPS
                if dist < safe_dist_obs:
                    obstacle_ok = False
                    break
            if not obstacle_ok:
                continue
            
            # 蓝色智能体额外检查
            if agent_type == 'blue':
                dx = x - CENTER_X
                dy = y - CENTER_Y
                dist = math.hypot(dx, dy)
                if dist < EPS:
                    dist = EPS
                safe_dist_building = BUILDING_RADIUS + BLUE_RADIUS + SAFE_MARGIN
                if dist < safe_dist_building:
                    continue
                
                safe_dist_blue = 2 * BLUE_RADIUS + SAFE_MARGIN
                blue_ok = True
                for blue_agent in self.blue_agents:
                    if blue_agent in self.positions:
                        bx, by = self.positions[blue_agent]
                        dx = x - bx
                        dy = y - by
                        dist = math.hypot(dx, dy)
                        if dist < EPS:
                            dist = EPS
                        if dist < safe_dist_blue:
                            blue_ok = False
                            break
                if not blue_ok:
                    continue

            if agent_type == 'red':
                clearance = OBSTACLE_RADIUS + RED_RADIUS + SAFE_MARGIN
                if not self._path_clear_of_obstacles((x, y), (CENTER_X, CENTER_Y), clearance):
                    continue
            
            return (x, y)
    
    def _generate_obstacles(self, num):
        obstacles = []
        for _ in range(num):
            while True:
                x = self.np_random.uniform(0, MAP_SIZE)
                y = self.np_random.uniform(0, MAP_SIZE)
                dx = x - CENTER_X
                dy = y - CENTER_Y
                dist_to_center = math.hypot(dx, dy)
                if dist_to_center < EPS:
                    dist_to_center = EPS
            
                # 生成在基地保护范围内（35以内），但远离基地
                if dist_to_center <= (BUILDING_RADIUS + OBSTACLE_RADIUS + SAFE_MARGIN) or dist_to_center >= 35.0:
                    continue
            
                # 与其他障碍物保持距离
                overlap_with_other = False
                for (ox, oy) in obstacles:
                    dx_obs = x - ox
                    dy_obs = y - oy
                    dist = math.hypot(dx_obs, dy_obs)
                    if dist < EPS:
                        dist = EPS
                    if dist < (OBSTACLE_MIN_DIST + SAFE_MARGIN):
                        overlap_with_other = True
                        break
                if overlap_with_other:
                    continue
            
                obstacle = (
                    np.clip(x, EPS, MAP_SIZE - EPS),
                    np.clip(y, EPS, MAP_SIZE - EPS)
                )
                obstacles.append(obstacle)
                break
        return obstacles

    
    def _get_observation(self, agent):
        x, y = self.positions[agent]
        # 强制裁剪到地图内部，留更大安全边际
        x = np.clip(x, 1.0, MAP_SIZE - 1.0)  # 避免接近0或MAP_SIZE
        y = np.clip(y, 1.0, MAP_SIZE - 1.0)
        
        obs = [x, y, CENTER_X, CENTER_Y]
        
        # 最近敌人位置（确保坐标有效）
        enemies = [a for a in (self.blue_agents if agent.startswith('red') else self.red_agents) if a in self.agents]
        if enemies:
            min_dist = float('inf')
            nearest_enemy = (0.0, 0.0)
            for enemy in enemies:
                ex, ey = self.positions[enemy]
                ex = np.clip(ex, 1.0, MAP_SIZE - 1.0)
                ey = np.clip(ey, 1.0, MAP_SIZE - 1.0)
                dx = x - ex
                dy = y - ey
                dist = math.hypot(dx, dy)
                if dist < 1e-3:  # 更大的防零阈值
                    dist = 1e-3
                if dist < min_dist:
                    min_dist = dist
                    nearest_enemy = (ex, ey)
            obs.extend(nearest_enemy)
        else:
            obs.extend([CENTER_X, CENTER_Y])  # 用基地位置替代无效值
        
        # 障碍物位置（确保坐标有效）
        for (ox, oy) in self.obstacles:
            ox_clipped = np.clip(ox, 1.0, MAP_SIZE - 1.0)
            oy_clipped = np.clip(oy, 1.0, MAP_SIZE - 1.0)
            obs.extend([ox_clipped, oy_clipped])

        # 所有红方的位置与速度（为保证维度统一，对红蓝双方都加入该信息）
        for red in self.red_agents:
            if red in self.positions and red in self.velocities:
                rx, ry = self.positions[red]
                rvx, rvy = self.velocities[red]
            else:
                rx, ry, rvx, rvy = CENTER_X, CENTER_Y, 0.0, 0.0
            # 裁剪到合理范围
            rx = np.clip(rx, 1.0, MAP_SIZE - 1.0)
            ry = np.clip(ry, 1.0, MAP_SIZE - 1.0)
            rvx = float(np.clip(rvx, -MAX_SPEED, MAX_SPEED))
            rvy = float(np.clip(rvy, -MAX_SPEED, MAX_SPEED))
            obs.extend([rx, ry, rvx, rvy])
        
        # 确保观测值长度和数值安全（目标长度24）
        target_dim = 24
        obs_np = np.array(obs, dtype=np.float32)
        if obs_np.shape[0] < target_dim:
            obs_np = np.pad(obs_np, (0, target_dim - obs_np.shape[0]), mode='constant', constant_values=CENTER_X)
        elif obs_np.shape[0] > target_dim:
            obs_np = obs_np[:target_dim]
        
        # 终极异常替换
        obs_np = np.nan_to_num(
            obs_np,
            nan=CENTER_X,
            posinf=MAP_SIZE - 1.0,
            neginf=1.0
        )
        return obs_np
