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
        # Disabled by default? We'll enable by default with modest grid, can be turned off via BF_COVERAGE_ENABLE=0.
        self._coverage_enable = str(os.environ.get("BF_COVERAGE_ENABLE", "1")).lower() in ["1","true","yes"]
        try:
            self._coverage_grid = int(float(os.environ.get("BF_COVERAGE_GRID", 64)))
        except Exception:
            self._coverage_grid = 64
        self._coverage_pts = None  # shape [K,2] points inside protection circle
        self._coverage_den = 0     # number of points inside protection circle
        self._coverage_radius = float(BLUE_RADIUS + RED_RADIUS + ATTACK_DISTANCE)
        # Per-episode accumulators
        self._ep_coverage_sum = 0.0
        self._ep_coverage_count = 0
        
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
        # (Re)build coverage grid points once per episode if enabled
        if self._coverage_enable:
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
        """Precompute raster points inside the protection circle for coverage approximation."""
        N = max(8, int(self._coverage_grid))
        # Uniform grid over protection circle bounding box
        radius = PROTECTION_RADIUS
        xmin = CENTER_X - radius
        xmax = CENTER_X + radius
        ymin = CENTER_Y - radius
        ymax = CENTER_Y + radius
        # Center points of grid cells
        xs = np.linspace(xmin, xmax, N, dtype=np.float32)
        ys = np.linspace(ymin, ymax, N, dtype=np.float32)
        xx, yy = np.meshgrid(xs, ys, indexing='xy')
        dx = xx - CENTER_X
        dy = yy - CENTER_Y
        mask = (dx*dx + dy*dy) <= (radius*radius)
        pts = np.stack([xx[mask], yy[mask]], axis=1)
        self._coverage_pts = pts  # shape [K,2]
        self._coverage_den = int(pts.shape[0])

    def _compute_coverage_fraction(self):
        """Compute union coverage of blue capture ranges over precomputed protection points."""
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
