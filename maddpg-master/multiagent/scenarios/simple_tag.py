import numpy as np
from multiagent.core import World, Agent, Landmark
from multiagent.scenario import BaseScenario


class Scenario(BaseScenario):
    def make_world(self):
        world = World()
        # set any world properties first
        world.dim_c = 2
        num_good_agents = 3
        num_adversaries = 3
        num_agents = num_adversaries + num_good_agents
        num_landmarks = 5
        # add agents
        world.agents = [Agent() for i in range(num_agents)]
        for i, agent in enumerate(world.agents):
            agent.name = 'agent %d' % i
            agent.collide = True
            agent.silent = True
            agent.adversary = True if i < num_adversaries else False
            agent.removed = False
            agent.size = 0.075 if agent.adversary else 0.05
            agent.accel = 3.0 if agent.adversary else 4.0
            #agent.accel = 20.0 if agent.adversary else 25.0
            agent.max_speed = 1.0 if agent.adversary else 1.3

        # keep a stable list so removed agents can be restored on reset
        world._initial_agents = list(world.agents)

        # add a non-movable green base in the center (treated as a landmark)
        base = Landmark()
        base.name = 'base'
        base.collide = True
        base.movable = False
        base.size = 0.1
        base.boundary = False
        # add landmarks
        world.landmarks = [Landmark() for i in range(num_landmarks)] + [base]
        for i, landmark in enumerate(world.landmarks):
            if not hasattr(landmark, 'name') or landmark.name is None:
                landmark.name = 'landmark %d' % i
            if landmark.name != 'base':
                landmark.collide = True
                landmark.movable = False
                landmark.size = 0.05
                landmark.boundary = False
        # make initial conditions
        self.reset_world(world)
        return world


    def reset_world(self, world):
        # restore all agents removed in previous episodes
        if hasattr(world, '_initial_agents'):
            world.agents = list(world._initial_agents)
        # random properties for agents
        for i, agent in enumerate(world.agents):
            # color fix: good(red) vs adversary(blue)
            agent.color = np.array([0.85, 0.35, 0.35]) if not agent.adversary else np.array([0.35, 0.35, 0.85])
            agent.removed = False
            # random properties for landmarks
        for i, landmark in enumerate(world.landmarks):
            if landmark.name == 'base':
                landmark.color = np.array([0.35, 0.85, 0.35])
            else:
                landmark.color = np.array([0.25, 0.25, 0.25])
        # place landmarks (non-overlapping) and base
        placed = []
        base = self.base(world)
        if base is not None:
            base.state.p_pos = np.zeros(world.dim_p)
            base.state.p_vel = np.zeros(world.dim_p)
            placed.append(base)
        for i, landmark in enumerate(world.landmarks):
            if landmark.boundary:
                continue
            if landmark.name == 'base':
                continue
            # obstacle de-overlap logic
            while True:
                candidate = np.random.uniform(-0.9, +0.9, world.dim_p)
                ok = True
                # no overlap with base
                if base is not None and base.state.p_pos is not None:
                    if self._is_overlap_pos(candidate, landmark.size, base.state.p_pos, base.size):
                        ok = False
                if ok:
                    # no overlap with other landmarks
                    for other in placed:
                        if self._is_overlap_pos(candidate, landmark.size, other.state.p_pos, other.size):
                            ok = False
                            break
                if ok:
                    landmark.state.p_pos = candidate
                    landmark.state.p_vel = np.zeros(world.dim_p)
                    placed.append(landmark)
                    break

        # set random initial states for agents after landmarks placed (avoid overlap)
        for agent in world.agents:
            while True:
                candidate = np.random.uniform(-1, +1, world.dim_p)
                ok = True
                if base is not None and base.state.p_pos is not None:
                    if self._is_overlap_pos(candidate, agent.size, base.state.p_pos, base.size):
                        ok = False
                if ok:
                    for lm in world.landmarks:
                        if lm.boundary:
                            continue
                        if lm.state.p_pos is None:
                            continue
                        if self._is_overlap_pos(candidate, agent.size, lm.state.p_pos, lm.size):
                            ok = False
                            break
                if ok:
                    agent.state.p_pos = candidate
                    agent.state.p_vel = np.zeros(world.dim_p)
                    agent.state.c = np.zeros(world.dim_c)
                    break

    def base(self, world):
        for landmark in world.landmarks:
            if getattr(landmark, 'name', None) == 'base':
                return landmark
        return None

    def done(self, agent, world):
        # removal is handled once per step by env.removal_callback
        base = self.base(world)
        if base is None:
            return False
        # if all good agents removed, episode can end
        if len(self.good_agents(world)) == 0:
            return True
        for good in self.good_agents(world):
            if self.is_collision(good, base):
                return True
        return False


    def benchmark_data(self, agent, world):
        # returns data for benchmarking purposes
        info = {}
        if agent.adversary:
            collisions = 0
            for a in self.good_agents(world):
                if self.is_collision(a, agent):
                    collisions += 1
            info["collisions"] = collisions

            # Count adversary collisions with obstacles (landmarks excluding the base).
            obs_collisions = 0
            for lm in world.landmarks:
                if getattr(lm, "boundary", False):
                    continue
                if getattr(lm, "name", None) == "base":
                    continue
                if self.is_collision(agent, lm):
                    obs_collisions += 1
            info["obstacle_collisions"] = obs_collisions
            return info

        info["collisions"] = 0
        info["obstacle_collisions"] = 0
        return info


    def is_collision(self, agent1, agent2):
        delta_pos = agent1.state.p_pos - agent2.state.p_pos
        dist = np.sqrt(np.sum(np.square(delta_pos)))
        dist_min = agent1.size + agent2.size
        return True if dist < dist_min else False

    def _is_overlap_pos(self, pos_a, size_a, pos_b, size_b):
        # obstacle de-overlap check
        delta_pos = pos_a - pos_b
        dist = np.sqrt(np.sum(np.square(delta_pos)))
        dist_min = size_a + size_b
        return dist < dist_min

    # return all agents that are not adversaries
    def good_agents(self, world):
        return [agent for agent in world.agents if (not agent.adversary) and (not getattr(agent, 'removed', False))]

    # return all adversarial agents
    def adversaries(self, world):
        return [agent for agent in world.agents if agent.adversary and (not getattr(agent, 'removed', False))]


    def reward(self, agent, world):
        # apply soft boundary constraint each step
        self._apply_soft_boundary(world)
        # if agent already removed, no reward
        if getattr(agent, 'removed', False):
            return 0.0
        return self.adversary_reward(agent, world) if agent.adversary else self.agent_reward(agent, world)

    def agent_reward(self, agent, world):
        # Good agents: try to attack the base (collide with the green base)
        rew = 0
        adversaries = self.adversaries(world)
        base = self.base(world)
        eps = 1e-8

        if getattr(agent, 'removed', False):
            return 0

        if base is not None:
            # shaping: encourage approaching the base
            dist = np.sqrt(np.maximum(np.sum(np.square(agent.state.p_pos - base.state.p_pos)), eps))
            rew -= 0.5 * dist
            # success reward: attack succeeds when colliding with base
            if self.is_collision(agent, base):
                rew += 50

        # penalty if caught by adversaries
        if agent.collide:
            for a in adversaries:
                if self.is_collision(a, agent):
                    rew -= 10

        # agents are penalized for exiting the screen, so that they can be caught by the adversaries
        def bound(x):
            if x < 0.9:
                return 0
            if x < 1.0:
                return (x - 0.9) * 10
            exp_in = np.clip(2 * x - 2, -10.0, 10.0)
            return min(np.exp(exp_in), 10)
        for p in range(world.dim_p):
            x = abs(agent.state.p_pos[p])
            rew -= bound(x)

        return float(np.clip(rew, -1000.0, 1000.0))

    def adversary_reward(self, agent, world):
        # Adversaries: protect the base by preventing good agents from reaching it
        rew = 0
        goods = self.good_agents(world)
        adversaries = self.adversaries(world)
        base = self.base(world)
        eps = 1e-8

        if getattr(agent, 'removed', False):
            return 0

        # reward for catching good agents (same as original)
        if agent.collide:
            for good in goods:
                for adv in adversaries:
                    if self.is_collision(good, adv):
                        rew += 10

        if base is not None:
            # penalize if any good reaches the base
            for good in goods:
                if self.is_collision(good, base):
                    rew -= 50
            # shaping: encourage adversaries to stay near the base
            dist = np.sqrt(np.maximum(np.sum(np.square(agent.state.p_pos - base.state.p_pos)), eps))
            rew -= 0.1 * dist

        return float(np.clip(rew, -1000.0, 1000.0))

    def observation(self, agent, world):
        # apply boundary and removal to keep observations consistent
        self._apply_soft_boundary(world)
        if getattr(agent, 'removed', False):
            # return fixed-length zero obs for removed agents
            obs_dim = len(self._build_observation(agent, world))
            return np.zeros(obs_dim)
        # get positions of all entities in this agent's reference frame
        obs = self._build_observation(agent, world)
        # one-time dimension print for debugging
        if not hasattr(self, '_printed_obs_dim'):
            self._printed_obs_dim = True
            print('obs_dim:', len(obs))
        return obs

    def _apply_soft_boundary(self, world):
        # soft boundary constraint: clamp position and zero out velocity when hitting boundary
        # keeps agents in view without hard "sticking"
        boundary = 1.0
        for agent in world.agents:
            if agent.state.p_pos is None:
                continue
            for i in range(world.dim_p):
                limit = boundary - agent.size
                if agent.state.p_pos[i] > limit:
                    agent.state.p_pos[i] = limit
                    agent.state.p_vel[i] = 0.0
                elif agent.state.p_pos[i] < -limit:
                    agent.state.p_pos[i] = -limit
                    agent.state.p_vel[i] = 0.0

    def process_removals(self, world):
        # removal logic (called once per step by environment)
        base = self.base(world)
        to_remove = []
        for good in self.good_agents(world):
            # success: collide with base
            if base is not None and self.is_collision(good, base):
                to_remove.append(good)
                continue
            # captured: collide with any adversary
            for adv in self.adversaries(world):
                if self.is_collision(good, adv):
                    to_remove.append(good)
                    break
        if to_remove:
            for g in to_remove:
                g.removed = True
                # move off-screen and freeze
                g.state.p_pos = np.array([100.0, 100.0])
                g.state.p_vel = np.zeros(world.dim_p)
        return to_remove

    def _build_observation(self, agent, world):
        # get positions of all entities in this agent's reference frame
        entity_pos = []
        for entity in world.landmarks:
            if not entity.boundary:
                entity_pos.append(entity.state.p_pos - agent.state.p_pos)
        # communication of all other agents
        other_pos = []
        other_vel = []
        for other in world.agents:
            if other is agent:
                continue
            if getattr(other, 'removed', False):
                # fixed-size zero placeholder for removed agents
                other_pos.append(np.zeros(world.dim_p))
                if not other.adversary:
                    other_vel.append(np.zeros(world.dim_p))
            else:
                other_pos.append(other.state.p_pos - agent.state.p_pos)
                if not other.adversary:
                    other_vel.append(other.state.p_vel)
        return np.concatenate([agent.state.p_vel] + [agent.state.p_pos] + entity_pos + other_pos + other_vel)
