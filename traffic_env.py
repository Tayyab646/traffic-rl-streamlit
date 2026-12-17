import numpy as np
import gymnasium as gym
from gymnasium import spaces

DIRS = ["North", "South", "East", "West"]
PHASES = DIRS
NEXT = (2, 3, 1, 0)  # N -> E -> S -> W -> N
MOVES = ("Left", "Straight", "Right")
DENSITY = {"low": 0.04, "medium": 0.075, "high": 0.11}
MIN_GREEN, MAX_GREEN, YELLOW, FIXED_GREEN, EP_LEN = 4, 35, 3, 15, 300
N_STATES = 4 ** 4 * 5
PASS_BONUS, SWITCH_PENALTY = 2.0, 3.0


def exit_dir(d, move):
    return (NEXT[d], d ^ 1, NEXT[d] ^ 1)[MOVES.index(move)]


def decode(s):
    n, g = divmod(int(s), 5)
    return [(n // k) % 4 for k in (64, 16, 4, 1)], g


def fixed_action(env):
    return int(env.yellow == 0 and env.green_t >= FIXED_GREEN)


class TrafficEnv(gym.Env):
    def __init__(self, density="medium", ep_len=EP_LEN, seed=None):
        self.density, self.ep_len = density, ep_len
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Discrete(N_STATES)
        self.reset(seed=seed)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.seed_used = seed if seed is not None else int(self.np_random.integers(10 ** 9))
        self.rng = np.random.default_rng(self.seed_used)
        self.routes = np.random.default_rng([self.seed_used, 1])
        self.w = self.rng.uniform(0.5, 1.5, 4)
        self.q, self.times, self.crossing, self.vlog = [0] * 4, [[] for _ in range(4)], [], []
        self.phase = self.green_t = self.yellow = 0
        self.t = self.arrived = self.passed = self.switches = self.wait_sum = 0
        return self.state(), {}

    def state(self):
        # Rotate the four queues so all approaches share the same policy.
        d, n = self.phase, 0
        for _ in range(4):
            q = self.q[d]
            n = n * 4 + (0 if not q else 1 if q <= 2 else 2 if q <= 5 else 3)
            d = NEXT[d]
        g = (4 if self.yellow else 0 if self.green_t < MIN_GREEN else
             1 if self.green_t < 12 else 2 if self.green_t < MAX_GREEN else 3)
        return n * 5 + g

    def mask(self, action):
        if self.yellow or self.green_t < MIN_GREEN:
            return 0
        return 1 if self.green_t >= MAX_GREEN else action

    def step(self, action):
        action = self.mask(action)
        sw, p0 = 0, self.passed
        if self.yellow:
            self.yellow -= 1
            if not self.yellow:
                self.phase = NEXT[self.phase]
                self.green_t = 0
        elif action == 1 and self.green_t >= MIN_GREEN:
            self.yellow, sw = YELLOW - 1, 1
            self.switches += 1
        else:
            self.green_t += 1
            if self.t % 2 == 0:
                d = self.phase
                if self.q[d] > 0:
                    self.q[d] -= 1
                    self.passed += 1
                    at, move = self.times[d].pop(0)
                    self.vlog.append((self.passed, DIRS[d], at, self.t, self.t - at,
                                      move, DIRS[exit_dir(d, move)]))
                    self.crossing.append((d, move, 0))
        for d in range(4):
            if self.rng.random() < DENSITY[self.density] * self.w[d]:
                self.add_vehicle(d)
        total = sum(self.q)
        self.wait_sum += total
        self.t += 1
        self.crossing = [(d, m, age + 1) for d, m, age in self.crossing if age < 7]
        wait_r = -total / 5
        bonus = PASS_BONUS * (self.passed - p0)
        pen = -SWITCH_PENALTY * sw
        info = {"wait": wait_r, "bonus": bonus, "switch": pen}
        return self.state(), wait_r + bonus + pen, False, self.t >= self.ep_len, info

    def add_vehicle(self, d, n=1):
        if n > 0:
            self.q[d] += 1
            self.arrived += 1
            move = ("Left", "Straight", "Straight", "Right")[int(self.routes.integers(4))]
            self.times[d].append((self.t, move))
        elif self.q[d] > 0:
            self.q[d] -= 1
            self.arrived -= 1
            self.times[d].pop()

    def metrics(self):
        return {"avg_waiting_time": self.wait_sum / max(1, self.arrived),
                "avg_queue_length": self.wait_sum / max(1, self.t),
                "throughput": self.passed, "signal_switches": self.switches}
