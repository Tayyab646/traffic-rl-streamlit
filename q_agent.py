import numpy as np
from traffic_env import PHASES, MIN_GREEN, N_STATES, NEXT, decode


class QAgent:
    def __init__(self, alpha=0.1, gamma=0.9, epsilon=1.0):
        self.Q = np.zeros((N_STATES, 2))
        self.N = np.zeros((N_STATES, 2), dtype=int)
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon

    def act(self, s, explore=True):
        if s % 5 in (0, 4):
            return 0
        if s % 5 == 3:
            return 1
        if explore and np.random.random() < self.epsilon:
            return int(np.random.randint(2))
        if self.N[s].sum() == 0:
            levels, g = decode(s)
            return int(levels[0] == 0 or (g == 2 and max(levels[1:]) > levels[0]))
        return int(self.Q[s, 1] > self.Q[s, 0])

    def update(self, s, a, r, s2):
        g = s2 % 5
        future = self.Q[s2].max() if g in (1, 2) else self.Q[s2, int(g == 3)]
        self.Q[s, a] += self.alpha * (r + self.gamma * future - self.Q[s, a])
        self.N[s, a] += 1

    def save(self, path):
        np.savez(path, Q=self.Q, N=self.N)

    def load(self, path):
        with np.load(path) as data:
            q, n = data["Q"], data["N"]
            if q.shape != (N_STATES, 2) or n.shape != q.shape:
                raise ValueError("Please use a four-approach Q-table.")
            self.Q, self.N = q, n


def explain(q, phase, green_t, yellow, action):
    current, following = PHASES[phase], PHASES[NEXT[phase]]
    if yellow:
        return f"{current} is clearing. All incoming cars wait until {following} gets green."
    if green_t < MIN_GREEN:
        return f"{current} stays green for at least {MIN_GREEN} seconds."
    choice = f"Started yellow on {current} before opening {following}" if action else f"Kept {current} green"
    return f"{choice}. Waiting on {current}: {q[phase]}. Waiting on {following}: {q[NEXT[phase]]}."
