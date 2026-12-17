import argparse
import csv
import os
import numpy as np
from traffic_env import TrafficEnv, DENSITY, fixed_action
from q_agent import QAgent


def run_episode(env, agent, seed, learn=False, controller="rl", boost=False):
    s, _ = env.reset(seed=seed)
    if boost:
        for d in range(4):
            k = np.random.randint(12)
            for _ in range(k):
                env.add_vehicle(d)
        env.phase, env.green_t = np.random.randint(4), np.random.randint(16)
        s = env.state()
    total, done = 0.0, False
    while not done:
        a = env.mask(agent.act(s, explore=learn)) if controller == "rl" else fixed_action(env)
        s2, r, _, done, _ = env.step(a)
        total += r
        if learn:
            agent.update(s, a, r, s2)
        s = s2
    return {"total_reward": round(total, 2), **{k: round(v, 2) for k, v in env.metrics().items()}}


def train(agent, episodes, progress=None):
    env, e0, rows = TrafficEnv(), agent.epsilon, []
    for ep in range(episodes):
        agent.epsilon = max(0.05, e0 * 0.995 ** ep)
        env.density = str(np.random.choice(list(DENSITY)))
        m = run_episode(env, agent, np.random.randint(10 ** 9), learn=True, boost=np.random.random() < 0.3)
        rows.append({"episode": ep + 1, "controller": "RL", "density": env.density,
                     "epsilon": round(agent.epsilon, 3), **m})
        if progress:
            progress(ep + 1, episodes)
    return rows


def score(agent):
    env, tot = TrafficEnv("medium", 1000), 0.0
    for d in ("medium", "high"):
        env.density = d
        tot += np.mean([run_episode(env, agent, 9000 + i)["avg_waiting_time"] for i in range(4)])
    return tot


def train_best(alpha, gamma, eps0, episodes, tries=3, progress=None):
    best, best_rows, best_s = None, None, 1e18
    for k in range(tries):
        agent = QAgent(alpha, gamma, eps0)
        cb = (lambda i, n, k=k: progress((k * n + i) / (tries * n))) if progress else None
        rows = train(agent, episodes, cb)
        sc = score(agent)
        if sc < best_s:
            best, best_rows, best_s = agent, rows, sc
    return best, best_rows


def evaluate(agent, runs=20):
    env, rows = TrafficEnv(), []
    for d in DENSITY:
        env.density = d
        for name in ("Fixed-time", "RL"):
            ctl = "rl" if name == "RL" else "fixed"
            ms = [run_episode(env, agent, 5000 + i, controller=ctl) for i in range(runs)]
            rows.append({"density": d, "controller": name,
                         **{k: round(float(np.mean([m[k] for m in ms])), 2) for k in ms[0]}})
    return rows


def save_csv(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--gamma", type=float, default=0.9)
    a = p.parse_args()
    agent, rows = train_best(a.alpha, a.gamma, 1.0, a.episodes)
    os.makedirs("models", exist_ok=True)
    agent.save("models/four_way.npz")
    save_csv(rows, "data/episodes_train.csv")
    res = evaluate(agent)
    save_csv(res, "data/evaluation.csv")
    for r in res:
        print(r)
