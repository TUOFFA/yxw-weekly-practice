"""六格走廊与无打滑冰湖共用同一个 Q-learning 更新函数。"""
import csv
from pathlib import Path

import gymnasium as gym
import numpy as np

from plotting import plot_results

OUT = Path(__file__).resolve().parent / "results"
ALPHA, GAMMA, EPSILON = 0.5, 0.9, 0.4
TRAIN_SEED, EVAL_SEED = 42, 2026
CHECKPOINTS = (100, 500, 1000)
FIELDS = ["episode", "step", "state", "action", "next_state", "reward",
          "terminated", "truncated", "old", "target", "new"]


def save(name, fields, rows):
    with (OUT / name).open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(rows)


def update(q, s, a, ns, reward, terminated):
    old = q[s, a]
    target = reward if terminated else reward + GAMMA * q[ns].max()
    q[s, a] += ALPHA * (target - old)
    return old, target, q[s, a]


def corridor_step(state, action):
    ns = state + (-1, 1)[action]
    return ns, {0: 2, 5: 8}.get(ns, 0), ns in (0, 5)


def corridor():
    q = np.zeros((6, 2))
    rows = []
    for episode in (1, 2):
        s, step = 1, 0
        while True:
            step += 1
            ns, reward, done = corridor_step(s, 1)
            values = update(q, s, 1, ns, reward, done)
            rows.append([episode, step, s, 1, ns, reward, done, False, *values])
            if done:
                break
            s = ns
    assert len(rows) == 8 and [rows[i][-1] for i in (2, 3, 6)] == [0, 4, 1.8]
    save("corridor.csv", FIELDS, rows)


def lake():
    return gym.make("FrozenLake-v1", map_name="4x4", is_slippery=False)


def greedy(row, rng):
    return int(rng.choice(np.flatnonzero(row == row.max())))


def evaluate(q=None):
    rng = np.random.default_rng(EVAL_SEED)
    wins = 0
    with lake() as env:
        for i in range(100):
            s, _ = env.reset(seed=EVAL_SEED + i)
            route = [s]
            while True:
                a = int(rng.integers(4)) if q is None else greedy(q[s], rng)
                s, reward, done, timeout, _ = env.step(a)
                route.append(s)
                if done or timeout:
                    wins += int(reward)
                    break
            if i == 0:
                first_route = route
    return wins, first_route


def train():
    records = [[0, None, evaluate()[0]]]
    rng = np.random.default_rng(TRAIN_SEED)
    q = np.zeros((16, 4))
    wins, log = [], []
    with lake() as env:
        board = env.unwrapped.desc.astype("U1")
        for episode in range(1, CHECKPOINTS[-1] + 1):
            s, _ = env.reset(seed=TRAIN_SEED if episode == 1 else None)
            step = 0
            while True:
                step += 1
                a = int(rng.integers(4)) if rng.random() < EPSILON else greedy(q[s], rng)
                ns, reward, done, timeout, _ = env.step(a)
                # 超时只结束本局，仍保留下一格的估值。
                values = update(q, s, a, ns, reward, done)
                log.append([episode, step, s, a, ns, reward, done, timeout, *values])
                if done or timeout:
                    wins.append(int(reward))
                    break
                s = ns
            if episode in CHECKPOINTS:
                score, route = evaluate(q)
                records.append([episode, sum(wins[-100:]), score])

    save("updates.csv", FIELDS, log)
    save("success.csv", ["episodes", "last_100_wins", "evaluation_wins_100"], records)
    save("route.csv", ["step", "state"], enumerate(route))
    save("q_table.csv", ["state", "left", "down", "right", "up"],
         ([i, *row] for i, row in enumerate(q)))
    example = next(row for row in log if row[2] == 0 and row[5] == 0 and row[-1] > row[-3])
    plot_results(OUT, board, records, route, example, TRAIN_SEED, EVAL_SEED)
    print(records, route, example)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    corridor()
    train()
