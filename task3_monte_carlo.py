"""Task 3: first-visit Monte Carlo control trained on *sampled* returns.
Three runs: exploring starts (ES) and on-policy eps-greedy with two fixed eps.
Frozen policies are evaluated exactly under the known law (common.evaluate_policy).
Produces outputs/figures/fig3_monte_carlo.{pdf,png}, outputs/results/table2.{tex,csv},
outputs/results/task3.json and outputs/results/pilot_episode_lengths.csv.

Usage:  python task3_monte_carlo.py            (full budget, as reported)
        python task3_monte_carlo.py --quick    (small budget smoke test)
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common as C
from task2_policy_iteration import policy_iteration

M_FORCE = 2              # m consecutive all-down weeks force exit (episode ends at that step)
T_CAP = 500            # truncation: discounted tail <= gamma^500/(1-gamma) ~ 1.5e-10 (see README)
EPSILONS = (0.05, 0.30)
N_EPISODES = 500_000
CHECKPOINTS = [100, 1_000, 10_000, 50_000, 200_000, 500_000]
N_TEST = 10_000
SEED_TRAIN = {"ES": 1, "eps=0.05": 2, "eps=0.3": 3}
SEED_TEST = 2026
SEED_PILOT = 7

FEAS_LIST = [np.where(C.FEASIBLE[s])[0] for s in range(C.N_GRID)]
FEAS_PAIRS = [(s, a) for s in range(C.N_GRID) for a in FEAS_LIST[s]]


class Simulator:
    """Samples weekly returns Z (independent Bernoulli moves per stock) and applies the dynamics."""

    def __init__(self, rng):
        self.rng = rng

    def step(self, s, a):
        up = self.rng.random(C.D_STOCKS) < C.P_UP
        z = np.where(up, C.R_UP, C.R_DN)
        y = C.GRID[s] + C.ACTIONS[a] @ z
        r = float(1.0 - np.exp(-C.ALPHA * y))
        return r, int(C.project(y)), not up.any()


def greedy(q_row, feas):
    """Fixed tie rule: among maximisers pick the lowest menu index."""
    vals = q_row[feas]
    return int(feas[np.argmax(vals)])


def run_episode(sim, policy_fn, s0, a0=None):
    """Returns the trajectory [(s, a, r)], the terminal state and the exit type."""
    traj, s, alldown, t = [], s0, 0, 0
    a = a0
    while True:
        if a is None:
            a = policy_fn(s)
        r, s_next, all_down = sim.step(s, a)
        traj.append((s, a, r))
        t += 1
        alldown = alldown + 1 if all_down else 0
        if s_next >= C.N_GRID:
            return traj, "Low" if s_next == C.LOW else "High"
        if alldown >= M_FORCE:
            return traj, "Forced"
        if t >= T_CAP:
            return traj, "Cap"
        s, a = s_next, None


def first_visit_update(traj, q, n):
    G = 0.0
    returns = [0.0] * len(traj)
    for t in range(len(traj) - 1, -1, -1):
        G = traj[t][2] + C.GAMMA * G
        returns[t] = G
    seen, visited_states = set(), set()
    for t, (s, a, _) in enumerate(traj):
        visited_states.add(s)
        if (s, a) in seen:
            continue
        seen.add((s, a))
        n[s, a] += 1
        q[s, a] += (returns[t] - q[s, a]) / n[s, a]      # sample mean of first-visit returns
    return visited_states


def train(method, eps, n_episodes, checkpoints, seed):
    rng = np.random.default_rng(seed)
    sim = Simulator(rng)
    q = np.zeros((C.N_GRID, C.N_ACT))                     # q_hat_0 = 0
    n = np.zeros((C.N_GRID, C.N_ACT), dtype=np.int64)
    g = np.array([greedy(q[s], FEAS_LIST[s]) for s in range(C.N_GRID)])  # initial policy
    log, lengths = [], []
    exit_counts = {"Low": 0, "High": 0, "Forced": 0, "Cap": 0}

    def act(s):
        if method == "ES" or rng.random() >= eps:
            return int(g[s])
        return int(rng.choice(FEAS_LIST[s]))

    for ep in range(1, n_episodes + 1):
        if method == "ES":
            s0, a0 = FEAS_PAIRS[rng.integers(len(FEAS_PAIRS))]   # uniform over feasible pairs
        else:
            s0, a0 = C.IDX_X0, None
        traj, ex = run_episode(sim, act, s0, a0)
        exit_counts[ex] += 1
        lengths.append(len(traj))
        for s in first_visit_update(traj, q, n):                 # improve only at visited states
            g[s] = greedy(q[s], FEAS_LIST[s])
        if ep in checkpoints:
            pi = C.deterministic_pi(g) if method == "ES" else C.eps_greedy_pi(g, eps)
            v = C.evaluate_policy(pi)
            log.append({"episode": ep, "v_x0": float(v[C.IDX_X0]),
                        "g_x0": C.ACTION_NAMES[g[C.IDX_X0]]})
    return g, q, n, log, np.array(lengths), exit_counts


def test_policy(g, eps, n_test, seed):
    rng = np.random.default_rng(seed)
    sim = Simulator(rng)

    def act(s):
        if eps == 0 or rng.random() >= eps:
            return int(g[s])
        return int(rng.choice(FEAS_LIST[s]))

    exits, weeks = [], []
    for _ in range(n_test):
        traj, ex = run_episode(sim, act, C.IDX_X0)
        exits.append(ex)
        weeks.append(len(traj))
    exits, weeks = np.array(exits), np.array(weeks)
    return {"low": float(np.mean(exits == "Low")), "high": float(np.mean(exits == "High")),
            "forced": float(np.mean(exits == "Forced")), "cap": float(np.mean(exits == "Cap")), "mean_weeks": float(weeks.mean()),
            "se_weeks": float(weeks.std(ddof=1) / np.sqrt(n_test))}


def pilot(n=2000, tag=""):
    """Pilot episode lengths from x0 under a few fixed portfolios (used to size the budgets)."""
    rows = []
    for name in ("safe50", "lowB80", "all100", "highB60", "risky60"):
        g = np.full(C.N_GRID, C.ACTION_NAMES.index(name))
        g = np.where(C.FEASIBLE[np.arange(C.N_GRID), g], g, C.ACTION_NAMES.index("safe50"))
        r = test_policy(g, 0.0, n, SEED_PILOT)
        rows.append((name, r["mean_weeks"], r["low"], r["high"]))
    with open(C.out_dir("results", f"pilot_episode_lengths{tag}.csv"), "w") as f:
        f.write("constant_portfolio,mean_weeks,frac_low,frac_high\n")
        for row in rows:
            f.write("%s,%.2f,%.3f,%.3f\n" % row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small budget smoke test")
    args = ap.parse_args()
    n_ep = 5_000 if args.quick else N_EPISODES
    cps = [100, 1_000, 5_000] if args.quick else CHECKPOINTS
    n_test = 1_000 if args.quick else N_TEST
    tag = "_quick" if args.quick else ""

    t0 = time.time()
    _, v_star, _, _ = policy_iteration()
    v_star_x0 = float(v_star[C.IDX_X0])
    print(f"benchmark v*(x0) = {v_star_x0:.6f} (policy iteration)")
    for row in pilot(500 if args.quick else 2000, tag):
        print("pilot %-8s mean weeks %.1f  Low %.3f  High %.3f" % row)

    runs = {"ES": ("ES", 0.0)}
    for e in EPSILONS:
        runs[f"eps={e:g}"] = ("eps", e)
    results = {}
    for label, (method, eps) in runs.items():
        g, q, n, log, lengths, exits = train(method, eps, n_ep, cps, SEED_TRAIN[label])
        results[label] = {"g": g, "log": log, "eps": eps, "mean_len": float(lengths.mean()), "exits": exits}
        print(f"{label}: trained {n_ep} episodes (mean length {lengths.mean():.1f}); "
              + ", ".join(f"n={c['episode']}: gap={v_star_x0 - c['v_x0']:.4f} [{c['g_x0']}]" for c in log)
              + f"  exits {exits}  [{time.time() - t0:.0f}s]")

    # Figure 3
    fig, ax = plt.subplots(figsize=(5.4, 3.1))
    styles = {"ES": ("#1f4e79", "o"), f"eps={EPSILONS[0]:g}": ("#c55a11", "s"),
              f"eps={EPSILONS[1]:g}": ("#548235", "^")}
    for label, r in results.items():
        xs = [c["episode"] for c in r["log"]]
        ys = [v_star_x0 - c["v_x0"] for c in r["log"]]
        nice = "exploring starts" if label == "ES" else rf"$\varepsilon$-greedy, $\varepsilon={r['eps']:g}$"
        ax.plot(xs, ys, marker=styles[label][1], color=styles[label][0], lw=1.5, ms=4, label=nice)
    ax.set_xscale("log")
    ax.set_xlabel("training episodes $n$")
    ax.set_ylabel(r"$v^*(x_0)-v_{\pi_n}(x_0)$")
    ax.set_title("First-visit MC control: gap to policy-iteration benchmark", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(C.out_dir("figures", f"fig3_monte_carlo{tag}.{ext}"), dpi=200)

    # Table 2: final ES (greedy) vs final eps-greedy (eps = EPSILONS[0], exploration retained)
    e_label = f"eps={EPSILONS[0]:g}"
    t_es = test_policy(results["ES"]["g"], 0.0, n_test, SEED_TEST)
    t_eps = test_policy(results[e_label]["g"], EPSILONS[0], n_test, SEED_TEST)
    g_opt = policy_iteration()[0]
    t_opt = test_policy(g_opt, 0.0, n_test, SEED_TEST)
    table = [("ES (greedy)", results["ES"]["g"], t_es),
             (rf"$\varepsilon$-greedy, $\varepsilon={EPSILONS[0]:g}$", results[e_label]["g"], t_eps),
             ("PI optimum (reference)", g_opt, t_opt)]
    with open(C.out_dir("results", f"table2{tag}.csv"), "w") as f:
        f.write("policy,g(x0),frac_low,frac_high,frac_forced,mean_weeks,se_weeks\n")
        for name, g, t in table:
            f.write(f"{name},{C.ACTION_NAMES[g[C.IDX_X0]]},{t['low']:.4f},{t['high']:.4f},"
                    f"{t['forced']:.4f},{t['mean_weeks']:.2f},{t['se_weeks']:.2f}\n")
    with open(C.out_dir("results", f"table2{tag}.tex"), "w") as f:
        f.write("\\begin{tabular}{l c r r r}\n\\toprule\n")
        f.write(r"Policy (from $x_0$, %d episodes) & $g(x_0)$ & Low exit & High exit & Mean weeks \\" % n_test + "\n\\midrule\n")
        for name, g, t in table:
            f.write(f"{name} & {C.ACTION_NAMES[g[C.IDX_X0]]} & {t['low']:.3f} & {t['high']:.3f} & "
                    f"{t['mean_weeks']:.1f} ({t['se_weeks']:.1f})" + r" \\" + "\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    print(open(C.out_dir("results", f"table2{tag}.csv")).read())

    out = {"v_star_x0": v_star_x0, "n_episodes": n_ep, "checkpoints": cps, "n_test": n_test,
           "M_FORCE": M_FORCE, "seeds_train": SEED_TRAIN, "seed_test": SEED_TEST,
           "runs": {k: {"eps": r["eps"], "mean_train_len": r["mean_len"], "train_exits": r["exits"], "log": r["log"],
                        "final_policy": [C.ACTION_NAMES[i] for i in r["g"]]} for k, r in results.items()},
           "table2": {name: t for name, _, t in table}}
    with open(C.out_dir("results", f"task3{tag}.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
