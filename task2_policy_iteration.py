"""Task 2: policy iteration (exact policy evaluation + greedy improvement, keep current action on ties).
Produces outputs/figures/fig2_policy_iteration.{pdf,png}, outputs/results/table1.{tex,csv},
outputs/results/task2.json (the converged value is the benchmark v* used in Task 3)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common as C
from task1_value_iteration import value_iteration, ETA

TIE_TOL = 1e-10
TABLE_WEALTH = [80, 82, 84, 100, 115, 116, 119]


def initial_policy():
    """Feasible deterministic start: the cheapest portfolio (safe50) at every wealth level."""
    return np.full(C.N_GRID, C.ACTION_NAMES.index("safe50"), dtype=int)


def policy_iteration(max_rounds=1000):
    g = initial_policy()
    policies, values = [g.copy()], []
    for j in range(max_rounds):
        v = C.evaluate_policy(C.deterministic_pi(g))      # exact: solve (I - gamma P_pi) v = r_pi
        values.append(v)
        q = C.q_from_v(v)
        best = q.max(axis=1)
        keep = q[np.arange(C.N_GRID), g] >= best - TIE_TOL  # keep current portfolio in a tie
        g_new = np.where(keep, g, q.argmax(axis=1))
        if np.array_equal(g_new, g):
            return g, v, policies, values
        g = g_new
        policies.append(g.copy())
    raise RuntimeError("policy iteration did not converge")


def main():
    g, v, policies, values = policy_iteration()
    rounds = len(values) - 1
    trace = np.array([vv[C.IDX_X0] for vv in values])
    print(f"PI stable after {rounds} improvement rounds; v*(x0)={v[C.IDX_X0]:.10f}; "
          f"policy at x0: {C.ACTION_NAMES[g[C.IDX_X0]]}")

    # agreement with Task 1
    v_vi, g_vi, _, _, _ = value_iteration()
    err = np.max(np.abs(v_vi - v))
    bound = C.GAMMA * ETA / (1 - C.GAMMA)
    q = C.q_from_v(v)
    diff_states = [int(C.GRID[s]) for s in range(C.N_GRID) if g_vi[s] != g[s]]
    tie_states = [x for x in diff_states
                  if abs(q[x - C.L, g_vi[x - C.L]] - q[x - C.L, g[x - C.L]]) < 1e-6]
    print(f"max|v_VI - v_PI| = {err:.2e} (bound gamma*eta/(1-gamma) = {bound:.1e}); "
          f"different greedy choices at {diff_states} (near-ties: {tie_states})")

    # Figure 2
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.plot(np.arange(len(trace)), trace, "o-", color="#7a1f1f", lw=1.6, ms=4)
    ax.axhline(v[C.IDX_X0], color="grey", ls="--", lw=0.8)
    ax.set_xlabel("policy round $j$")
    ax.set_ylabel(r"$v_{\pi_j}(x_0)$")
    ax.set_title(f"Policy iteration from $x_0={C.X0}$", fontsize=10)
    ax.set_xticks(range(len(trace)))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(C.out_dir("figures", f"fig2_policy_iteration.{ext}"), dpi=200)

    # Table 1: portfolios at every policy round for selected wealth levels
    show = list(range(len(policies)))
    header = ["Round $j$", r"$v_{\pi_j}(x_0)$"] + [f"$x={x}$" for x in TABLE_WEALTH]
    rows = []
    for j in show:
        rows.append([str(j), f"{values[j][C.IDX_X0]:.4f}"] +
                    [C.ACTION_NAMES[policies[j][x - C.L]] for x in TABLE_WEALTH])
    rows.append(["VI (Task 1)", f"{v_vi[C.IDX_X0]:.4f}"] +
                [C.ACTION_NAMES[g_vi[x - C.L]] for x in TABLE_WEALTH])
    with open(C.out_dir("results", "table1.csv"), "w") as f:
        f.write(",".join(h.replace("$", "").replace("\\", "") for h in header) + "\n")
        for r in rows:
            f.write(",".join(r) + "\n")
    with open(C.out_dir("results", "table1.tex"), "w") as f:
        f.write("\\begin{tabular}{l r " + "c" * len(TABLE_WEALTH) + "}\n\\toprule\n")
        f.write(" & ".join(header) + r" \\" + "\n\\midrule\n")
        for i, r in enumerate(rows):
            if i == len(rows) - 1:
                f.write("\\midrule\n")
            f.write(" & ".join(r) + r" \\" + "\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    res = {"rounds": rounds, "v_star_x0": float(v[C.IDX_X0]), "v_star": v.tolist(),
           "policy": [C.ACTION_NAMES[i] for i in g], "trace_x0": trace.tolist(),
           "max_abs_diff_vs_VI": float(err), "vi_error_bound": bound,
           "different_choices_vs_VI": diff_states, "near_tie_states": tie_states}
    with open(C.out_dir("results", "task2.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(open(C.out_dir("results", "table1.csv")).read())


if __name__ == "__main__":
    main()
