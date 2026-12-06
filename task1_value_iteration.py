"""Task 1: value iteration with the optimal Bellman operator under the known market law.
Produces outputs/figures/fig1_value_iteration.{pdf,png} and outputs/results/task1.json."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common as C

ETA = 1e-8  # stopping tolerance on the sup-norm change


def value_iteration(eta=ETA, max_sweeps=100_000):
    v = np.zeros(C.N_GRID)                       # v_0 = 0, terminal values kept at 0
    trace = [v[C.IDX_X0]]
    for k in range(1, max_sweeps + 1):
        v_new = C.q_from_v(v).max(axis=1)        # (B_* v)(x) = max_{a in A(x)} E[U(Y) + gamma v(Phi(Y))]
        trace.append(v_new[C.IDX_X0])
        diff = np.max(np.abs(v_new - v))
        v = v_new
        if diff <= eta:
            break
    q = C.q_from_v(v)
    greedy = q.argmax(axis=1)                    # ties -> lowest menu index
    return v, greedy, np.array(trace), k, diff


def main():
    print(C.describe())
    v, greedy, trace, sweeps, diff = value_iteration()
    a0 = C.ACTION_NAMES[greedy[C.IDX_X0]]
    print(f"VI converged in {sweeps} sweeps (last change {diff:.2e}); v(x0)={v[C.IDX_X0]:.6f}; greedy at x0: {a0}")

    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.plot(np.arange(len(trace)), trace, color="#1f4e79", lw=1.6)
    ax.axhline(v[C.IDX_X0], color="grey", ls="--", lw=0.8)
    ax.set_xlabel("sweep $k$")
    ax.set_ylabel(r"$v_k(x_0)$")
    ax.set_title(f"Value iteration from $x_0={C.X0}$ ($\\eta=10^{{-8}}$)", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(C.out_dir("figures", f"fig1_value_iteration.{ext}"), dpi=200)

    res = {"sweeps": int(sweeps), "eta": ETA, "last_change": float(diff),
           "v_x0": float(v[C.IDX_X0]), "greedy_x0": a0,
           "v": v.tolist(), "greedy": [C.ACTION_NAMES[i] for i in greedy]}
    with open(C.out_dir("results", "task1.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("policy by wealth:", {int(x): C.ACTION_NAMES[g] for x, g in zip(C.GRID, greedy)})


if __name__ == "__main__":
    main()
