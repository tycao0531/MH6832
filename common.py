"""Shared model for MH6832 Assignment 1: binomial market, wealth grid, portfolio menu,
exact transition law (direct enumeration of the 2^d return outcomes) and exact policy evaluation.

All three tasks import from this file so that the market, grid and menu are identical.
"""
import itertools
import os

import numpy as np

# ----------------------------------------------------------------------------------------
# Market: d = 10 independent binomial stocks with constant parameters
# Stocks 0-4: low volatility (+8% / -6%);  stocks 5-9: high volatility (+20% / -15%)
# ----------------------------------------------------------------------------------------
D_STOCKS = 10
R_UP = np.array([0.08] * 5 + [0.20] * 5)
R_DN = np.array([-0.06] * 5 + [-0.15] * 5)
P_UP = np.array([0.50, 0.52, 0.54, 0.56, 0.58, 0.49, 0.51, 0.53, 0.55, 0.57])  # pairwise distinct
assert len(set(P_UP)) == D_STOCKS and np.all(R_UP > 0) and np.all((R_DN > -1) & (R_DN < 0))

# ----------------------------------------------------------------------------------------
# Wealth grid and absorbing states
# ----------------------------------------------------------------------------------------
L, H, X0 = 80, 120, 100
GRID = np.arange(L, H, 1)          # {80, 81, ..., 119}: whole-dollar grid, g0 = L
N_GRID = len(GRID)
LOW, HIGH = N_GRID, N_GRID + 1     # indices of the two absorbing states
IDX_X0 = int(np.where(GRID == X0)[0][0])

# ----------------------------------------------------------------------------------------
# Preferences / discounting (fixed across tasks)
# ----------------------------------------------------------------------------------------
ALPHA = 0.01   # CARA coefficient
GAMMA = 0.95   # weekly discount factor


def utility(y):
    return 1.0 - np.exp(-ALPHA * np.asarray(y, dtype=float))


# ----------------------------------------------------------------------------------------
# Finite portfolio menu (dollar amounts per stock)
# ----------------------------------------------------------------------------------------
def _vec(weights):
    v = np.zeros(D_STOCKS)
    for i, w in weights.items():
        v[i] = w
    return v


def build_menu():
    menu = []
    for k in (50, 80):                           # best low-vol stock only
        menu.append((f"safe{k}", _vec({4: k})))
    for k in (80,):                              # equal-dollar low-vol basket
        menu.append((f"lowB{k}", _vec({i: k / 5 for i in range(5)})))
    for k in (30, 60, 100):                      # best high-vol stock only
        menu.append((f"risky{k}", _vec({9: k})))
    for k in (60, 110):                          # equal-dollar high-vol basket
        menu.append((f"highB{k}", _vec({i: k / 5 for i in range(5, 10)})))
    for k in (100,):                             # equal-dollar all-stock basket
        menu.append((f"all{k}", _vec({i: k / 10 for i in range(10)})))
    names = [m[0] for m in menu]
    A = np.vstack([m[1] for m in menu])
    return names, A


ACTION_NAMES, ACTIONS = build_menu()
N_ACT = len(ACTION_NAMES)
COST = ACTIONS.sum(axis=1)                        # b(a)
assert np.all(ACTIONS >= 0) and np.all(COST > 0) and COST.min() <= L
FEASIBLE = COST[None, :] <= GRID[:, None] + 1e-12  # (N_GRID, N_ACT) mask: b(a) <= x

# ----------------------------------------------------------------------------------------
# Exact law of Z by enumerating the 2^d outcomes
# ----------------------------------------------------------------------------------------
_bits = np.array(list(itertools.product([1, 0], repeat=D_STOCKS)), dtype=bool)  # 1 = up
Z_OUT = np.where(_bits, R_UP, R_DN)                                             # (2^d, d)
P_OUT = np.prod(np.where(_bits, P_UP, 1 - P_UP), axis=1)                        # (2^d,)
assert abs(P_OUT.sum() - 1) < 1e-12

PNL = Z_OUT @ ACTIONS.T          # (2^d, N_ACT): a . Z for each outcome
MEAN_PNL = P_OUT @ PNL
VAR_PNL = P_OUT @ PNL ** 2 - MEAN_PNL ** 2


def project(y):
    """Phi_G: map pre-projection wealth y to a state index (grid index, LOW or HIGH)."""
    y = np.asarray(y, dtype=float)
    idx = np.floor(y + 1e-9).astype(int) - L
    idx = np.where(y < L, LOW, idx)
    idx = np.where(y >= H, HIGH, idx)
    return idx


def build_model():
    """Return P (N_GRID, N_ACT, N_GRID+2) and expected reward R (N_GRID, N_ACT).
    Infeasible pairs have P = 0 and R = -inf (never chosen)."""
    P = np.zeros((N_GRID, N_ACT, N_GRID + 2))
    R = np.full((N_GRID, N_ACT), -np.inf)
    for s, x in enumerate(GRID):
        for a in range(N_ACT):
            if not FEASIBLE[s, a]:
                continue
            y = x + PNL[:, a]
            R[s, a] = P_OUT @ utility(y)
            np.add.at(P[s, a], project(y), P_OUT)
    return P, R


P_MODEL, R_MODEL = build_model()
P_GRID = P_MODEL[:, :, :N_GRID]   # transitions among non-terminal states (terminal values = 0)


def q_from_v(v):
    """Q(x,a) = E[U(Y) + gamma v(Phi(Y))], with v = 0 on Low/High; -inf if infeasible."""
    return R_MODEL + GAMMA * P_GRID @ v


def evaluate_policy(pi):
    """Exact v_pi on the grid for a (possibly stochastic) policy pi of shape (N_GRID, N_ACT)."""
    pi = np.asarray(pi, dtype=float)
    assert np.all(pi[~FEASIBLE] == 0), "policy puts mass on infeasible actions"
    r_pi = np.sum(pi * np.where(FEASIBLE, R_MODEL, 0.0), axis=1)
    P_pi = np.einsum("sa,sat->st", pi, P_GRID)
    return np.linalg.solve(np.eye(N_GRID) - GAMMA * P_pi, r_pi)


def deterministic_pi(g):
    pi = np.zeros((N_GRID, N_ACT))
    pi[np.arange(N_GRID), g] = 1.0
    return pi


def eps_greedy_pi(g, eps):
    nfeas = FEASIBLE.sum(axis=1, keepdims=True)
    pi = FEASIBLE * (eps / nfeas)
    pi[np.arange(N_GRID), g] += 1 - eps
    return pi


def high_reachable():
    """Check High is reachable from x0 with positive probability under some admissible policy."""
    reach = np.zeros(N_GRID + 2, bool)
    reach[IDX_X0] = True
    for _ in range(N_GRID + 2):
        new = reach.copy()
        for s in np.where(reach[:N_GRID])[0]:
            new |= (P_MODEL[s][FEASIBLE[s]] > 0).any(axis=0)
        if (new == reach).all():
            break
        reach = new
    return bool(reach[HIGH])


def out_dir(*parts):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", *parts)
    os.makedirs(os.path.dirname(path) if os.path.splitext(path)[1] else path, exist_ok=True)
    return path


def describe():
    lines = [f"d={D_STOCKS}, grid {L}..{H-1} (step 1), x0={X0}, alpha={ALPHA}, gamma={GAMMA}",
             f"|D|={N_ACT}, High reachable from x0: {high_reachable()}"]
    ia, ib = ACTION_NAMES.index("risky60"), ACTION_NAMES.index("safe50")
    lines.append(f"Nontrivial pair at x0: risky60 E={MEAN_PNL[ia]:.3f} Var={VAR_PNL[ia]:.2f} vs "
                 f"safe50 E={MEAN_PNL[ib]:.3f} Var={VAR_PNL[ib]:.2f}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe())
    for n, m, v, c in zip(ACTION_NAMES, MEAN_PNL, VAR_PNL, COST):
        print(f"{n:8s} cost={c:6.1f} E[a.Z]={m:7.3f} Var={v:8.3f}")
