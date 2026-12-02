"""
Beyond the Tags: does the HIDDEN memory cause the age effect?
Abri Kruger, 2026  (professor's next step 1)

Old and young groups differ in their visible reading state r only slightly; they differ mainly in
hidden memory variables. This test holds the visible state and the geometry fixed and moves only
the hidden variables between groups:

  consolidation model   hidden = consolidation c and its running average a (ra in the code)
  mark model            hidden = chromatin-style marks M

For each development setup, a group is built cell by cell as (visible r from one group, hidden
variables from another). Every condition uses the same mask, the same partner group and the same
run seed, so the only thing that differs is the hidden state.

Each group is tested on both sides of the interaction:
  resistance = time for the group to cross the losing threshold when the tilt is against it
               (graft: absorption, tilt -0.001; host: takeover, tilt +0.001)
  influence  = time for the group to win when the tilt is in its favour
               (graft: takeover, tilt +0.001; host: absorption, tilt -0.001)
Thresholds as in the main study: graft-style share < 0.32 = absorbed, > 0.82 = takeover.
Every result reports how many of the 20 runs crossed, then the mean +/- SD time of those that did.

Prediction if hidden memory is the cause: the outcome follows the hidden variables, not the
visible state. E.g. a young visible graft with old hidden memory behaves like an old graft.

CLI: python hidden_memory_swap.py [consolidation | marks | all]
Requires beyond_the_tags_sim.py in the same folder.
"""
import numpy as np
from beyond_the_tags_sim import (LO, HI, MID, make_params, develop, square_mask, graft,
                                 time_to_outcome, develop_marks, time_marks)

DEV_SEEDS = (101, 102, 103)          # three independently developed sets of tissues
RUN_SEED = 7
TILT = {"against graft": -0.001, "for graft": +0.001}

def fmt(x, runs):
    n = int((~np.isnan(x)).sum())
    if n == 0:
        return f"0/{runs} crossed"
    return f"{n:2d}/{runs} crossed, {np.nanmean(x):6.0f} +/- {np.nanstd(x):3.0f}"

def visible_gap(A, B):
    """How different the visible states are: mean |r_A - r_B| and the two SDs."""
    return float(np.abs(A[0].mean() - B[0].mean())), float(A[0].std()), float(B[0].std())


# ---------------------------------------------------------------- consolidation model
def build(vis, hid_c, hid_a):
    return (vis[0].copy(), hid_c.copy(), hid_a.copy())

def conditions(young, old):
    """(label, state) pairs: visible r fixed within each block, hidden c / a moved."""
    ry, ro = young[0], old[0]
    zero = np.zeros_like(ry)
    return [
        ("young r | young c, young a  (baseline young)", build(young, young[1], young[2])),
        ("young r | old c,   old a    (old memory in)", build(young, old[1], old[2])),
        ("young r | old c,   young a", build(young, old[1], young[2])),
        ("young r | young c, old a", build(young, young[1], old[2])),
        ("old r   | old c,   old a    (baseline old)", build(old, old[1], old[2])),
        ("old r   | young c, young a  (young memory in)", build(old, young[1], young[2])),
        ("old r   | c reset to 0, old a", build(old, zero, old[2])),
        ("old r   | old c, a reset to current r", build(old, old[1], ro)),
        ("old r   | c reset, a reset", build(old, zero, ro)),
    ]

def run_consolidation(p=None, k=0.05):
    p = make_params() if p is None else p
    m = square_mask(p["L"], 0.64)
    out = {}
    for sd in DEV_SEEDS:
        rng = np.random.default_rng(sd)
        Hy = develop(LO, 500, p, rng); Ho = develop(LO, 4000, p, rng)
        Gy = develop(HI, 500, p, rng); Go = develop(HI, 4000, p, rng)
        res = {"meta": dict(graft_gap=visible_gap(Gy, Go), host_gap=visible_gap(Hy, Ho),
                            c=dict(Gy=Gy[1].mean(), Go=Go[1].mean(), Hy=Hy[1].mean(), Ho=Ho[1].mean()))}
        for side in ("graft", "host"):
            young, old = (Gy, Go) if side == "graft" else (Hy, Ho)
            for label, st in conditions(young, old):
                for tname, tilt in TILT.items():
                    tissue = graft(Hy, st, m) if side == "graft" else graft(st, Gy, m)
                    a, t = time_to_outcome(tissue, p, np.random.default_rng(RUN_SEED), k, tilt)
                    losing = (side == "graft") == (tilt < 0)
                    res[(side, label, "resistance" if losing else "influence")] = a if tilt < 0 else t
        out[sd] = res
    return out


# ---------------------------------------------------------------- mark model
def mark_conditions(young, old):
    zero = np.zeros_like(young[1])
    return [
        ("young r | young marks  (baseline young)", (young[0].copy(), young[1].copy())),
        ("young r | old marks    (old memory in)", (young[0].copy(), old[1].copy())),
        ("old r   | old marks    (baseline old)", (old[0].copy(), old[1].copy())),
        ("old r   | young marks  (young memory in)", (old[0].copy(), young[1].copy())),
        ("old r   | marks reset to 0", (old[0].copy(), zero)),
    ]

def run_marks(beta=0.004, k=0.05):
    p = make_params(c_grow=0.0, c_decay=0.0)
    m = square_mask(p["L"], 0.64)
    out = {}
    for i, sd in enumerate(DEV_SEEDS):
        Hy = develop_marks(LO, 500, p, beta, sd * 10 + 1); Ho = develop_marks(LO, 4000, p, beta, sd * 10 + 2)
        Gy = develop_marks(HI, 500, p, beta, sd * 10 + 3); Go = develop_marks(HI, 4000, p, beta, sd * 10 + 4)
        res = {"meta": dict(graft_gap=visible_gap(Gy, Go), host_gap=visible_gap(Hy, Ho),
                            M=dict(Gy=Gy[1].mean(), Go=Go[1].mean(), Hy=Hy[1].mean(), Ho=Ho[1].mean()))}
        for side in ("graft", "host"):
            young, old = (Gy, Go) if side == "graft" else (Hy, Ho)
            for label, st in mark_conditions(young, old):
                for tname, tilt in TILT.items():
                    tissue = graft(Hy, st, m) if side == "graft" else graft(st, Gy, m)
                    a, t, _ = time_marks(tissue, p, beta, tilt, seed=RUN_SEED, k=k, steps=8000, every=1)
                    losing = (side == "graft") == (tilt < 0)
                    res[(side, label, "resistance" if losing else "influence")] = a if tilt < 0 else t
        out[sd] = res
    return out


# ---------------------------------------------------------------- printing
def report(out, labels_fn, hidden_name, runs=20):
    first = out[DEV_SEEDS[0]]
    for sd, res in out.items():
        g, h = res["meta"]["graft_gap"], res["meta"]["host_gap"]
        hid = res["meta"][hidden_name]
        print(f"  setup {sd}: visible mean gap old vs young: graft {g[0]:.4f} (SD {g[1]:.4f} / {g[2]:.4f}), "
              f"host {h[0]:.4f};  mean {hidden_name}: " + ", ".join(f"{k} {v:.2f}" for k, v in hid.items()))
    for side in ("graft", "host"):
        for meas in ("resistance", "influence"):
            what = {("graft", "resistance"): "graft LOSING (absorption, tilt -0.001)",
                    ("graft", "influence"): "graft WINNING (takeover, tilt +0.001)",
                    ("host", "resistance"): "host LOSING (takeover, tilt +0.001)",
                    ("host", "influence"): "host WINNING (absorption, tilt -0.001)"}[(side, meta := meas)]
            print(f"  {side.upper()} {meas}: {what}")
            labels = [k[1] for k in first if isinstance(k, tuple) and k[0] == side and k[2] == meas]
            for lab in labels:
                cells = [res[(side, lab, meas)] for res in out.values()]
                pooled = np.concatenate(cells)
                print(f"    {lab:46s} " + " | ".join(fmt(c, runs) for c in cells) + f"  || pooled {fmt(pooled, 3 * runs)}")

if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("consolidation", "all"):
        print("CONSOLIDATION MODEL: hidden = c and running average a; columns = setups " + ", ".join(map(str, DEV_SEEDS)))
        report(run_consolidation(), conditions, "c")
    if which in ("marks", "all"):
        print("MARK MODEL (beta 0.004, consolidation off): hidden = marks M; columns = setups " + ", ".join(map(str, DEV_SEEDS)))
        report(run_marks(), mark_conditions, "M")
