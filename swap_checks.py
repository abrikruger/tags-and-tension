"""Checks for hidden_memory_swap.py:
1. what the 'never absorbed' mark-model runs actually did (undecided vs took over)
2. the same key conditions with a different run seed per setup (independent trajectories)."""
import numpy as np
from beyond_the_tags_sim import LO, HI, make_params, develop, square_mask, graft, time_to_outcome, develop_marks, time_marks
from hidden_memory_swap import DEV_SEEDS, fmt

m = square_mask(20, 0.64); beta = 0.004
q = make_params(c_grow=0.0, c_decay=0.0); p = make_params()

print("CHECK 1: mark model, graft with old marks, tilt -0.001, 8000 steps (setup 101)")
sd = DEV_SEEDS[0]
Hy = develop_marks(LO, 500, q, beta, sd * 10 + 1); Go = develop_marks(HI, 4000, q, beta, sd * 10 + 4)
Gy = develop_marks(HI, 500, q, beta, sd * 10 + 3); Ho = develop_marks(LO, 4000, q, beta, sd * 10 + 2)
for lab, st in (("old r | old marks", Go), ("young r | old marks", (Gy[0].copy(), Go[1].copy()))):
    a, t, share = time_marks(graft(Hy, st, m), q, beta, -0.001, seed=7, steps=8000, every=1)
    print(f"  {lab:20s} absorbed {int((~np.isnan(a)).sum())}/20, took over {int((~np.isnan(t)).sum())}/20, "
          f"undecided {int((np.isnan(a) & np.isnan(t)).sum())}/20, mean graft-style share at 8000: {share:.2f} (start 0.64)")
print("  host side, old marks, tilt +0.001:")
for lab, st in (("old r | old marks", Ho), ("young r | old marks", (Hy[0].copy(), Ho[1].copy()))):
    a, t, share = time_marks(graft(st, Gy, m), q, beta, 0.001, seed=7, steps=8000, every=1)
    print(f"  {lab:20s} absorbed {int((~np.isnan(a)).sum())}/20, took over {int((~np.isnan(t)).sum())}/20, "
          f"undecided {int((np.isnan(a) & np.isnan(t)).sum())}/20, mean graft-style share at 8000: {share:.2f}")

print("CHECK 2: independent run seeds per setup (seed = 500 + setup), key conditions")
for model in ("consolidation", "marks"):
    rows = {}
    for sd in DEV_SEEDS:
        rs = 500 + sd
        if model == "consolidation":
            rng = np.random.default_rng(sd)
            Hy = develop(LO, 500, p, rng); Ho = develop(LO, 4000, p, rng); Gy = develop(HI, 500, p, rng); Go = develop(HI, 4000, p, rng)
            conds = {"graft absorb, young": graft(Hy, Gy, m), "graft absorb, young r + old c,a": graft(Hy, (Gy[0], Go[1], Go[2]), m),
                     "graft absorb, old": graft(Hy, Go, m), "graft absorb, old r + young c,a": graft(Hy, (Go[0], Gy[1], Gy[2]), m)}
            for k_, st in conds.items():
                rows.setdefault(k_, []).append(time_to_outcome(st, p, np.random.default_rng(rs), 0.05, -0.001)[0])
        else:
            Hy = develop_marks(LO, 500, q, beta, sd * 10 + 1); Gy = develop_marks(HI, 500, q, beta, sd * 10 + 3); Go = develop_marks(HI, 4000, q, beta, sd * 10 + 4)
            conds = {"graft takeover, young": graft(Hy, Gy, m), "graft takeover, young r + old marks": graft(Hy, (Gy[0], Go[1]), m),
                     "graft takeover, old": graft(Hy, Go, m), "graft takeover, old r + young marks": graft(Hy, (Go[0], Gy[1]), m)}
            for k_, st in conds.items():
                rows.setdefault(k_, []).append(time_marks(st, q, beta, 0.001, seed=rs, steps=3000, every=1)[1])
    print(f"  {model}:")
    for k_, cells in rows.items():
        print(f"    {k_:38s} " + " | ".join(fmt(c, 20) for c in cells))
