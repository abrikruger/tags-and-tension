"""
How Cellular Memory Changes Resistance and Influence in a Model Tissue
Shared tissue model with interchangeable memory mechanisms
Abri Kruger, 2026

Tissue: L x L periodic grid. Each cell has a visible state r and hidden memory.
Two stable states A (r = 0.7) and B (r = 1.3), split at MID = 1.0. A square patch of B cells
(the donor) sits inside an A tissue (the host).

  r <- r + [ -a V'(r) 0.05 + bias + k (neighbour mean - r) + beta M ] / F  +  noise   (noise / F if "inside")
  V'(r) = 4 (r - A)(r - B)(r - MID)

Memory mechanisms (switch on independently):
  rate       F = 1 + c. Consolidation c grows while r stays near its slow running average a
             and decays otherwise (hidden: c and a).
  landscape  F = 1, beta M term. Marks M build toward the cell's current side and tilt the cell
             toward the state it has held (hidden: M).
  none       F = 1, no M term.
  both       F = 1 + c and the beta M term.
The update order and random draws match beyond_the_tags_sim.py exactly (checked by `checks`).

Experiments on each matched setup (cell identity tracked):
  resistance  bias toward A (-|bias|): time until fewer than half of the ORIGINAL donor cells are in B
  influence   bias toward B (+|bias|): time until at least half of the ORIGINAL host cells are in B
Runs that have not crossed by the observation limit are reported as unresolved at that limit.

CLI: python tissue_memory_model.py [checks | calibrate | main | robust | all]
"""
import numpy as np

A, B, MID = 0.7, 1.3, 1.0
MECHS = {"none": (False, False), "rate": (True, False), "landscape": (False, True), "both": (True, True)}


# ---------------------------------------------------------------- parameters
def params(**kw):
    p = dict(L=20, runs=20, noise=0.003, noise_mode="outside", a=1.0, k=0.05,
             avg_rate=0.01, stab_width=0.01, c_grow=0.004, c_decay=0.002,     # rate memory
             beta=0.004, eps=0.0005, ma=0.2, mb=0.8, me=0.5,                  # landscape memory
             bias=0.001, patch=0.64, T_max=6000, every=5)
    p.update(kw)
    return p


# ---------------------------------------------------------------- dynamics
def dV(r):
    return 4 * (r - A) * (r - B) * (r - MID)

def neighbour_mean(r):
    return (np.roll(r, 1, 1) + np.roll(r, -1, 1) + np.roll(r, 1, 2) + np.roll(r, -1, 2)) / 4

def new_state(center, p, rng):
    r = center + rng.normal(0, 0.02, (p["runs"], p["L"], p["L"]))
    return dict(r=r, c=np.zeros_like(r), a=r.copy(), M=np.zeros_like(r))

def step(s, p, mech, rng, bias):
    rate_on, land_on = MECHS[mech]
    r, c, a, M = s["r"], s["c"], s["a"], s["M"]
    if land_on:                                    # marks update first, from the current r
        sig = np.tanh((r - MID) / 0.1)
        M = np.clip(M + p["eps"] * (sig * (p["ma"] + p["mb"] * np.abs(M)) - p["me"] * M), -1, 1)
    drift = -p["a"] * dV(r) * 0.05 + bias + p["k"] * (neighbour_mean(r) - r)
    if land_on:
        drift = drift + p["beta"] * M
    F = 1 + c if rate_on else 1.0
    noise = np.random.Generator.normal(rng, 0, p["noise"], r.shape)
    r = r + drift / F + (noise / F if p["noise_mode"] == "inside" else noise)
    if rate_on:
        a = a + p["avg_rate"] * (r - a)
        stable = np.exp(-((r - a) / p["stab_width"]) ** 2)
        c = np.maximum(c + p["c_grow"] * stable - p["c_decay"] * (1 - stable) * c, 0)
    return dict(r=r, c=c, a=a, M=M)


# ---------------------------------------------------------------- histories
HISTORIES = {
    "young":          [(B, 500, 1.0)],
    "long stable":    [(B, 4000, 1.0)],
    "recent switch":  [(A, 3500, 1.0), (B, 500, 1.0)],
    "disrupted":      [(B, 3500, 1.0), (B, 500, 3.0)],      # last 500 steps at 3x noise
}

def develop(segments, p, mech, seed):
    """Develop a group through (state, steps, noise multiplier) segments with no bias.
    A switch is driven by a bias of +/-0.01 until the mean is within 0.02 of the new state."""
    rng = np.random.default_rng(seed)
    s = new_state(segments[0][0], p, rng)
    for center, T, nm in segments:
        q = dict(p, noise=p["noise"] * nm)
        sign = np.sign(center - s["r"].mean())
        while abs(s["r"].mean() - center) > 0.02 and sign != 0:
            s = step(s, q, mech, rng, 0.01 * sign)
        for _ in range(T):
            s = step(s, q, mech, rng, 0.0)
    return s

def combine(visible, memory):
    """Visible state from one group, hidden memory from another (memory=None -> reset)."""
    out = {k: v.copy() for k, v in visible.items()}
    if memory is None:                              # common baseline: no stored memory
        out["c"] = np.zeros_like(out["r"]); out["a"] = out["r"].copy(); out["M"] = np.zeros_like(out["r"])
    else:
        for k in ("c", "a", "M"):
            out[k] = memory[k].copy()
    return out

def mask(p):
    L = p["L"]; side = int(round(np.sqrt(p["patch"]) * L)); o = (L - side) // 2
    m = np.zeros((L, L), bool); m[o:o + side, o:o + side] = True
    return m

def assemble(host, donor, m):
    return {k: np.where(m, donor[k], host[k]) for k in host}


# ---------------------------------------------------------------- contact experiments
def run_contact(tissue, m, p, mech, experiment, seed):
    """Returns per-run crossing time (nan = unresolved at T_max) and the sampled curves."""
    rng = np.random.default_rng(seed)
    bias = -abs(p["bias"]) if experiment == "resistance" else abs(p["bias"])
    s = {k: v.copy() for k, v in tissue.items()}
    T = np.full(p["runs"], np.nan); ts, don, hst = [], [], []
    for t in range(1, p["T_max"] + 1):
        s = step(s, p, mech, rng, bias)
        if t % p["every"] == 0:
            inB = s["r"] > MID
            d = inB[:, m].mean(1); h = inB[:, ~m].mean(1)
            ts.append(t); don.append(d.mean()); hst.append(h.mean())
            hit = (d < 0.5) if experiment == "resistance" else (h >= 0.5)
            T[np.isnan(T) & hit] = t
            if not np.isnan(T).any():
                break
    return T, dict(t=np.array(ts), donor_retained=np.array(don), host_converted=np.array(hst))

def summ(T):
    n = int((~np.isnan(T)).sum()); N = len(T)
    return dict(n=n, N=N, mean=float(np.nanmean(T)) if n else np.nan, sd=float(np.nanstd(T)) if n else np.nan)

def fmt(sm):
    if sm["n"] == 0:
        return f"0/{sm['N']} by limit"
    tag = "" if sm["n"] == sm["N"] else " (crossed only)"
    return f"{sm['n']}/{sm['N']}, {sm['mean']:.0f} +/- {sm['sd']:.0f}{tag}"


# ---------------------------------------------------------------- checks
def check_equivalence():
    """One step of the shared model vs the original step functions, same state, same seed."""
    import beyond_the_tags_sim as old
    p = params(); rng0 = np.random.default_rng(3)
    s = new_state(B, p, rng0); s["c"] = rng0.uniform(0, 2, s["r"].shape); s["M"] = rng0.uniform(-1, 1, s["r"].shape)
    q = old.make_params()
    r1, c1, a1 = old.step((s["r"], s["c"], s["a"]), q, np.random.default_rng(9), 0.05, 0.001)
    n1 = step(s, p, "rate", np.random.default_rng(9), 0.001)
    r2, M2 = old.step_marks((s["r"], s["M"]), q, np.random.default_rng(9), 0.05, 0.001, p["beta"])
    n2 = step(s, p, "landscape", np.random.default_rng(9), 0.001)
    return dict(rate_r=np.abs(n1["r"] - r1).max(), rate_c=np.abs(n1["c"] - c1).max(), rate_a=np.abs(n1["a"] - a1).max(),
                land_r=np.abs(n2["r"] - r2).max(), land_M=np.abs(n2["M"] - M2).max())

def check_no_patch(p=None):
    """Control: A tissue with no B patch under bias toward B. Any spontaneous conversion?"""
    p = params() if p is None else p
    out = {}
    for mech in ("none", "rate", "landscape"):
        host = develop([(A, 500, 1.0)], p, mech, 11)
        rng = np.random.default_rng(12); s = host
        for _ in range(p["T_max"]):
            s = step(s, p, mech, rng, abs(p["bias"]))
        out[mech] = float((s["r"] > MID).mean())
    return out


# ---------------------------------------------------------------- calibration
CAL_SEED = 900

def resistance_gain(p, mech, dev_seed, run_seed, history="long stable", experiment="resistance"):
    """Time with the history's memory preserved / time with memory reset (same visible state).
    For influence the gain is reset / preserved (faster conversion = larger influence)."""
    m = mask(p)
    host = develop([(A, 500, 1.0)], p, mech, dev_seed)
    donor = develop(HISTORIES[history], p, mech, dev_seed + 1)
    Tp, _ = run_contact(assemble(host, donor, m), m, p, mech, experiment, run_seed)
    Tr, _ = run_contact(assemble(host, combine(donor, None), m), m, p, mech, experiment, run_seed)
    sp, sr = summ(Tp), summ(Tr)
    if experiment == "resistance":
        g = sp["mean"] / sr["mean"] if sp["n"] == sp["N"] else np.inf
    else:
        g = sr["mean"] / sp["mean"] if sp["n"] == sp["N"] and sr["n"] == sr["N"] else np.nan
    return g, sp, sr

def calibrate(p=None, lo=1e-4, hi=4e-3, iters=12, tol=0.01):
    """Bisection (log scale) on landscape beta so its resistance gain matches rate memory's,
    in ONE designated calibration setup (seed 900). Then the value is frozen."""
    p = params() if p is None else p
    target, sp, sr = resistance_gain(p, "rate", CAL_SEED, CAL_SEED + 50)
    log = [("rate (default)", None, target, sp, sr)]
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        g, sp, sr = resistance_gain(dict(p, beta=mid), "landscape", CAL_SEED, CAL_SEED + 50)
        log.append(("landscape", mid, g, sp, sr))
        if abs(g / target - 1) < tol:
            break
        if g > target:
            hi = mid
        else:
            lo = mid
    return target, mid, log


# ---------------------------------------------------------------- frozen settings
BETA_CAL = 0.0013970841703995866       # from calibrate() on setup 900; frozen for everything below
FRESH = ((201, 301), (202, 302), (203, 303))   # (development seed, run seed) for fresh setups
HIST_NAMES = list(HISTORIES)

def mech_params(mech, p=None):
    p = params() if p is None else p
    return dict(p, beta=BETA_CAL) if mech in ("landscape", "both") else p


# ---------------------------------------------------------------- main experiment
def transplant_matrix(mech, dev_seed, run_seed, p=None, full=True):
    """Visible state from history i x hidden memory from history j (or reset), both experiments.
    Host = young A tissue developed with the same mechanism. Same mask, partner and run seed everywhere."""
    p = mech_params(mech, p); m = mask(p)
    host = develop([(A, 500, 1.0)], p, mech, dev_seed)
    donors = {h: develop(seg, p, mech, dev_seed + 10 * (i + 1)) for i, (h, seg) in enumerate(HISTORIES.items())}
    out = {}
    for vi in HIST_NAMES:
        mems = (HIST_NAMES + ["reset"]) if full else [vi, "reset"]
        for mj in mems:
            donor = combine(donors[vi], None if mj == "reset" else donors[mj])
            for ex in ("resistance", "influence"):
                T, curves = run_contact(assemble(host, donor, m), m, p, mech, ex, run_seed)
                out[(vi, mj, ex)] = (T, curves)
    meta = {h: dict(r_mean=float(d["r"].mean()), c=float(d["c"].mean()), M=float(d["M"].mean())) for h, d in donors.items()}
    return out, meta

def run_main(mechs=("none", "rate", "landscape")):
    res = {}
    for mech in mechs:
        for dev, run in FRESH:
            res[(mech, dev)] = transplant_matrix(mech, dev, run, full=(mech != "none"))
    return res

def partition(means):
    """Two-way split of log mean time over the visible x memory matrix (reset excluded):
    share of variation explained by the memory column, the visible row, and their interaction."""
    X = np.log(np.array([[means[(vi, mj)] for mj in HIST_NAMES] for vi in HIST_NAMES]))
    g = X.mean(); row = X.mean(1, keepdims=True) - g; col = X.mean(0, keepdims=True) - g
    inter = X - g - row - col
    ss = lambda Y: float((Y ** 2).sum())
    tot = ss(X - g); n = X.shape[0]
    return dict(memory=ss(col) * n / tot, visible=ss(row) * n / tot, interaction=ss(inter) / tot)

def gains(res, mech, ex):
    """Per history and setup: resistance gain = T_preserved / T_reset; influence gain = T_reset / T_preserved."""
    out = {}
    for h in HIST_NAMES:
        g = []
        for dev, _ in FRESH:
            mat, _ = res[(mech, dev)]
            tp = summ(mat[(h, h, ex)][0]); tr = summ(mat[(h, "reset", ex)][0])
            if tp["n"] < tp["N"] or tr["n"] < tr["N"]:
                g.append(np.nan)
            else:
                g.append(tp["mean"] / tr["mean"] if ex == "resistance" else tr["mean"] / tp["mean"])
        out[h] = np.array(g)
    return out


# ---------------------------------------------------------------- robustness
VARIANTS = [("baseline", {}),
            ("bias 0.0005", dict(bias=0.0005, T_max=15000)), ("bias 0.002", dict(bias=0.002)),
            ("patch 0.16", dict(patch=0.16)), ("patch 0.36", dict(patch=0.36)),
            ("noise inside rate factor", dict(noise_mode="inside")),
            ("noise 0.0015", dict(noise=0.0015)), ("noise 0.006", dict(noise=0.006)),
            ("grid 14", dict(L=14)), ("grid 28", dict(L=28)),
            ("limit 3000", dict(T_max=3000))]

def run_robust(mechs=("rate", "landscape"), dev_seed=401, run_seed=501):
    out = {}
    for name, kw in VARIANTS:
        for mech in mechs:
            p = mech_params(mech, params(**kw))
            gr, rp, rr = resistance_gain(p, mech, dev_seed, run_seed, experiment="resistance")
            gi, ip, ir = resistance_gain(p, mech, dev_seed, run_seed, experiment="influence")
            out[(name, mech)] = dict(res_gain=gr, inf_gain=gi, res=(rp, rr), inf=(ip, ir))
    return out


# ---------------------------------------------------------------- command line
def print_main(res, mechs):
    for mech in mechs:
        print(f"\n=== {mech.upper()} memory" + (f" (beta {BETA_CAL:.5f}, frozen)" if mech in ("landscape", "both") else ""))
        for dev, _ in FRESH:
            meta = res[(mech, dev)][1]
            print(f"  setup {dev} donors: " + "; ".join(f"{h}: r {d['r_mean']:.3f}, c {d['c']:.2f}, M {d['M']:.2f}" for h, d in meta.items()))
        for ex in ("resistance", "influence"):
            print(f"  {ex.upper()} ({'donor keeps B, bias toward A' if ex == 'resistance' else 'host converts to B, bias toward B'}): "
                  "time to half; columns = setups " + ", ".join(str(d) for d, _ in FRESH))
            keys = [k for k in res[(mech, FRESH[0][0])][0] if k[2] == ex]
            for vi, mj, _ in keys:
                cells = [summ(res[(mech, dev)][0][(vi, mj, ex)][0]) for dev, _ in FRESH]
                tag = "preserved" if vi == mj else ("RESET" if mj == "reset" else f"memory from {mj}")
                print(f"    visible {vi:13s} | {tag:26s} " + " | ".join(f"{fmt(c):28s}" for c in cells))
            if mech != "none":
                parts = [partition({(vi, mj): summ(res[(mech, dev)][0][(vi, mj, ex)][0])["mean"]
                                    for vi in HIST_NAMES for mj in HIST_NAMES}) for dev, _ in FRESH]
                print("    share of variation (log time, 4x4 matrix): " + " | ".join(
                    f"memory {q['memory']:.3f}, visible {q['visible']:.3f}, interaction {q['interaction']:.3f}" for q in parts))
                g = gains(res, mech, ex)
                print("    gain from preserved memory vs reset (mean +/- SD over setups): " + "; ".join(
                    f"{h} {np.nanmean(v):.3f} +/- {np.nanstd(v):.3f}" for h, v in g.items()))

def print_robust(rob):
    print("\nROBUSTNESS (long-stable donor, fresh setup 401; gains = preserved vs reset memory)")
    for (name, mech), d in rob.items():
        rp, rr = d["res"]; ip, ir = d["inf"]
        print(f"  {name:26s} {mech:9s} resistance gain {d['res_gain']:6.3f} [{fmt(rp)} vs {fmt(rr)}]   "
              f"influence gain {d['inf_gain']:6.3f} [{fmt(ip)} vs {fmt(ir)}]")

if __name__ == "__main__":
    import sys, pickle
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("checks", "all"):
        print("CHECK: shared model vs original step functions (max |difference| after one step):", check_equivalence())
        print("CHECK: A tissue without a B patch, bias toward B, fraction in B after T_max:", check_no_patch())
    if which in ("calibrate", "all"):
        target, beta, log = calibrate()
        print("CALIBRATION (setup 900 only): landscape beta tuned to match rate memory's resistance gain")
        for name, b, g, sp, sr in log:
            print(f"  {name:15s} beta {'-' if b is None else f'{b:.6f}'}  gain {g:.3f}  preserved {fmt(sp)}  reset {fmt(sr)}")
        print(f"  frozen beta = {beta:.6f}")
    if which in ("main", "all"):
        mechs = ("none", "rate", "landscape")
        res = run_main(mechs); print_main(res, mechs)
        pickle.dump({k: ({kk: (vv[0], vv[1]) for kk, vv in v[0].items()}, v[1]) for k, v in res.items()}, open("main_results.pkl", "wb"))
    if which in ("both", "all"):
        res = run_main(("both",)); print_main(res, ("both",))
        pickle.dump({k: ({kk: (vv[0], vv[1]) for kk, vv in v[0].items()}, v[1]) for k, v in res.items()}, open("both_results.pkl", "wb"))
    if which in ("robust", "all"):
        rob = run_robust(); print_robust(rob)
        pickle.dump(rob, open("robust_results.pkl", "wb"))


# ---------------------------------------------------------------- matched within each condition
def run_robust_matched(dev_seed=401, run_seed=501):
    """For each variant: recalibrate landscape beta on setup 900 UNDER THAT VARIANT so its
    resistance gain matches rate memory's, then evaluate both mechanisms on fresh setup 401."""
    out = {}
    for name, kw in VARIANTS:
        if name == "limit 3000":
            continue
        p = params(**kw)
        _, beta, log = calibrate(p)
        cal_gap = log[-1][2] / log[0][2] - 1
        row = dict(beta=beta, cal_gap=cal_gap)
        for mech, q in (("rate", p), ("landscape", dict(p, beta=beta))):
            gr, rp, rr = resistance_gain(q, mech, dev_seed, run_seed, experiment="resistance")
            gi, ip, ir = resistance_gain(q, mech, dev_seed, run_seed, experiment="influence")
            row[mech] = dict(res_gain=gr, inf_gain=gi, res=(rp, rr), inf=(ip, ir))
        out[name] = row
    return out

def print_robust_matched(rm):
    print("\nMATCHED WITHIN EACH CONDITION (beta recalibrated on setup 900 per variant; evaluated on setup 401)")
    for name, row in rm.items():
        r, l = row["rate"], row["landscape"]
        print(f"  {name:26s} beta {row['beta']:.6f} (cal gap {100*row['cal_gap']:+.1f}%)  "
              f"resistance rate {r['res_gain']:.3f} / landscape {l['res_gain']:.3f}   "
              f"influence rate {r['inf_gain']:.3f} / landscape {l['inf_gain']:.3f}"
              + ("" if all(s['n'] == s['N'] for d in (r, l) for s in d['inf'] + d['res']) else "  [some runs unresolved]"))

if __name__ == "__main__":
    import sys, pickle
    if (sys.argv[1] if len(sys.argv) > 1 else "") in ("matched", "all"):
        rm = run_robust_matched(); print_robust_matched(rm)
        pickle.dump(rm, open("matched_results.pkl", "wb"))
