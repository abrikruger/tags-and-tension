"""
Beyond the Tags: context-dependent reading simulation (clean reproduction script)
Abri Kruger, 2026

Model: each cell has a reading parameter r on a 2D periodic grid.
  dr = [ -a * V'(r) * 0.05 + tilt + k * (neighbour_mean(r) - r) ] / (1 + c) + noise
  V'(r) = 4 (r - LO)(r - HI)(r - MID)    -> two stable styles, LO (host) and HI (graft)
Consolidation c grows when r stays near its own slow running average and decays otherwise.
Nothing in the rules refers to age; "old" groups simply developed longer.
Versions 12-13 add history-only grafts, the mobility theory check, and chromatin-style mark memory.
CLI: mirror | map | timing | staged | replication | sensitivity | sametags | theory | chromatin | all
"""
import numpy as np

LO, HI, MID = 0.7, 1.3, 1.0

def make_params(L=20, noise=0.003, a=1.0, k=0.05, tilt=0.0, runs=20,
                avg_rate=0.01, stab_width=0.01, c_grow=0.004, c_decay=0.002):
    return dict(L=L, noise=noise, a=a, k=k, tilt=tilt, runs=runs, avg_rate=avg_rate,
                stab_width=stab_width, c_grow=c_grow, c_decay=c_decay)

def dV(r):
    return 4 * (r - LO) * (r - HI) * (r - MID)

def neighbour_mean(r, spatial=True):
    if not spatial:
        return r.mean(axis=(1, 2), keepdims=True)
    return (np.roll(r, 1, 1) + np.roll(r, -1, 1) + np.roll(r, 1, 2) + np.roll(r, -1, 2)) / 4

def step(state, p, rng, k=None, tilt=None, spatial=True):
    r, c, ra = state
    k = p["k"] if k is None else k
    tilt = p["tilt"] if tilt is None else tilt
    drift = -p["a"] * dV(r) * 0.05 + tilt + k * (neighbour_mean(r, spatial) - r)
    r = r + drift / (1 + c) + rng.normal(0, p["noise"], r.shape)
    ra = ra + p["avg_rate"] * (r - ra)
    stable = np.exp(-((r - ra) / p["stab_width"]) ** 2)
    c = np.maximum(c + p["c_grow"] * stable - p["c_decay"] * (1 - stable) * c, 0)
    return r, c, ra

def develop(center, T, p, rng, spatial=True):
    """Grow a group in one style for T steps (development = 'age'). Default pull, no tilt."""
    r = center + rng.normal(0, 0.02, (p["runs"], p["L"], p["L"]))
    state = (r, np.zeros_like(r), r.copy())
    for _ in range(T):
        state = step(state, p, rng, tilt=0.0, spatial=spatial)
    return state

def square_mask(L, frac):
    side = int(round(np.sqrt(frac) * L)); o = (L - side) // 2
    m = np.zeros((L, L), bool); m[o:o + side, o:o + side] = True
    return m

def graft(host, donor, mask):
    return tuple(np.where(mask, d, h.copy()) for d, h in zip(donor, host))

def time_to_outcome(state, p, rng, k, tilt, steps=5000, lo_thr=0.32, hi_thr=0.82, every=20):
    """Steps until graft-style share of tissue < lo_thr (absorbed) or > hi_thr (takeover)."""
    absorbed = np.full(p["runs"], np.nan); taken = np.full(p["runs"], np.nan)
    for t in range(steps):
        state = step(state, p, rng, k, tilt)
        if t % every == 0:
            s = (state[0] > MID).mean((1, 2))
            absorbed[np.isnan(absorbed) & np.isnan(taken) & (s < lo_thr)] = t
            taken[np.isnan(absorbed) & np.isnan(taken) & (s > hi_thr)] = t
            if (~np.isnan(absorbed) | ~np.isnan(taken)).all():
                break
    return absorbed, taken

def summarize(x):
    n = (~np.isnan(x)).sum()
    return f"{np.nanmean(x):.0f} +/- {np.nanstd(x):.0f} (n={n})" if n else "-"

def mirror_test(p, seed_dev, seed_run, k=0.05, tilts=(-0.001, 0.001), frac=0.64):
    """Core result: graft age vs host age on absorption and takeover time."""
    rng = np.random.default_rng(seed_dev)
    D = {(w, T): develop(LO if w == "h" else HI, T, p, rng) for w in "hg" for T in (500, 4000)}
    m = square_mask(p["L"], frac); out = {}
    for tilt in tilts:
        for label, Th, Tn in (("young/young", 500, 500), ("old graft", 500, 4000), ("old host", 4000, 500)):
            a, t = time_to_outcome(graft(D[("h", Th)], D[("g", Tn)], m), p,
                                   np.random.default_rng(seed_run), k, tilt)
            out[(tilt, label)] = (a, t)
    return out


# ---------------------------------------------------------------- experiments
def experiment_map(p, graft_age=500, pulls=(0.005, 0.01, 0.02, 0.03, 0.05),
                   tilts=(-0.002, -0.001, 0.0, 0.001, 0.002), steps=5000, seed_dev=1):
    """End-state map (versions 6-7): final share of tissue in graft style."""
    rng = np.random.default_rng(seed_dev)
    host = develop(LO, 500, p, rng); donor = develop(HI, graft_age, p, rng)
    m = square_mask(p["L"], 0.64); table = {}
    for k in pulls:
        for tilt in tilts:
            st = graft(host, donor, m); r2 = np.random.default_rng(int(k * 1000) + int(tilt * 1e4) + 50)
            for _ in range(steps):
                st = step(st, p, r2, k, tilt)
            table[(k, tilt)] = (st[0] > MID).mean()
    return table

def experiment_timing_map(p, pulls=(0.01, 0.02, 0.05), tilts=(-0.002, -0.001, 0.0, 0.001, 0.002), seed_dev=1):
    """Timing maps (versions 7-8): absorption/takeover time for young/young, old graft, old host."""
    rng = np.random.default_rng(seed_dev)
    D = {(w, T): develop(LO if w == "h" else HI, T, p, rng) for w in "hg" for T in (500, 4000)}
    m = square_mask(p["L"], 0.64); table = {}
    for k in pulls:
        for tilt in tilts:
            for label, Th, Tn in (("young/young", 500, 500), ("old graft", 500, 4000), ("old host", 4000, 500)):
                table[(k, tilt, label)] = time_to_outcome(graft(D[("h", Th)], D[("g", Tn)], m), p,
                                                          np.random.default_rng(int(k * 1000) + int(tilt * 1e4) + 50), k, tilt)
    return table

def experiment_staged(p, k=0.05, tilt=0.0, steps=7000, seed_dev=1, seed_run=1):
    """Staged delivery (version 9): per-piece time to lose half its graft style."""
    rng = np.random.default_rng(seed_dev)
    host = develop(LO, 500, p, rng); donor = develop(HI, 500, p, rng)
    L = p["L"]
    def sq(a, b, s):
        m = np.zeros((L, L), bool); m[a:a + s, b:b + s] = True; return m
    P = [sq(3, 3, 7), sq(3, 10, 7), sq(10, 3, 7), sq(10, 10, 7)]
    designs = {"single piece": [(P[0], 0)],
               "four adjacent, together": [(q, 0) for q in P],
               "four staged, 1500 apart": [(q, i * 1500) for i, q in enumerate(P)],
               "four staged, 300 apart": [(q, i * 300) for i, q in enumerate(P)]}
    out = {}
    for name, pieces in designs.items():
        r2 = np.random.default_rng(seed_run); st = tuple(x.copy() for x in host)
        half = [np.full(p["runs"], np.nan) for _ in pieces]
        for t in range(steps):
            for m, t0 in pieces:
                if t == t0:
                    st = graft(st, donor, m)
            st = step(st, p, r2, k, tilt)
            if t % 20 == 0:
                for i, (m, t0) in enumerate(pieces):
                    if t > t0:
                        f = (st[0] > MID)[:, m].mean(1)
                        half[i][np.isnan(half[i]) & (f < 0.5)] = t - t0
        out[name] = half
    return out

def experiment_replication(p, n_setups=4):
    """Independent replication (version 10): mirror test on separately developed setups."""
    return [mirror_test(p, seed_dev=1000 + i, seed_run=77 + i) for i in range(n_setups)]

def experiment_sensitivity(base=None):
    """Sensitivity (version 11): one parameter changed at a time."""
    variants = {"noise 0.0015": dict(noise=0.0015), "noise 0.006": dict(noise=0.006),
                "buckets x0.5": dict(a=0.5), "buckets x2": dict(a=2.0),
                "grid 14": dict(L=14), "grid 28": dict(L=28)}
    return {name: mirror_test(make_params(**v), seed_dev=5, seed_run=9) for name, v in variants.items()}


# ---------------------------------------------------------------- versions 12-13
def develop_history(segments, p, seed):
    """Version 12: develop through (center, steps, noise) segments. Style switches happen
    naturally under a uniform tilt of +/-0.01 until the mean crosses into the new well."""
    rng = np.random.default_rng(seed)
    first = segments[0][0]
    r = first + rng.normal(0, 0.02, (p["runs"], p["L"], p["L"]))
    st = (r, np.zeros_like(r), r.copy())
    for center, T, noise in segments:
        q = dict(p, noise=noise)
        sign = np.sign(center - st[0].mean())
        while abs(st[0].mean() - center) > 0.02 and sign != 0:
            st = step(st, q, rng, tilt=0.01 * sign)
        for _ in range(T):
            st = step(st, q, rng, tilt=0.0)
    return st

def experiment_same_tags(p, k=0.05, tilts=(-0.001, 0.0, 0.001)):
    """Version 12: identical tags and current style, different histories."""
    hist = {"young (500 graft style)": [(HI, 500, p["noise"])],
            "long native (4000 graft style)": [(HI, 4000, p["noise"])],
            "converted (3500 host, switch, 500 graft)": [(LO, 3500, p["noise"]), (HI, 500, p["noise"])],
            "converted (3500 host, switch, 1500 graft)": [(LO, 3500, p["noise"]), (HI, 1500, p["noise"])],
            "converted (500 host, switch, 500 graft)": [(LO, 500, p["noise"]), (HI, 500, p["noise"])],
            "turbulent (4000 graft style, noise x2)": [(HI, 4000, 2 * p["noise"])]}
    host = develop(LO, 500, p, np.random.default_rng(1)); m = square_mask(p["L"], 0.64); out = {}
    for name, seg in hist.items():
        d = develop_history(seg, p, 2)
        out[name] = (d[1].mean(), {t: time_to_outcome(graft(host, d, m), p, np.random.default_rng(7), k, t)
                                   for t in tilts})
    return out

def experiment_theory(p, k=0.05):
    """Theory check: frozen vs dynamic consolidation; predicted old/young ratio (1+c_old)/(1+c_young)."""
    m = square_mask(p["L"], 0.64)
    host = develop(LO, 500, p, np.random.default_rng(1)); ho = develop(LO, 4000, p, np.random.default_rng(4))
    gy = develop(HI, 500, p, np.random.default_rng(2)); go = develop(HI, 4000, p, np.random.default_rng(3))
    out = {"predicted ratio": (1 + go[1].mean()) / (1 + gy[1].mean())}
    for name, q in (("dynamic", p), ("frozen", dict(p, c_grow=0.0, c_decay=0.0))):
        for lab, h, g, tilt in (("young/young absorb", host, gy, -0.001), ("old graft absorb", host, go, -0.001),
                                ("young/young takeover", host, gy, 0.001), ("old host takeover", ho, gy, 0.001),
                                ("old graft takeover", host, go, 0.001)):
            out[(name, lab)] = time_to_outcome(graft(h, g, m), q, np.random.default_rng(7), k, tilt)
    return out

# chromatin-style marks (version 13): landscape memory instead of mobility
def step_marks(st, p, rng, k, tilt, beta, eps=0.0005, a=0.2, b=0.8, e=0.5):
    r, M = st
    s = np.tanh((r - MID) / 0.1)
    M = np.clip(M + eps * (s * (a + b * np.abs(M)) - e * M), -1, 1)
    r = r + (-p["a"] * dV(r) * 0.05 + tilt + beta * M + k * (neighbour_mean(r) - r)) + rng.normal(0, p["noise"], r.shape)
    return r, M

def develop_marks(center, T, p, beta, seed, k=0.05):
    rng = np.random.default_rng(seed)
    r = center + rng.normal(0, 0.02, (p["runs"], p["L"], p["L"])); st = (r, np.zeros_like(r))
    for _ in range(T):
        st = step_marks(st, p, rng, k, 0.0, beta)
    return st

def time_marks(st, p, beta, tilt, seed=7, k=0.05, steps=8000, every=20):
    rng = np.random.default_rng(seed); ab = np.full(p["runs"], np.nan); tk = np.full(p["runs"], np.nan)
    for t in range(steps):
        st = step_marks(st, p, rng, k, tilt, beta)
        if t % every == 0:
            s = (st[0] > MID).mean((1, 2))
            ab[np.isnan(ab) & np.isnan(tk) & (s < 0.32)] = t
            tk[np.isnan(ab) & np.isnan(tk) & (s > 0.82)] = t
            if (~np.isnan(ab) | ~np.isnan(tk)).all():
                break
    return ab, tk, (st[0] > MID).mean()

def experiment_chromatin(p, betas=(0.0005, 0.001, 0.002, 0.003, 0.004, 0.006)):
    """Version 13: mirror test with mark memory (consolidation off)."""
    m = square_mask(p["L"], 0.64); out = {}
    for beta in betas:
        D = {(w, T): develop_marks(LO if w == "h" else HI, T, p, beta, sd)
             for (w, T), sd in ((("h", 500), 1), (("g", 500), 2), (("g", 4000), 3), (("h", 4000), 4))}
        for tilt in (-0.001, 0.001):
            for lab, Th, Tg in (("young/young", 500, 500), ("old graft", 500, 4000), ("old host", 4000, 500)):
                st = graft(D[("h", Th)], D[("g", Tg)], m)
                out[(beta, tilt, lab)] = time_marks(st, p, beta, tilt)
    return out

def experiment_chromatin_timing(p, betas=(0.0, 0.0005, 0.001, 0.002, 0.004), reps=3):
    """Version 13b: takeover time sampled every step, 3 seed sets x runs."""
    m = square_mask(p["L"], 0.64); out = {}
    for beta in betas:
        ys, os_ = [], []
        for rep in range(reps):
            h = develop_marks(LO, 500, p, beta, 10 + rep)
            for lst, G in ((ys, develop_marks(HI, 500, p, beta, 20 + rep)), (os_, develop_marks(HI, 4000, p, beta, 30 + rep))):
                lst.append(time_marks(graft(h, G, m), p, beta, 0.001, seed=40 + rep, steps=3000, every=1)[1])
        out[beta] = (np.concatenate(ys), np.concatenate(os_))
    return out

# ---------------------------------------------------------------- command line
def _print_mirror(res):
    for (tilt, label), (a, t) in res.items():
        print(f"  tilt {tilt:+.3f} {label:12s} absorbed {summarize(a):24s} takeover {summarize(t)}")

if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "mirror"
    p = make_params()
    if which in ("mirror", "all"):
        print("MIRROR TEST"); _print_mirror(mirror_test(p, 1000, 77))
    if which in ("map", "all"):
        for age in (500, 4000):
            print(f"END-STATE MAP, graft age {age}")
            for key, v in experiment_map(p, graft_age=age).items():
                print(f"  pull {key[0]} tilt {key[1]:+.3f}: {v:.2f}")
    if which in ("timing", "all"):
        print("TIMING MAP")
        for (k, tilt, label), (a, t) in experiment_timing_map(p).items():
            print(f"  pull {k} tilt {tilt:+.3f} {label:12s} absorbed {summarize(a):24s} takeover {summarize(t)}")
    if which in ("staged", "all"):
        print("STAGED DELIVERY")
        for name, halves in experiment_staged(p).items():
            print(f"  {name}: " + ", ".join(summarize(h) for h in halves))
    if which in ("replication", "all"):
        for i, res in enumerate(experiment_replication(p)):
            print(f"REPLICATION setup {i + 1}"); _print_mirror(res)
    if which in ("sensitivity", "all"):
        for name, res in experiment_sensitivity().items():
            print(f"SENSITIVITY {name}"); _print_mirror(res)
    if which in ("sametags", "all"):
        print("SAME TAGS, DIFFERENT HISTORIES (v12)")
        for name, (c, res) in experiment_same_tags(p).items():
            print(f"  {name}: consolidation {c:.2f}")
            for tilt, (a, t) in res.items():
                print(f"    tilt {tilt:+.3f} absorbed {summarize(a):24s} takeover {summarize(t)}")
    if which in ("theory", "all"):
        print("THEORY CHECK")
        res = experiment_theory(p); print(f"  predicted old/young ratio {res.pop('predicted ratio'):.2f}")
        for (name, lab), (a, t) in res.items():
            print(f"  {name:8s} {lab:22s} absorbed {summarize(a):24s} takeover {summarize(t)}")
    if which in ("chromatin", "all"):
        print("CHROMATIN MARKS (v13)")
        q = make_params(c_grow=0.0, c_decay=0.0)
        for (beta, tilt, lab), (a, t, sh) in experiment_chromatin(q).items():
            print(f"  beta {beta} tilt {tilt:+.3f} {lab:12s} absorbed {summarize(a):24s} takeover {summarize(t):24s} final share {sh:.2f}")
        print("CHROMATIN FINE TIMING (v13b)")
        for beta, (y, o) in experiment_chromatin_timing(q).items():
            print(f"  beta {beta}: young {y.mean():.1f}+/-{y.std():.1f} old {o.mean():.1f}+/-{o.std():.1f} old faster by {100*(1-o.mean()/y.mean()):.1f}%")
