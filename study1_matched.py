"""
Study 1: what a single cell remembers, and for how long (matched-strength, fading regime)
Abri Kruger, 2026

Uses the shared signal-to-fate model (shared_reading_model.py). Each mechanism is run ALONE.

Matched strength: each mechanism's strength knob is tuned so that, alone, it produces the same
initial response effect on a designated CALIBRATION set of histories (seed 11). The knobs are then
frozen and every result below comes from a different EVALUATION set (seed 22).
  receptor   kappa  (how much a signal depletes receptors)      retention knob tau_R = 100 fixed
  decoding   eta    (learning rate)                              retention knob 1/zeta = 100 fixed
  attractor  lambda (how much m deepens the high state)          retention knob 1/eps = 100 fixed
             searched only below the lock-in threshold lambda_c = 0.106 (fading regime)

Definitions (all quantities dimensionless; time in signal units; W = quiet window):
  internal memory   D(W)  = mean over histories of the mechanism's own displacement from the
                            naive cell at test onset: |R1 - R1_naive| + |R2 - R2_naive| (receptor),
                            ||w - w_naive|| (decoding), |m - m_naive| (attractor)
  response diff     dY(W) = mean over histories of |x_end - x_end_naive|, x at the end of the
                            50-unit test pulse
  classification    F(W)  = share of histories whose high-state classification at test end
                            (x > 0.6) differs from the naive cell's
  retention time    the window at which a quantity falls to 1/e of its value at W = 10
                            (W = 10 is used because x itself needs ~5 units to settle), linear interp
  output horizon    the largest window at which a quantity is still above 10% of its maximum
Two test signals, both S1 only:
  graded test     drive 1.5 x the upper fold: the naive cell lands high and small changes move x smoothly
  threshold test  drive 1.15 x the upper fold: small changes can flip the classification
Every test is run two ways:
  probe    each mechanism's stored memory acts on the response (R in y, w in u, m in beta) but
           nothing updates during the test: what the stored memory does to the reading
  natural  plasticity stays on during the test: the reading can also rewrite the memory
Test lengths: graded 20 units (the naive cell settles by ~14), threshold 50 units (~40 needed).
Calibration matches dY at W = 10 on the GRADED PROBE test, so neither step-like flips nor
readout back-action drives the match.

CLI: python study1_matched.py
"""
import numpy as np
import shared_reading_model as srm

P = dict(srm.P)
CAL_SEED, EVAL_SEED, N = 11, 22, 200
WINDOWS = (1, 3, 10, 30, 100, 300, 1000, 3000)
MECH = {"receptor": ((1, 0, 0), "kappa", (0.0, 5.0)),
        "decoding": ((0, 1, 0), "eta", (0.0, 0.5)),
        "attractor": ((0, 0, 1), "lam", (0.0, 0.100))}
LAMBDA_C = srm.lock_threshold(P["beta0"])


def probe_deriv(s, S1, S2, cfg, p, alpha, coupled=False):
    """Same dynamics as srm.deriv, but the memory variables are frozen: each mechanism's stored
    state still shapes the response (R in y, w in u, m in beta) while nothing updates."""
    d = srm.deriv(s, S1, S2, cfg, p, alpha, coupled)
    return {"x": d["x"]}

def run_test(s, S1, S2, T, cfg, p, alpha, frozen):
    if not frozen:
        return srm.run_constant(s, S1, S2, T, cfg, p, alpha, False, p["dt"])
    dt = p["dt"]
    for _ in range(int(round(T / dt))):
        f = lambda st: probe_deriv(st, S1, S2, cfg, p, alpha)
        k1 = f(s); s2 = dict(s, x=s["x"] + dt / 2 * k1["x"]); k2 = f(s2)
        s3 = dict(s, x=s["x"] + dt / 2 * k2["x"]); k3 = f(s3); s4 = dict(s, x=s["x"] + dt * k3["x"]); k4 = f(s4)
        s = dict(s, x=s["x"] + dt / 6 * (k1["x"] + 2 * k2["x"] + 2 * k3["x"] + k4["x"]))
    return s

TEST_T = {"graded": 20.0, "threshold": 50.0}     # graded: naive settles by ~14; threshold: needs ~40

def tests(p):
    cal = srm.calibrate(p); a = cal["alpha"]; u_up = cal["u_up"]
    s_for = lambda mult: (lambda f: f / (1 - f))(mult * u_up / (a * p["w0"]))   # S with alpha*w0*S/(S+1) = mult*u_up
    return a, {"graded": (s_for(1.5), 0.0), "threshold": (s_for(1.15), 0.0)}

def run_windows(cfg, hist, windows, p):
    """State at test onset for each window, plus x at the end of each test pulse."""
    a, T = tests(p); S1h, S2h = hist; dt = p["dt"]
    s = srm.init_state(S1h.shape[0], p)
    for t in range(S1h.shape[1]):
        s = srm.rk4(s, S1h[:, t], S2h[:, t], cfg, p, a, False, dt)
    out, done = {}, 0.0
    for W in sorted(windows):
        s = srm.run_constant(s, 0.0, 0.0, W - done, cfg, p, a, False, dt); done = W
        res = {"onset": {k: v.copy() for k, v in s.items()}}
        for name, (s1, s2) in T.items():
            for mode in ("probe", "natural"):
                res[f"{name} {mode}"] = run_test(s, s1, s2, TEST_T[name], cfg, p, a, frozen=(mode == "probe"))["x"]
        out[W] = res
    return out

def displacement(mech, o, nv):
    if mech == "receptor":
        return np.abs(o["R1"] - nv["R1"]) + np.abs(o["R2"] - nv["R2"])
    if mech == "decoding":
        return np.hypot(o["w1"] - nv["w1"], o["w2"] - nv["w2"])
    return np.abs(o["m"] - nv["m"])

def measure(mech, knob_value, hist, windows, p=P):
    cfg, knob, _ = MECH[mech]
    q = dict(p, **{knob: knob_value})
    r = run_windows(cfg, hist, windows, q)
    nv = run_windows(cfg, srm.naive_hist(1, q), windows, q)
    rows = {}
    for W in windows:
        o, n0 = r[W]["onset"], {k: v[0] for k, v in nv[W]["onset"].items()}
        row = dict(D=float(displacement(mech, o, n0).mean()),
                   locked=float((o["x"] > srm.X_SEP).mean()))
        for t in ("graded probe", "graded natural", "threshold probe", "threshold natural"):
            xe, xn = r[W][t], nv[W][t][0]
            row[f"dY_{t}"] = float(np.abs(xe - xn).mean())
            row[f"F_{t}"] = float(((xe > srm.X_SEP) != (xn > srm.X_SEP)).mean())
        rows[W] = row
    return rows

def effect_at_10(mech, val, hist, p=P):
    return measure(mech, val, hist, (10,), p)[10]["dY_graded probe"]

def calibrate_all(p=P):
    H = srm.random_histories(N, p, CAL_SEED)
    caps = {m: effect_at_10(m, MECH[m][2][1], H, p) for m in MECH}
    target = 0.8 * min(caps.values())                    # reachable by every mechanism
    vals, logs = {}, {}
    for m, (_, knob, (lo, hi)) in MECH.items():
        log = []
        for _ in range(30):
            mid = 0.5 * (lo + hi); e = effect_at_10(m, mid, H, p); log.append((mid, e))
            if abs(e / target - 1) < 0.005:
                break
            lo, hi = (lo, mid) if e > target else (mid, hi)
        vals[m] = mid; logs[m] = log
    return target, caps, vals, logs

def retention(windows, vals, ref=10):
    v = np.asarray(vals, float); w = np.asarray(windows, float)
    i0 = list(windows).index(ref); v0 = v[i0]
    if v0 <= 1e-12:
        return np.nan
    f = v / v0
    for j in range(i0 + 1, len(w)):
        if f[j] < np.exp(-1):
            return float(np.interp(np.exp(-1), [f[j], f[j - 1]], [w[j], w[j - 1]]))
    return np.inf

def horizon(windows, vals):
    v = np.asarray(vals, float); w = np.asarray(windows, float)
    if v.max() <= 1e-12:
        return np.nan
    above = np.where(v > 0.1 * v.max())[0]; j = above[-1]
    if j == len(w) - 1:
        return np.inf
    return float(np.interp(0.1 * v.max(), [v[j + 1], v[j]], [w[j + 1], w[j]]))


if __name__ == "__main__":
    target, caps, vals, logs = calibrate_all()
    print(f"CALIBRATION (histories seed {CAL_SEED}, N {N}): response difference dY at W=10, graded test")
    for m in MECH:
        knob = MECH[m][1]
        print(f"  {m:9s} effect at the top of its allowed range ({knob} = {MECH[m][2][1]}): {caps[m]:.4f}")
    print(f"  target = 0.8 x weakest = {target:.4f}")
    for m in MECH:
        mid, e = logs[m][-1]
        print(f"  {m:9s} frozen {MECH[m][1]} = {mid:.5f}  (dY = {e:.4f}, {len(logs[m])} bisection steps)")
    print(f"  attractor lambda {vals['attractor']:.4f} vs lock-in threshold {LAMBDA_C:.4f}: fading regime")

    H = srm.random_histories(N, P, EVAL_SEED)
    print(f"\nEVALUATION on fresh histories (seed {EVAL_SEED}, N {N}); each mechanism alone at its frozen strength")
    res = {m: measure(m, vals[m], H, WINDOWS) for m in MECH}
    for m, rows in res.items():
        print(f"  {m.upper()}")
        print("    W      internal D | dY graded probe / natural | dY threshold probe / natural | flips threshold probe / natural | high at onset")
        for W in WINDOWS:
            r = rows[W]
            print(f"    {W:5d}  {r['D']:10.4f} |   {r['dY_graded probe']:.4f} / {r['dY_graded natural']:.4f}     |"
                  f"   {r['dY_threshold probe']:.4f} / {r['dY_threshold natural']:.4f}         |"
                  f"   {100*r['F_threshold probe']:5.1f}% / {100*r['F_threshold natural']:5.1f}%          | {100*r['locked']:5.1f}%")
    print("\nSUMMARY: retention time (1/e of the W=10 value) and output horizon (last W above 10% of max)")
    for m, rows in res.items():
        q = {k: [rows[W][k] for W in WINDOWS] for k in rows[WINDOWS[0]] if k != "locked"}
        kept = rows[10]["dY_graded natural"] / rows[10]["dY_graded probe"] if rows[10]["dY_graded probe"] > 0 else np.nan
        print(f"  {m:9s} internal D: retention {retention(WINDOWS, q['D']):6.1f} | graded probe dY: retention "
              f"{retention(WINDOWS, q['dY_graded probe']):6.1f}, horizon {horizon(WINDOWS, q['dY_graded probe']):6.1f} | "
              f"threshold probe dY horizon {horizon(WINDOWS, q['dY_threshold probe']):6.1f} | "
              f"flips (threshold probe): peak {100*max(q['F_threshold probe']):4.1f}%, horizon {horizon(WINDOWS, q['F_threshold probe']):6.1f} | "
              f"natural/probe effect at W=10: {kept:.2f}")
    import pickle; pickle.dump(dict(target=target, vals=vals, res=res), open("study1_results.pkl", "wb"))
