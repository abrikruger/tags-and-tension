"""
Beyond the Tags: experience-dependent reading, SHARED signal-to-fate model
Abri Kruger, 2026

One chain, three switchable memory stages (professor's design: each switch changes one
specific part of the same signal-to-fate process):

  signals S1, S2 -> RECEPTORS R1, R2 -> DECODING u = w1 y1 + w2 y2 -> ATTRACTOR x (with slow m) -> fate

  receptor   dR_i/dt = (R0 / (1 + kappa S_i) - R_i) / tau_R          off: R_i = R0
             y_i     = R_i S_i / (S_i + K_d)
  decoding   dw_i/dt = eta (y_i z - w_i z^2) - zeta (w_i - w0)        off: w_i = w0
             z = u (independent) or z = x (coupled version)
             zeta term is NEW: without it the weights never forget (dw/dt = 0 when signals are 0)
  attractor  dx/dt   = alpha u + beta x^n / (K^n + x^n) - gamma x
             dm/dt   = eps (x - m),   beta = beta0 (1 + lambda m)     off: lambda = 0

Baseline choice: beta0 = 1.8 sits between the cusp (1.54) and 2, so with every switch off the
cell is bistable only WHILE driven and always relaxes to x = 0 at rest. That means the all-off
model carries no memory across a quiet window, so any history effect comes from the switches.

Protocol: 200-unit priming epoch (random pulse history) -> quiet window W -> 50-unit test pulse
(50, not 20: near the fold the naive cell needs ~40 units to finish crossing to the high branch).
Every version is compared with a naive cell that has the SAME switches on, because the
mechanisms also act during the test pulse itself.
Readouts at end of test: response strength = x (continuous); fate = high branch (x > 0.6;
the low branch tops out at 0.35 and the high branch bottoms out at 0.89 for beta0 = 1.8).
Two test signals, both calibrated so the naive cell gets drive 1.15 x the upper fold:
  balanced (S1 = S2)  and  S1-only.

CLI: python shared_reading_model.py [checks | retention | factorial | all]   (factorial takes ~1 min)
"""
import numpy as np
from itertools import product

P = dict(R0=1.0, Kd=1.0, kappa=2.0, tau_R=100.0,
         eta=0.05, zeta=0.01, w0=1 / np.sqrt(2),
         beta0=1.8, n=2, K=1.0, gamma=1.0, eps=0.01, lam=0.05,
         T_prime=200.0, T_test=50.0, dt=0.1)
CONFIGS = list(product((0, 1), repeat=3))          # (receptor, decoding, attractor)
NAMES = ("receptor", "decoding", "attractor")
X_SEP = 0.6


# ---------------------------------------------------------------- attractor geometry
def folds(b, gamma=1.0):
    """Drive values a where dx/dt = a + b x^2/(1+x^2) - gamma x has a saddle-node."""
    x = np.linspace(1e-4, 10, 200001)
    a = gamma * x - b * x**2 / (1 + x**2)            # a(x) on the steady-state curve
    da = np.gradient(a, x)
    idx = np.where(np.diff(np.sign(da)) != 0)[0]
    return a[idx], x[idx]                            # (upper fold drive, lower fold drive), x there

def lock_threshold(beta0):
    """Smallest lambda for which a high state survives at REST (u = 0) with m = x:
       x (1 + x^2) gamma = beta0 (1 + lambda x) x^2   ->   (1 - beta0 lambda) x^2 - beta0 x + 1 = 0
       real root needs beta0^2 - 4 (1 - beta0 lambda) >= 0   ->   lambda_c = (1 - beta0^2/4) / beta0"""
    return (1 - beta0**2 / 4) / beta0

def calibrate(p):
    a_f, _ = folds(p["beta0"], p["gamma"])
    u_up = a_f.max()                                 # drive needed to jump to the high branch
    target = 1.15 * u_up
    alpha = 2 * np.sqrt(2) * target                  # S1-only test then needs S = 1
    s_bal = 1 / 3                                    # balanced test: alpha*sqrt2*S/(S+1) = target
    return dict(u_up=u_up, target=target, alpha=alpha,
                tests={"balanced": (s_bal, s_bal), "S1 only": (1.0, 0.0)})


# ---------------------------------------------------------------- model
def init_state(N, p):
    z = np.zeros(N)
    return dict(R1=np.full(N, p["R0"]), R2=np.full(N, p["R0"]),
                w1=np.full(N, p["w0"]), w2=np.full(N, p["w0"]), x=z.copy(), m=z.copy())

def deriv(s, S1, S2, cfg, p, alpha, coupled):
    rec, dec, att = cfg
    y1 = s["R1"] * S1 / (S1 + p["Kd"]); y2 = s["R2"] * S2 / (S2 + p["Kd"])
    u = s["w1"] * y1 + s["w2"] * y2
    z = s["x"] if coupled else u
    beta = p["beta0"] * (1 + p["lam"] * s["m"]) if att else p["beta0"]
    xn = s["x"] ** p["n"]
    d = dict(x=alpha * u + beta * xn / (p["K"] ** p["n"] + xn) - p["gamma"] * s["x"])
    if rec:
        d["R1"] = (p["R0"] / (1 + p["kappa"] * S1) - s["R1"]) / p["tau_R"]
        d["R2"] = (p["R0"] / (1 + p["kappa"] * S2) - s["R2"]) / p["tau_R"]
    if dec:
        d["w1"] = p["eta"] * (y1 * z - s["w1"] * z**2) - p["zeta"] * (s["w1"] - p["w0"])
        d["w2"] = p["eta"] * (y2 * z - s["w2"] * z**2) - p["zeta"] * (s["w2"] - p["w0"])
    if att:
        d["m"] = p["eps"] * (s["x"] - s["m"])
    return d

def rk4(s, S1, S2, cfg, p, alpha, coupled, dt):
    def add(a, b, h):
        return {k: a[k] + h * b.get(k, 0.0) for k in a}
    k1 = deriv(s, S1, S2, cfg, p, alpha, coupled)
    k2 = deriv(add(s, k1, dt / 2), S1, S2, cfg, p, alpha, coupled)
    k3 = deriv(add(s, k2, dt / 2), S1, S2, cfg, p, alpha, coupled)
    k4 = deriv(add(s, k3, dt), S1, S2, cfg, p, alpha, coupled)
    return {k: s[k] + dt / 6 * (k1.get(k, 0) + 2 * k2.get(k, 0) + 2 * k3.get(k, 0) + k4.get(k, 0)) for k in s}

def run_constant(s, S1, S2, T, cfg, p, alpha, coupled, dt):
    for _ in range(int(round(T / dt))):
        s = rk4(s, S1, S2, cfg, p, alpha, coupled, dt)
    return s

def run(cfg, hist, windows, p=P, coupled=False, dt=None):
    """hist: (S1, S2) arrays of shape (N, steps) on the dt grid for the priming epoch.
    Returns, for each window: state at test onset and x at end of each test pulse."""
    dt = p["dt"] if dt is None else dt
    cal = calibrate(p); alpha = cal["alpha"]
    S1h, S2h = hist
    s = init_state(S1h.shape[0], p)
    for t in range(S1h.shape[1]):
        s = rk4(s, S1h[:, t], S2h[:, t], cfg, p, alpha, coupled, dt)
    out, W_done = {}, 0.0
    for W in sorted(windows):
        s = run_constant(s, 0.0, 0.0, W - W_done, cfg, p, alpha, coupled, dt); W_done = W
        res = {"onset": {k: v.copy() for k, v in s.items()}}
        for name, (a1, a2) in cal["tests"].items():
            res[name] = run_constant(s, a1, a2, p["T_test"], cfg, p, alpha, coupled, dt)["x"]
        out[W] = res
    return out


# ---------------------------------------------------------------- histories
def random_histories(N, p=P, seed=1, dt=None):
    """1-4 pulses inside the 200-unit epoch. Each pulse: total amplitude log-uniform 0.1-5,
    split between S1 and S2 by a uniform fraction c, duration log-uniform 2-50."""
    dt = p["dt"] if dt is None else dt
    rng = np.random.default_rng(seed)
    steps = int(round(p["T_prime"] / dt)); t = np.arange(steps) * dt
    S1 = np.zeros((N, steps)); S2 = np.zeros((N, steps))
    for i in range(N):
        for _ in range(rng.integers(1, 5)):
            A = 10 ** rng.uniform(-1, np.log10(5)); c = rng.uniform()
            d = round(10 ** rng.uniform(np.log10(2), np.log10(50)), 1)        # edges on a 0.1 grid so
            t0 = round(rng.uniform(0, p["T_prime"] - d), 1)                   # every dt <= 0.1 sees the same input
            on = (t >= t0 - 1e-9) & (t < t0 + d - 1e-9)
            S1[i, on] += A * c; S2[i, on] += A * (1 - c)
    return S1, S2

def standard_priming(p=P, S1=1.0, S2=0.0, T=100.0, dt=None):
    """One pulse at the END of the epoch (so W is the true time since priming)."""
    dt = p["dt"] if dt is None else dt
    steps = int(round(p["T_prime"] / dt)); t = np.arange(steps) * dt
    on = t >= p["T_prime"] - T - 1e-9
    return (np.where(on, S1, 0.0)[None, :], np.where(on, S2, 0.0)[None, :])

def naive_hist(N, p=P, dt=None):
    dt = p["dt"] if dt is None else dt
    steps = int(round(p["T_prime"] / dt))
    return np.zeros((N, steps)), np.zeros((N, steps))


# ---------------------------------------------------------------- measurements
def divergence(xs, x_naive):
    """strength: SD of x across histories.  fate: share of histories whose fate differs from naive."""
    fate = xs > X_SEP
    return xs.std(), np.mean(fate != (x_naive > X_SEP)), fate.mean()

def factorial_effects(D):
    """D: dict config -> value. Standard 2^3 contrasts (on minus off, averaged)."""
    sign = lambda c, idx: np.prod([1 if c[i] else -1 for i in idx])
    eff = {}
    for idx in ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)):
        eff[" x ".join(NAMES[i] for i in idx)] = sum(sign(c, idx) * D[c] for c in CONFIGS) / 4
    return eff

def memory_horizon(Ws, disp, frac=0.1):
    """Output readouts pass through the bistable switch, so they can be step-like rather than
    exponential. Horizon = window where the effect last drops below frac x its peak (interpolated)."""
    disp = np.asarray(disp); thr = frac * disp.max()
    if disp.max() <= 1e-12:
        return np.nan
    above = np.where(disp > thr)[0]; j = above[-1]
    if j == len(Ws) - 1:
        return np.inf
    return float(np.interp(thr, [disp[j + 1], disp[j]], [Ws[j + 1], Ws[j]]))

def retention_time(Ws, disp):
    """Window at which displacement falls to 1/e of its W=0 value (linear interpolation)."""
    disp = np.asarray(disp); d0 = disp[0]
    if d0 <= 1e-12:
        return np.nan
    f = disp / d0
    below = np.where(f < np.exp(-1))[0]
    if len(below) == 0:
        return np.inf
    j = below[0]
    return float(np.interp(np.exp(-1), [f[j], f[j - 1]], [Ws[j], Ws[j - 1]]))


# ---------------------------------------------------------------- checks
def check_all_off(N=200, windows=(1, 10, 100)):
    """With every switch off, does any history survive the quiet window?"""
    H = random_histories(N); r = run((0, 0, 0), H, windows)
    return {W: {t: r[W][t].std() for t in ("balanced", "S1 only")} for W in windows}

def check_dt(N=50, windows=(10, 100)):
    H1 = random_histories(N, dt=0.1); H2 = random_histories(N, dt=0.05)
    a = run((1, 1, 1), H1, windows, dt=0.1); b = run((1, 1, 1), H2, windows, dt=0.05)
    return {W: max(np.abs(a[W][t] - b[W][t]).max() for t in ("balanced", "S1 only")) for W in windows}

def check_receptor_decay(windows=(0, 50, 100, 200)):
    r = run((1, 0, 0), standard_priming(), windows)
    D0 = P["R0"] - r[0]["onset"]["R1"][0]
    return [(W, P["R0"] - r[W]["onset"]["R1"][0], D0 * np.exp(-W / P["tau_R"])) for W in windows]

def check_decoding_forgetting(windows=(0, 100, 500, 2000)):
    out = {}
    for zeta in (0.0, 0.01):
        q = dict(P, zeta=zeta); r = run((0, 1, 0), standard_priming(q), windows, p=q)
        out[zeta] = [(W, np.hypot(r[W]["onset"]["w1"][0] - q["w0"], r[W]["onset"]["w2"][0] - q["w0"])) for W in windows]
    return out

def check_lock(lams=(0.05, 0.10, 0.11, 0.13, 0.15, 0.2, 0.3, 0.5), W=2000):
    out = []
    for lam in lams:
        q = dict(P, lam=lam); r = run((0, 0, 1), standard_priming(q), (W,), p=q)
        out.append((lam, r[W]["onset"]["x"][0], r[W]["onset"]["m"][0]))
    return lock_threshold(P["beta0"]), out


# ---------------------------------------------------------------- retention
RET_W = (0, 1, 2, 5, 10, 20, 50, 75, 100, 150, 200, 300, 500, 1000, 2000)

def measure_retention(p=P):
    """Each mechanism alone, standard priming (S1 = 1 for 100 units, ending at the window).
    State retention: 1/e time of the mechanism's own displacement.
    Output retention: 1/e time of |x_end - naive x_end| on the S1-only test."""
    rows = {}
    for cfg, label, disp in (((1, 0, 0), "receptor", lambda o: abs(p["R0"] - o["R1"][0])),
                             ((0, 1, 0), "decoding", lambda o: np.hypot(o["w1"][0] - p["w0"], o["w2"][0] - p["w0"])),
                             ((0, 0, 1), "attractor", lambda o: o["m"][0])):
        r = run(cfg, standard_priming(p), RET_W, p=p)
        nv = run(cfg, naive_hist(1, p), RET_W, p=p)          # same switches, no history
        st = [disp(r[W]["onset"]) for W in RET_W]
        outp = {t: [abs(r[W][t][0] - nv[W][t][0]) for W in RET_W] for t in ("balanced", "S1 only")}
        rows[label] = dict(state0=st[0], state_ret=retention_time(RET_W, st),
                           out=outp, out_peak={t: max(v) for t, v in outp.items()}, out_ret={t: memory_horizon(RET_W, v) for t, v in outp.items()})
    return rows


# ---------------------------------------------------------------- factorial
FAC_W = (1, 10, 100, 1000)

def factorial(lam, N=300, seed=1, windows=FAC_W):
    p = dict(P, lam=lam); H = random_histories(N, p, seed)
    res, naive_fate = {}, {}
    for cfg in CONFIGS:
        r = run(cfg, H, windows, p=p); nv = run(cfg, naive_hist(1, p), windows, p=p)
        naive_fate[cfg] = {W: {t: nv[W][t][0] > X_SEP for t in ("balanced", "S1 only")} for W in windows}
        res[cfg] = {W: {t: divergence(r[W][t], nv[W][t][0]) for t in ("balanced", "S1 only")} for W in windows}
    coupled = {}
    for cfg in ((0, 1, 1), (1, 1, 1)):
        r = run(cfg, H, windows, p=p, coupled=True); nv = run(cfg, naive_hist(1, p), windows, p=p, coupled=True)
        coupled[cfg] = {W: {t: divergence(r[W][t], nv[W][t][0]) for t in ("balanced", "S1 only")} for W in windows}
    return res, coupled, naive_fate


# ---------------------------------------------------------------- command line
def cfg_name(c):
    on = [NAMES[i] for i in range(3) if c[i]]
    return "+".join(on) if on else "none"

if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    cal = calibrate(P)
    if which in ("checks", "all"):
        print(f"SETUP: upper fold drive {cal['u_up']:.4f}, test drive {cal['target']:.4f}, alpha {cal['alpha']:.4f}")
        print("CHECK 1: all switches off -> SD of test response across 200 random histories")
        for W, d in check_all_off().items():
            print(f"  W {W:4d}: balanced {d['balanced']:.2e}  S1 only {d['S1 only']:.2e}")
        print("CHECK 2: dt 0.1 vs 0.05, all switches on, max |difference| in x_end")
        for W, e in check_dt().items():
            print(f"  W {W:4d}: {e:.2e}")
        print("CHECK 3: receptor deficit vs D0 exp(-W/tau_R)")
        for W, sim, pred in check_receptor_decay():
            print(f"  W {W:4d}: sim {sim:.6f}  analytic {pred:.6f}")
        print("CHECK 4: decoding weight displacement |w - w0| during the quiet window")
        for zeta, rows in check_decoding_forgetting().items():
            print(f"  zeta {zeta}: " + "  ".join(f"W={W}: {d:.4f}" for W, d in rows))
        lc, rows = check_lock()
        print(f"CHECK 5: attractor lock-in at rest. Analytic threshold lambda_c = (1 - beta0^2/4)/beta0 = {lc:.4f}")
        for lam, x, m in rows:
            b, a2 = P["beta0"], 1 - P["beta0"] * lam
            disc = b * b - 4 * a2
            pred = f"analytic high state {(b + np.sqrt(disc)) / (2 * a2):.3f}" if disc >= 0 else "no high state at rest"
            state = "LOCKED high" if x > X_SEP else "back to rest"
            print(f"  lambda {lam:.2f}: x at W=2000 {x:.3f}, m {m:.3f} -> {state:12s}  {pred}")
        print(f"  high state x = [beta0 + sqrt(beta0^2 - 4(1 - beta0 lambda))] / [2(1 - beta0 lambda)]; runaway for lambda >= 1/beta0 = {1/P['beta0']:.3f}")
    if which in ("retention", "all"):
        for lam in (0.05, 0.2):
            print(f"RETENTION (each mechanism alone, lambda {lam}); nominal timescales tau_R = 1/zeta = 1/eps = 100")
            for label, d in measure_retention(dict(P, lam=lam)).items():
                print(f"  {label:9s} state shift {d['state0']:.3f}, state 1/e time {d['state_ret']:6.1f} | output: "
                      + "; ".join(f"{t} peak effect {d['out_peak'][t]:.3f}, horizon {d['out_ret'][t]:.0f}" for t in ("balanced", "S1 only")))
    if which in ("factorial", "all"):
        for lam in (0.05, 0.2):
            res, coupled, nf = factorial(lam)
            print(f"FACTORIAL lambda {lam} ({'below' if lam < lock_threshold(P['beta0']) else 'above'} lock-in), 300 matched histories")
            for t in ("balanced", "S1 only"):
                print(f"  test: {t}   (naive fate high in all versions and windows: {all(nf[c][W][t] for c in CONFIGS for W in FAC_W)})")
                print("    config                       " + "".join(f"  W={W:<5d}SD / fate%" for W in FAC_W))
                for c in CONFIGS:
                    print(f"    {cfg_name(c):28s} " + "".join(f"  {res[c][W][t][0]:6.3f} / {100*res[c][W][t][1]:4.0f}%" for W in FAC_W))
                for c in coupled:
                    print(f"    {cfg_name(c) + ' (coupled)':28s} " + "".join(f"  {coupled[c][W][t][0]:6.3f} / {100*coupled[c][W][t][1]:4.0f}%" for W in FAC_W))
                print("    effects on strength SD:")
                for W in FAC_W:
                    e = factorial_effects({c: res[c][W][t][0] for c in CONFIGS})
                    print(f"      W {W:5d}: " + "  ".join(f"{k} {v:+.3f}" for k, v in e.items()))
                print("    effects on fate change (share of histories):")
                for W in FAC_W:
                    e = factorial_effects({c: res[c][W][t][1] for c in CONFIGS})
                    print(f"      W {W:5d}: " + "  ".join(f"{k} {v:+.2f}" for k, v in e.items()))
