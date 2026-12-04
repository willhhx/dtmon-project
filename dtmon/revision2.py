"""Second-round review analyses (BMC Research Notes, December 2026).

All BOCPD statistics compared here come from ONE untruncated Adams-MacKay pass per cohort and hazard, so window
members differ only in the window (reviewer points R1.1, R2 1.2 and 1.3). The run-length truncated versions used in
earlier drafts (D7 and D11, truncation 50) are kept as a sensitivity check.

Commands (run from the project root; see scripts/run_revision2.sh):
  python3 -m dtmon.revision2 bench     window family by observations and by share of the monitoring period,
                                       hazards, truncation check, delay, monitoring period, reliability inputs
  python3 -m dtmon.revision2 transfer  misspecification scenarios with the window family added
  python3 -m dtmon.revision2 resid     residual spread, autocorrelation and persistent offsets per scenario
  python3 -m dtmon.revision2 mouse     mouse tumour data with the window family added
  python3 -m dtmon.revision2 analyze   tables and json summary for the manuscript

Window definitions (n_t = number of monitored observations so far, L = planned monitoring period in model time):
  default   clip(floor(n_seen / 3), 2, 20) observations, n_seen counting burn-in observations (the usual BOCPD rule)
  W<w>      min(w, n_t) observations
  F<f>      the monitored observations made in the last f * L time units (share f of the planned period)
  full      n_t observations: posterior probability of a change since monitoring began (cBOCPD)
Any window at least as long as the monitored period equals 'full'.
"""
from __future__ import annotations
import argparse, json, os, time
import numpy as np
import pandas as pd
from scipy.special import gammaln, logsumexp

from .models import get_model, KIND_NAMES
from .simulate import make_population, observe
from .experiments import _truth, _residuals, SCHEME_ORDER, condition_grid
from .calibrate import calibrate_threshold, evaluate, per_patient_max, OUT_DET
from .detectors import Detector, CUSUM, ShiryaevRoberts, BOCPD, ConformalAlarm, MultiScale
from .newdet import CumBOCPD
from .revision import hier_boot, cell_tests, _load, _det_arrays

LEVELS = ("small", "medium", "large")
KINDS = (1, 2, 3)
WINDOWS = (5, 10, 20, 40, 80, 160)
FRACS = (0.125, 0.25, 0.5, 0.75)
HAZARDS = (1 / 50.0, 1 / 100.0, 1 / 250.0, 1 / 1000.0)
H_WINDOWS = (40, 80)                       # windows also run at the other hazards
DELTAS = {"glucose": (24.0, 72.0, 168.0), "tumor": (7.0, 14.0, 28.0)}


# ----------------------------------------------------------------------------------------------
def _tlog(x, mu, ka, al, be):
    nu = 2 * al
    s2 = be * (ka + 1) / (al * ka)
    return (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi * s2)
            - (nu + 1) / 2 * np.log1p((x - mu) ** 2 / (nu * s2)))


def _time_window_counts(R, frac, L):
    """Number of monitored observations with time in [t - frac * L, t], for every observation."""
    act = R.active & np.isfinite(R.Z)
    cnt = np.cumsum(act, axis=1)
    P, M = act.shape
    out = np.zeros((P, M), dtype=int)
    for i in range(P):
        t = R.Tm[i]
        j = np.searchsorted(t, t - frac * L, side="left")          # first index inside the window
        prev = np.where(j > 0, cnt[i, np.maximum(j - 1, 0)], 0)
        out[i] = cnt[i] - prev
    return out


def bocpd_scan(R, hazard=1 / 100.0, windows=WINDOWS, fracs=FRACS, L=None, recent=20,
               mu0=0.0, kappa0=1.0, alpha0=1.0, beta0=1.0):
    """One untruncated Adams-MacKay pass (Normal-Gamma model, constant hazard). Returns log-odds statistics
    {'default', 'W<w>', 'F<f>', 'full'} of P(r_t < k | x) for the window sizes k defined in the module docstring.
    Run lengths are never truncated: the arrays hold every possible run length (0 .. number of observations)."""
    P, M = R.Z.shape
    K = M + 1
    h = hazard
    logp = np.full((P, K), -np.inf)
    logp[:, 0] = 0.0
    mu = np.full((P, K), mu0); be = np.full((P, K), beta0)
    valid = np.isfinite(R.Z)
    Z = np.nan_to_num(R.Z)
    act = R.active & valid
    n_seen = np.cumsum(valid, axis=1)
    n_mon = np.cumsum(act, axis=1)
    recs = {"default": np.clip(np.floor(n_seen / 3.0), 2, recent).astype(int), "full": n_mon}
    for w in windows:
        recs[f"W{w}"] = np.minimum(w, n_mon)
    if fracs:
        if L is None:
            raise ValueError("L (planned monitoring period) is needed for time-share windows")
        for f in fracs:
            recs[f"F{f:g}"] = _time_window_counts(R, f, L)
    out = {k: np.full((P, M), np.nan) for k in recs}
    lh, l1h = np.log(h), np.log1p(-h)
    rows = np.arange(P)
    # kappa and alpha depend only on the run length r (kappa0 + r, alpha0 + r / 2): precompute their terms
    r_ = np.arange(K)
    ka_r, al_r = kappa0 + r_, alpha0 + 0.5 * r_
    nu_r = 2 * al_r
    c_r = gammaln((nu_r + 1) / 2) - gammaln(nu_r / 2) - 0.5 * np.log(nu_r * np.pi) \
        - 0.5 * np.log((ka_r + 1) / (al_r * ka_r))
    sc_r = (ka_r + 1) / (al_r * ka_r) * nu_r                 # nu * s2 = be * sc_r
    for m in range(M):
        v = valid[:, m]
        if not v.any():
            continue
        w = min(m + 2, K)                                   # bins that can carry mass after this step
        s = slice(0, w)
        x = Z[:, m][:, None]
        bw = be[:, :w - 1]
        lp = c_r[None, :w - 1] - 0.5 * np.log(bw) \
            - (nu_r[None, :w - 1] + 1) / 2 * np.log1p((x - mu[:, :w - 1]) ** 2 / (bw * sc_r[None, :w - 1]))
        lg = logp[:, :w - 1] + lp
        nl = np.full((P, w), -np.inf)
        nl[:, 1:] = lg + l1h
        nl[:, 0] = logsumexp(lg, axis=1) + lh
        nl -= logsumexp(nl, axis=1, keepdims=True)
        vv = v[:, None]
        kw_ = ka_r[None, :w - 1]
        dx = x - mu[:, :w - 1]
        new_mu = np.concatenate([np.full((P, 1), mu0), mu[:, :w - 1] + dx / (kw_ + 1)], 1)
        new_be = np.concatenate([np.full((P, 1), beta0), bw + kw_ * dx ** 2 / (2 * (kw_ + 1))], 1)
        logp[:, s] = np.where(vv, nl, logp[:, s])
        mu[:, s] = np.where(vv, new_mu, mu[:, s]); be[:, s] = np.where(vv, new_be, be[:, s])
        pr = np.exp(logp[:, s])
        head = np.cumsum(pr, axis=1)                         # head[:, k-1] = P(r < k)
        tail = np.cumsum(pr[:, ::-1], axis=1)[:, ::-1]       # tail[:, k]   = P(r >= k)
        tail = np.concatenate([tail, np.zeros((P, 1))], 1)
        a = act[:, m]
        for key, rec in recs.items():
            k = np.clip(rec[:, m], 1, w)
            hd, tl = head[rows, k - 1], tail[rows, k]
            val = np.log(np.maximum(hd, 1e-300)) - np.log(np.maximum(tl, 1e-300))
            out[key][:, m] = np.where(a, val, np.nan)
    return {k: np.where(R.active, s_, np.nan) for k, s_ in out.items()}


class FamilyMember(Detector):
    """A member of the untruncated BOCPD family as a Detector (shares one filter pass per cohort via R.cache)."""

    def __init__(self, key, hazard=1 / 100.0, windows=WINDOWS, fracs=FRACS, L=None):
        self.key, self.hazard, self.windows, self.fracs, self.L = key, hazard, windows, fracs, L
        self.name = f"B_{key}" if abs(hazard - 0.01) < 1e-12 else f"B_{key}_h{int(round(1 / hazard))}"

    def stat(self, R):
        ck = f"_family_{self.hazard}"
        if ck not in R.cache:
            R.cache[ck] = bocpd_scan(R, self.hazard, self.windows, self.fracs if self.L else (), self.L)
        return R.cache[ck][self.key]


def family_detectors(L, hazards=HAZARDS):
    dets = []
    for h in hazards:
        if abs(h - 0.01) < 1e-12:
            keys = ["default"] + [f"W{w}" for w in WINDOWS] + [f"F{f:g}" for f in FRACS] + ["full"]
            dets += [FamilyMember(k, h, WINDOWS, FRACS, L) for k in keys]
        else:
            keys = ["default"] + [f"W{w}" for w in H_WINDOWS] + ["full"]
            dets += [FamilyMember(k, h, H_WINDOWS, (), L) for k in keys]
    return dets


def baseline_detectors():
    """Established comparators plus the run-length truncated BOCPD versions of earlier drafts (truncation 50)."""
    return [CUSUM(), ShiryaevRoberts(), ConformalAlarm(), MultiScale(), BOCPD(), CumBOCPD()]


# ----------------------------------------------------------------------------------------------
def run_condition(cond, P=500, seed=2026, alpha=0.05, cache_dir=None, keep_traj=False):
    """Same cohorts, seeds and calibration as the main benchmark and the first-round revision."""
    t0 = time.time()
    model = get_model(cond["model"])
    noise, scheme = cond.get("noise", 0.1), cond.get("scheme", "dense")
    obs_seed = seed + 3000 + int(round(noise * 1000)) + 7 * SCHEME_ORDER.index(scheme)
    L = model.horizon - model.burn_in
    t_q, t_h = model.burn_in + L / 4.0, model.burn_in + L / 2.0

    def resid(pop, y, f, os_):
        co = observe(model, pop, y, f, scheme, noise, os_, 0.0, "random", 0.0)
        return _residuals(model, pop, co, "ekf", True, 0.03, 0.05, 1.0)

    dets = baseline_detectors() + family_detectors(L)
    pop_c = make_population(model, P, seed + 1000, 1.0, 0.05, 0.05, 0.5)
    yc, f0 = _truth(model, pop_c, 0, "medium", 0, seed + 1000, P, cache_dir)
    Rc = resid(pop_c, yc, f0, obs_seed + 11)
    for d in dets:
        d.fit(Rc)
    n_mon = int(np.median((Rc.active & np.isfinite(Rc.Z)).sum(1)))
    n_burn = int(np.median((~Rc.active & np.isfinite(Rc.Z)).sum(1)))
    cal = {}
    for d in dets:
        s = d.stat_cached(Rc)
        mx = per_patient_max(s, Rc.Tm)
        th = calibrate_threshold(s, Rc.Tm, alpha)
        cal[d.name] = dict(threshold=th, cal_far=float(np.mean(mx > th)), tie_frac=float(np.mean(np.isclose(mx, th))),
                           thr_q=calibrate_threshold(s, Rc.Tm, alpha, t_to=t_q),
                           thr_h=calibrate_threshold(s, Rc.Tm, alpha, t_to=t_h))
    del Rc

    pop_e = make_population(model, P, seed + 2000, 1.0, 0.05, 0.05, 0.5)
    y0, fe = _truth(model, pop_e, 0, "medium", 0, seed + 2000, P, cache_dir)
    R0 = resid(pop_e, y0, fe, obs_seed + 22)
    far_rows, curve_rows = [], []
    grid_t = model.burn_in + L * np.linspace(0.05, 1.0, 20)
    curve_set = {"D4_cusum", "D6_sr", "D8_conformal", "D9_multiscale", "B_default", "B_W40", "B_W80", "B_F0.5",
                 "B_full"}
    for d in dets:
        s = d.stat_cached(R0)
        c = cal[d.name]
        mx = per_patient_max(s, R0.Tm)
        mx_h = per_patient_max(s, R0.Tm, t_to=t_h)
        far_rows.append(dict(variant=d.name, far=float(np.mean(mx > c["threshold"])),
                             far_2x_from_half=float(np.mean(mx > c["thr_h"])),
                             far_2x_from_quarter=float(np.mean(mx_h > c["thr_q"])),
                             far_4x_from_quarter=float(np.mean(mx > c["thr_q"])), **c))
        if d.name in curve_set:
            for tt in grid_t:
                curve_rows.append(dict(variant=d.name, t_frac=(tt - model.burn_in) / L,
                                       far=float(np.mean(per_patient_max(s, R0.Tm, t_to=tt) > c["thr_q"]))))

    # reliability inputs for the full-horizon posterior probability, per patient (cohort 0 = null)
    bins = np.linspace(0, 1, 11)
    rel = np.zeros((1 + len(KINDS) * len(LEVELS), P, 10, 3))   # per bin: count, sum of p, sum of outcome
    bri = np.zeros((1 + len(KINDS) * len(LEVELS), P, 3))       # per patient: count, sum of (p - y)^2, sum of outcome

    def add_rel(ci, stat, Tm, onset):
        pr = 1.0 / (1.0 + np.exp(-np.clip(stat, -50, 50)))
        ok = np.isfinite(stat)
        y = (Tm >= np.asarray(onset)[:, None]).astype(float)       # null cohort: onset = inf, outcome 0
        b = np.clip(np.digitize(pr, bins) - 1, 0, 9)
        for j in range(10):
            sel = ok & (b == j)
            rel[ci, :, j, 0] = sel.sum(1)
            rel[ci, :, j, 1] = np.where(sel, pr, 0).sum(1)
            rel[ci, :, j, 2] = np.where(sel, y, 0).sum(1)
        bri[ci, :, 0] = ok.sum(1)
        bri[ci, :, 1] = np.where(ok, (pr - y) ** 2, 0).sum(1)
        bri[ci, :, 2] = np.where(ok, y, 0).sum(1)

    add_rel(0, R0.cache["_family_0.01"]["full"], R0.Tm, np.full(P, np.inf))
    del R0
    pat_rows, traj, ci = [], None, 0
    for kind in KINDS:
        for lv in LEVELS:
            ci += 1
            y, f = _truth(model, pop_e, kind, lv, "random", seed + 2000, P, cache_dir)
            R = resid(pop_e, y, f, obs_seed + 22)
            for d in dets:
                ev = evaluate(d.stat_cached(R), R.Tm, cal[d.name]["threshold"], f.onset, model.horizon)
                pat_rows.append(pd.DataFrame(dict(variant=d.name, kind=KIND_NAMES[kind], level=lv,
                                                  patient=np.arange(P), outcome=ev["outcome"].astype(int),
                                                  delay=ev["delay"].astype(float), onset=f.onset.astype(float))))
            add_rel(ci, R.cache["_family_0.01"]["full"], R.Tm, f.onset)
            if keep_traj and kind == 3 and lv == "medium":
                traj = dict(Tm=R.Tm[:50], Z=R.Z[:50], active=R.active[:50], onset=f.onset[:50],
                            d7=R.cache["B_default"][:50], d11=R.cache["B_full"][:50],
                            thr7=cal["B_default"]["threshold"], thr11=cal["B_full"]["threshold"])
            del R
    meta = dict(model=model.name, noise=noise, scheme=scheme)
    pats = pd.concat(pat_rows, ignore_index=True)
    far = pd.DataFrame(far_rows)
    curve = pd.DataFrame(curve_rows)
    for dfr in (pats, far, curve):
        for k, v in meta.items():
            dfr[k] = v
    far["n_monitored_median"], far["n_burnin_median"], far["horizon_monitored"] = n_mon, n_burn, L
    print(f"  [revision2 {model.name} noise={noise} scheme={scheme}] done in {time.time() - t0:.0f}s", flush=True)
    return dict(pats=pats, far=far, curve=curve, rel=rel, bri=bri, traj=traj)


def _cid(c):
    return f"{c['model']}_{c['scheme']}_{c['noise']}"


def _run_save(cond, out, kw):
    cid = _cid(cond)
    done = os.path.join(out, f"far_{cid}.csv")
    if os.path.exists(done):
        return cid
    keep = cond["model"] == "tumor" and cond["scheme"] == "moderate" and cond["noise"] == 0.1
    r = run_condition(cond, keep_traj=keep, **kw)
    r["pats"].to_csv(os.path.join(out, f"pats_{cid}.csv.gz"), index=False)
    r["curve"].to_csv(os.path.join(out, f"curve_{cid}.csv"), index=False)
    np.save(os.path.join(out, f"rel_{cid}.npy"), r["rel"])
    np.save(os.path.join(out, f"brier_{cid}.npy"), r["bri"])
    if r["traj"] is not None:
        np.savez_compressed(os.path.join(out, "trajectories_tumor_moderate.npz"), **r["traj"])
    r["far"].to_csv(done, index=False)          # written last: marks the condition as complete
    return cid


def cmd_bench(a):
    out = os.path.join(a.out, "revision2", "bench")
    os.makedirs(out, exist_ok=True)
    conds = condition_grid(models=a.models, noises=a.noises, schemes=a.schemes)
    conds = sorted(conds, key=lambda c: c["scheme"] != "dense")        # longest conditions first
    kw = dict(P=a.n_patients, seed=a.seed, alpha=a.alpha, cache_dir=os.path.join(a.out, "cache"))
    if a.n_jobs == 1:
        for c in conds:
            _run_save(c, out, kw)
    else:
        from joblib import Parallel, delayed
        Parallel(n_jobs=a.n_jobs)(delayed(_run_save)(c, out, kw) for c in conds)


# ----------------------------------------------------------------------------------------------
def transfer_detectors(model_name):
    m = get_model(model_name)
    L = m.horizon - m.burn_in
    keys = ["default", "W20", "W40", "W80", "F0.25", "F0.5", "full"]
    return [CUSUM(), ShiryaevRoberts(), ConformalAlarm(), MultiScale()] + \
        [FamilyMember(k, 0.01, (20, 40, 80), (0.25, 0.5), L) for k in keys]


def cmd_transfer(a):
    from .extra import power_transfer
    out = os.path.join(a.out, "revision2")
    os.makedirs(out, exist_ok=True)
    S = []
    for m in a.models:
        _, _, s = power_transfer(m, n_patients=a.n_patients, seed=a.seed, alpha=a.alpha, n_jobs=a.n_jobs,
                                 detectors=transfer_detectors(m), cache_dir=os.path.join(a.out, "cache"))
        S.append(s)
        print(f"[revision2 transfer] {m} done", flush=True)
    S = pd.concat(S, ignore_index=True)
    S.to_csv(os.path.join(out, "transfer_summary.csv"), index=False)
    print(S.pivot_table(index=["model", "shift"], columns="detector", values="far").round(3).to_string())


def cmd_resid(a):
    """Unperturbed patients under each scenario: residual spread, lag-1 autocorrelation and persistent offsets
    (|mean of the monitored residuals| x sqrt(n) above 2, i.e. a mean offset beyond what N(0, 1) noise gives)."""
    from .extra import default_shifts, _null_R
    rows = []
    for mname in a.models:
        model = get_model(mname)
        for j, (lab, tc) in enumerate(default_shifts()):
            R = _null_R(model, tc, a.n_patients, a.seed + 5000 + j, a.seed + 100 + j, os.path.join(a.out, "cache"))
            r1, sd, off, sl = [], [], [], []
            for i in range(R.Z.shape[0]):
                sel = R.active[i] & np.isfinite(R.Z[i])
                z, t = R.Z[i][sel], R.Tm[i][sel]
                if z.size < 5:
                    continue
                zc = z - z.mean()
                r1.append(float(np.sum(zc[1:] * zc[:-1]) / max(np.sum(zc ** 2), 1e-12)))
                sd.append(float(np.std(z)))
                off.append(float(abs(z.mean()) * np.sqrt(z.size)))
                tt = (t - t.mean()) / max(t.std(), 1e-12)                   # standardised trend coefficient
                sl.append(float(abs(np.sum(tt * z)) / np.sqrt(z.size)))
            off, sl = np.array(off), np.array(sl)
            rows.append(dict(model=mname, shift=lab, patients=len(r1), sd_median=float(np.median(sd)),
                             lag1_acf_median=float(np.median(r1)),
                             frac_offset=float(np.mean(off > 2)), frac_trend=float(np.mean(sl > 2)),
                             frac_offset_or_trend=float(np.mean((off > 2) | (sl > 2)))))
    d = pd.DataFrame(rows)
    os.makedirs(os.path.join(a.out, "revision2"), exist_ok=True)
    d.to_csv(os.path.join(a.out, "revision2", "residual_diagnostics.csv"), index=False)
    print(d.round(3).to_string(index=False))


def cmd_mouse(a):
    from .realdata import load_series, run_realdata
    out = os.path.join(a.out, "revision2")
    os.makedirs(out, exist_ok=True)
    series = load_series(a.csv, "id", "time", "value", min_obs=a.k_burn + 4)
    keys = ["default", "W5", "W10", "full"]
    dets = [CUSUM(), ShiryaevRoberts(), ConformalAlarm(), MultiScale()] + \
        [FamilyMember(k, 0.01, (5, 10), (), None) for k in keys]
    far, pw, info = run_realdata(series, k_burn=a.k_burn, alpha=a.alpha, n_splits=a.n_splits, seed=a.seed,
                                 detectors=dets)
    far.to_csv(os.path.join(out, "mouse_far.csv"), index=False)
    pw.to_csv(os.path.join(out, "mouse_power.csv"), index=False)
    json.dump(info, open(os.path.join(out, "mouse_info.json"), "w"), indent=2, default=str)
    print(info)
    print(far.round(3).to_string(index=False))
    print(pw.pivot_table(index="detector", columns="magnitude_sigma", values="power").round(3).to_string())


def cmd_equiv(a):
    """Untruncated full window vs the exact no-change array; truncation 50 (earlier drafts) vs untruncated."""
    from .revision import bocpd_family
    rows = []
    for mname, scheme in [("tumor", "dense"), ("tumor", "moderate"), ("glucose", "dense"), ("glucose", "moderate")]:
        model = get_model(mname)
        P = a.n_patients
        pop = make_population(model, P, a.seed + 2000, 1.0, 0.05, 0.05, 0.5)
        y, f = _truth(model, pop, 3, "medium", "random", a.seed + 2000, P, os.path.join(a.out, "cache"))
        obs_seed = a.seed + 3000 + 100 + 7 * SCHEME_ORDER.index(scheme)
        R = _residuals(model, pop, observe(model, pop, y, f, scheme, 0.1, obs_seed + 22, 0.0, "random", 0.0),
                       "ekf", True, 0.03, 0.05, 1.0)
        M = R.Z.shape[1]
        fam = bocpd_scan(R, 0.01, (), ())
        q = bocpd_family(R, rmax=M + 1, windows=())["cum"]
        ok = np.isfinite(fam["full"])
        pf = lambda s: 1 / (1 + np.exp(-np.clip(s[ok], -50, 50)))
        d_full = np.abs(pf(fam["full"]) - pf(q))
        d_t50 = np.abs(pf(CumBOCPD().stat(R)) - pf(fam["full"]))
        d_d7 = np.abs(pf(BOCPD().stat(R)) - pf(fam["default"]))
        rows.append(dict(model=mname, scheme=scheme, n_obs=M, patients=P, full_vs_nochange_array_max=float(d_full.max()),
                         full_trunc50_vs_untrunc_mean=float(d_t50.mean()), full_trunc50_vs_untrunc_max=float(d_t50.max()),
                         default_trunc50_vs_untrunc_mean=float(d_d7.mean()), default_trunc50_vs_untrunc_max=float(d_d7.max())))
    d = pd.DataFrame(rows)
    os.makedirs(os.path.join(a.out, "revision2"), exist_ok=True)
    d.to_csv(os.path.join(a.out, "revision2", "equivalence.csv"), index=False)
    print(d.to_string(index=False))


# ----------------------------------------------------------------------------------------------
FAMILY_ORDER = ["B_W5", "B_W10", "B_W20", "B_W40", "B_W80", "B_W160", "B_full"]
FRAC_ORDER = ["B_F0.125", "B_F0.25", "B_F0.5", "B_F0.75", "B_full"]


def _rel_tables(base, P_boot=1000, seed=0):
    """Reliability of the full-horizon posterior probability; intervals by bootstrap over patients."""
    out = os.path.join(base, "bench")
    rng = np.random.default_rng(seed)
    res, rows = {}, []
    for m in ("glucose", "tumor"):
        arrs = [np.load(os.path.join(out, f)) for f in sorted(os.listdir(out)) if f.startswith(f"rel_{m}_")]
        if not arrs:
            continue
        A = np.concatenate([x.transpose(1, 0, 2, 3).reshape(x.shape[1], -1, 3) for x in arrs], 0)
        # A: (patients x conditions, cohorts x bins, 3); a unit is one patient of one condition (all its cohorts)
        units = A.reshape(A.shape[0], -1, 10, 3).sum(1)               # (units, bins, 3)
        n, sp, sy = units[..., 0], units[..., 1], units[..., 2]

        def stats(idx):
            N, SP, SY = n[idx].sum(0), sp[idx].sum(0), sy[idx].sum(0)
            pi = SY.sum() / N.sum()
            return N, SP, SY, pi
        N, SP, SY, pi = stats(np.arange(n.shape[0]))
        boot = []
        for _ in range(P_boot):
            idx = rng.integers(0, n.shape[0], n.shape[0])
            Nb, SPb, SYb, pib = stats(idx)
            boot.append((SYb / np.maximum(Nb, 1), pib))
        fr = np.array([b[0] for b in boot])
        for j in range(10):
            rows.append(dict(model=m, bin_lo=j / 10, n=int(N[j]), mean_p=float(SP[j] / max(N[j], 1)),
                             obs_freq=float(SY[j] / max(N[j], 1)),
                             lo=float(np.nanquantile(fr[:, j], .025)), hi=float(np.nanquantile(fr[:, j], .975))))
        res[m] = dict(share_changed=float(pi), n_obs=int(N.sum()), units=int(n.shape[0]))
    return pd.DataFrame(rows), res


def cmd_analyze(a):
    base = os.path.join(a.out, "revision2")
    out = os.path.join(base, "bench")
    pats, far, curve = _load(out, "pats_"), _load(out, "far_"), _load(out, "curve_")
    pats["det"] = (pats.outcome == OUT_DET).astype(float)
    res = {}

    # overview by twin and by twin x scheme
    det = pats.groupby(["model", "variant"]).det.mean().rename("detection")
    fcols = ["far", "far_2x_from_half", "far_2x_from_quarter", "far_4x_from_quarter", "cal_far", "tie_frac"]
    ov = pd.concat([det, far.groupby(["model", "variant"])[fcols].mean()], axis=1).reset_index()
    ov.to_csv(os.path.join(base, "overview.csv"), index=False)
    dets = pats.groupby(["model", "scheme", "variant"]).det.mean().rename("detection")
    ovs = pd.concat([dets, far.groupby(["model", "scheme", "variant"])[fcols + ["n_monitored_median",
                                                                                "n_burnin_median"]].mean()], axis=1)
    ovs.reset_index().to_csv(os.path.join(base, "overview_by_scheme.csv"), index=False)

    # calibration flags
    bad = far[(far.cal_far < 0.02) | (far.far > 0.10)]
    bad.to_csv(os.path.join(base, "calibration_flags.csv"), index=False)
    res["calibration_flags"] = bad.groupby(["model", "scheme", "variant"]).size().reset_index(name="n_cond") \
        .to_dict("records")

    # paired comparisons: overall, without sparse cells, and per scheme
    ref = "B_default"
    comps = [(v, ref) for v in FAMILY_ORDER + FRAC_ORDER[:-1]] + \
            [("B_full", "D6_sr"), ("B_full", "D4_cusum"), ("B_W80", "B_full"), ("B_W40", "B_full"),
             ("B_F0.5", "B_full"), ("B_F0.25", "B_full"), ("D7_bocpd", ref), ("D11_cumbocpd", "B_full"),
             ("D11_cumbocpd", "D7_bocpd")] + \
            [(f"B_full_h{k}", f"B_default_h{k}") for k in (50, 250, 1000)] + \
            [(f"B_full_h{k}", "B_full") for k in (50, 250, 1000)] + [(f"B_default_h{k}", ref) for k in (50, 250, 1000)]
    rows = []
    for A, B in comps:
        arr_all = _det_arrays(pats, A, B)
        for m in ("glucose", "tumor"):
            for scope in ["all", "no_sparse"] + SCHEME_ORDER:
                arrs = {k: v for k, v in arr_all.items() if k[0] == m and
                        (scope == "all" or (scope == "no_sparse" and k[1] != "sparse") or k[1] == scope)}
                if not arrs:
                    continue
                est, lo, hi = hier_boot(arrs, a.n_boot)
                ct = cell_tests(arrs)
                rows.append(dict(model=m, A=A, B=B, scope=scope,
                                 detA=float(np.mean([v[0].mean() for v in arrs.values()])),
                                 detB=float(np.mean([v[1].mean() for v in arrs.values()])),
                                 diff=est, lo=lo, hi=hi, **ct))
    cmp_df = pd.DataFrame(rows)
    cmp_df.to_csv(os.path.join(base, "comparisons.csv"), index=False)

    # delay
    drows, crow, cur = [], [], []
    keyv = ["D4_cusum", "D6_sr", "D8_conformal", "D9_multiscale", "B_default", "B_W20", "B_W40", "B_W80",
            "B_F0.25", "B_F0.5", "B_full"]
    for m in ("glucose", "tumor"):
        model = get_model(m)
        for v in keyv:
            for scope in ["all"] + SCHEME_ORDER:
                g = pats[(pats.model == m) & (pats.variant == v) & ((pats.scheme == scope) if scope != "all" else True)]
                if g.empty:
                    continue
                dl = np.where(g.outcome == OUT_DET, g.delay, np.inf)
                r = dict(model=m, variant=v, scope=scope, detection=float((g.outcome == OUT_DET).mean()))
                for D in DELTAS[m]:
                    r[f"within_{int(D)}"] = float(np.mean(dl <= D))
                r["rmst"] = float(np.mean(np.minimum(dl, model.horizon - g.onset.values)))
                r["median_delay_detected"] = float(np.median(dl[np.isfinite(dl)])) if np.isfinite(dl).any() else np.nan
                drows.append(r)
        for A, B in (("B_full", "B_default"), ("B_full", "D6_sr"), ("B_W40", "B_default"), ("B_W80", "B_default"),
                     ("B_F0.5", "B_default"), ("B_full", "B_F0.5")):
            g = pats[(pats.model == m) & pats.variant.isin([A, B])]
            w = g.pivot_table(index=["scheme", "noise", "kind", "level", "patient"], columns="variant", values="delay")
            if A not in w or B not in w:
                continue
            both = w.dropna()
            dd = both[A] - both[B]
            crow.append(dict(model=m, A=A, B=B, n_both=int(len(both)), median_A=float(both[A].median()),
                             median_B=float(both[B].median()), median_paired_diff=float(dd.median()),
                             frac_A_earlier=float(np.mean(dd < 0)), frac_equal=float(np.mean(dd == 0)),
                             frac_A_later=float(np.mean(dd > 0))))
        grid = np.linspace(0, model.horizon - model.t_change, 41)
        for v in ["D4_cusum", "D6_sr", "D8_conformal", "D9_multiscale", "B_default", "B_W40", "B_F0.5", "B_full"]:
            g = pats[(pats.model == m) & (pats.variant == v)]
            if g.empty:
                continue
            dl = np.where(g.outcome == OUT_DET, g.delay, np.inf)
            for t in grid:
                cur.append(dict(model=m, variant=v, t=t, detected=float(np.mean(dl <= t))))
    pd.DataFrame(drows).to_csv(os.path.join(base, "delay.csv"), index=False)
    pd.DataFrame(crow).to_csv(os.path.join(base, "delay_conditional.csv"), index=False)
    pd.DataFrame(cur).to_csv(os.path.join(base, "delay_curve.csv"), index=False)
    curve.groupby(["model", "variant", "t_frac"]).far.mean().reset_index() \
        .to_csv(os.path.join(base, "far_curve.csv"), index=False)

    # reliability
    rel_df, rel_res = _rel_tables(base)
    rel_df.to_csv(os.path.join(base, "reliability.csv"), index=False)
    res["reliability"] = rel_res
    bdir = out
    if True:
        rng = np.random.default_rng(1)
        for m in ("glucose", "tumor"):
            fs = [np.load(os.path.join(bdir, f)) for f in sorted(os.listdir(bdir)) if f.startswith(f"brier_{m}_")]
            if not fs:
                continue
            U = np.concatenate([x.sum(0) for x in fs], 0)          # units = patient within condition, (n, se, y)

            def bss(u):
                n, se, y = u[:, 0].sum(), u[:, 1].sum(), u[:, 2].sum()
                pi = y / n
                bs = se / n
                return bs, pi, 1 - bs / (pi * (1 - pi))
            bs, pi, sk = bss(U)
            bt = np.array([bss(U[rng.integers(0, len(U), len(U))]) for _ in range(a.n_boot)])
            res["reliability"][m].update(brier=bs, brier_lo=float(np.quantile(bt[:, 0], .025)),
                                         brier_hi=float(np.quantile(bt[:, 0], .975)), share_changed_exact=pi,
                                         brier_ref=pi * (1 - pi), skill=sk, skill_lo=float(np.quantile(bt[:, 2], .025)),
                                         skill_hi=float(np.quantile(bt[:, 2], .975)))
    json.dump(res, open(os.path.join(base, "summary.json"), "w"), indent=2, default=str)
    pd.set_option("display.width", 250)
    print(ov.round(3).to_string(index=False))
    print(json.dumps(res, indent=1, default=str))


def main(argv=None):
    p = argparse.ArgumentParser(prog="dtmon.revision2")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in [("bench", cmd_bench), ("transfer", cmd_transfer), ("resid", cmd_resid), ("mouse", cmd_mouse),
                     ("equiv", cmd_equiv), ("analyze", cmd_analyze)]:
        sp = sub.add_parser(name)
        sp.add_argument("--out", default="results")
        sp.add_argument("--seed", type=int, default=2026)
        sp.add_argument("--alpha", type=float, default=0.05)
        sp.add_argument("--n-patients", type=int, default=500 if name == "bench" else 300)
        sp.add_argument("--n-jobs", type=int, default=1)
        sp.add_argument("--n-boot", type=int, default=2000)
        sp.add_argument("--n-splits", type=int, default=100)
        sp.add_argument("--models", nargs="+", default=["glucose", "tumor"])
        sp.add_argument("--noises", nargs="+", type=float, default=[0.05, 0.1, 0.2, 0.4])
        sp.add_argument("--schemes", nargs="+", default=["dense", "moderate", "sparse", "realistic"])
        sp.add_argument("--csv", default="data/tumor.csv")
        sp.add_argument("--k-burn", type=int, default=5)
        sp.set_defaults(fn=fn)
    a = p.parse_args(argv)
    t0 = time.time()
    a.fn(a)
    print(f"[revision2 {a.cmd}] finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
