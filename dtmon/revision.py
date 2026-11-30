"""Analyses requested in peer review of the cBOCPD research note (BMC Research Notes, 2026).

Commands (run from the project root; see scripts/run_revision.sh):
  python3 -m dtmon.revision bench    -> window, hazard, horizon, delay and calibration analyses on the 32-condition grid
  python3 -m dtmon.revision equiv    -> numerical check: cBOCPD == 1 - P(run started before monitoring) (untruncated)
  python3 -m dtmon.revision acf      -> residual autocorrelation and spread under the misspecification scenarios
  python3 -m dtmon.revision mouse    -> per-mouse observation counts of the real-data subset
  python3 -m dtmon.revision analyze  -> tables (hierarchical bootstrap, multiplicity control, delay, horizon, hazards)

Definitions used throughout
  * BOCPD-W: posterior probability that the current run started within the last min(W, n) monitored
    observations, where n is the number of monitored observations so far. W = inf gives the probability that a
    change has occurred at any time since monitoring began, i.e. cBOCPD (D11).
  * D7 (default BOCPD): window clip(floor(n_seen/3), 2, 20), run length truncated at 50.
  * Detection: first alarm at or after the onset. Patients in perturbed cohorts who alarm before the onset count
    as not detected (they are false alarms).
"""
from __future__ import annotations
import argparse, json, os, time
import numpy as np
import pandas as pd
from scipy.special import gammaln, logsumexp
from scipy.stats import binomtest

from .models import get_model, KIND_NAMES
from .simulate import make_population, observe
from .experiments import _truth, _residuals, SCHEME_ORDER, condition_grid
from .calibrate import calibrate_threshold, evaluate, per_patient_max, OUT_DET, OUT_FA
from .detectors import CUSUM, ShiryaevRoberts, BOCPD, ConformalAlarm, MultiScale
from .newdet import CumBOCPD

LEVELS = ("small", "medium", "large")
KINDS = (1, 2, 3)
WINDOWS = (5, 10, 20, 40, 80)
HAZARDS = (1 / 50.0, 1 / 100.0, 1 / 250.0, 1 / 1000.0)
RMAX = 100
DELTAS = {"glucose": (24.0, 72.0, 168.0), "tumor": (7.0, 14.0, 28.0)}     # model time units (h, d)
NAMES = {"D4_cusum": "CUSUM", "D6_sr": "Shiryaev-Roberts", "D7_bocpd": "BOCPD", "D8_conformal": "Conformal",
         "D9_multiscale": "Multi-scale", "D11_cumbocpd": "cBOCPD"}


# ----------------------------------------------------------------------------------------------
def _tlog(x, mu, ka, al, be):
    nu = 2 * al
    s2 = be * (ka + 1) / (al * ka)
    return (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi * s2)
            - (nu + 1) / 2 * np.log1p((x - mu) ** 2 / (nu * s2)))


def bocpd_family(R, hazard=1 / 100.0, rmax=RMAX, windows=WINDOWS, recent=20,
                 mu0=0.0, kappa0=1.0, alpha0=1.0, beta0=1.0):
    """One Adams-MacKay pass (Normal-Gamma model, run length truncated at rmax, last bin absorbs) returning
    several alarm statistics as log-odds:
      'default'  window clip(floor(n_seen/3), 2, recent)  (the D7 rule)
      'W<w>'     window min(w, n_monitored)
      'cum'      P(change since monitoring began), tracked exactly with a no-change mass array (cBOCPD)."""
    P, M = R.Z.shape
    h = hazard
    logp = np.full((P, rmax + 1), -np.inf)
    logp[:, 0] = 0.0
    logq = logp.copy()
    mu = np.full((P, rmax + 1), mu0); ka = np.full((P, rmax + 1), kappa0)
    al = np.full((P, rmax + 1), alpha0); be = np.full((P, rmax + 1), beta0)
    valid = np.isfinite(R.Z)
    Z = np.nan_to_num(R.Z)
    n_seen = np.zeros(P)
    n_mon = np.zeros(P)
    rl = np.arange(rmax + 1)[None, :]
    out = {k: np.full((P, M), np.nan) for k in ["default", "cum"] + [f"W{w}" for w in windows]}

    def shift(a, a0):
        b = np.empty_like(a); b[:, 0] = a0; b[:, 1:] = a[:, :-1]; b[:, -1] = a[:, -1]; return b

    def grow(lg):
        g = lg + np.log1p(-h)
        n = np.full_like(lg, -np.inf); n[:, 1:] = g[:, :-1]; n[:, -1] = np.logaddexp(n[:, -1], g[:, -1]); return n

    def window_logodds(rec):
        pr = np.exp(logsumexp(np.where(rl < rec[:, None], logp, -np.inf), axis=1))
        pr = np.clip(pr, 1e-9, 1 - 1e-9)
        return np.log(pr / (1 - pr))

    for m in range(M):
        v = valid[:, m]
        if not v.any():
            continue
        a = R.active[:, m] & v
        n_seen = n_seen + v
        n_mon = n_mon + a
        x = Z[:, m][:, None]
        lp = _tlog(x, mu, ka, al, be)
        lg = logp + lp
        nl = grow(lg)
        nl[:, 0] = logsumexp(lg, axis=1) + np.log(h)
        norm = logsumexp(nl, axis=1, keepdims=True)
        nl = nl - norm
        nq = grow(logq + lp) - norm
        nq = np.where(a[:, None], nq, nl)
        vv = v[:, None]
        mu_n = (ka * mu + x) / (ka + 1)
        be_n = be + ka * (x - mu) ** 2 / (2 * (ka + 1))
        logp = np.where(vv, nl, logp); logq = np.where(vv, nq, logq)
        mu = np.where(vv, shift(mu_n, mu0), mu); be = np.where(vv, shift(be_n, beta0), be)
        ka = np.where(vv, shift(ka + 1, kappa0), ka); al = np.where(vv, shift(al + 0.5, alpha0), al)
        out["default"][:, m] = window_logodds(np.clip(np.floor(n_seen / 3.0), 2, recent))
        for w in windows:
            out[f"W{w}"][:, m] = window_logodds(np.minimum(w, np.maximum(n_mon, 1)))
        lnc = np.minimum(logsumexp(logq, axis=1), -1e-12)
        out["cum"][:, m] = np.log(-np.expm1(lnc)) - lnc
    return {k: np.where(R.active, s, np.nan) for k, s in out.items()}


def variant_stats(R, fitted):
    """All statistics for one cohort. `fitted` holds the baseline detectors fitted on the calibration cohort."""
    S = {}
    for d in fitted:
        S[d.name] = d.stat(R)
    for h in HAZARDS:
        fam = bocpd_family(R, hazard=h, windows=WINDOWS if h == 1 / 100.0 else ())
        tag = f"h{int(round(1 / h))}"
        S[f"cBOCPD_{tag}"] = fam["cum"]
        S[f"BOCPD_{tag}"] = fam["default"]
        if h == 1 / 100.0:
            for w in WINDOWS:
                S[f"BOCPD_W{w}"] = fam[f"W{w}"]
    return S


def baseline_detectors():
    return [CUSUM(), ShiryaevRoberts(), BOCPD(), ConformalAlarm(), MultiScale(), CumBOCPD()]


# ----------------------------------------------------------------------------------------------
def run_condition_rev(cond, P=500, seed=2026, alpha=0.05, cache_dir=None, keep_traj=False):
    """Same cohorts, seeds and calibration as experiments.run_condition (results for the six baseline
    detectors reproduce the main benchmark exactly)."""
    t0 = time.time()
    model = get_model(cond["model"])
    noise, scheme = cond.get("noise", 0.1), cond.get("scheme", "dense")
    obs_seed = seed + 3000 + int(round(noise * 1000)) + 7 * SCHEME_ORDER.index(scheme)
    L = model.horizon - model.burn_in
    t_q, t_h = model.burn_in + L / 4.0, model.burn_in + L / 2.0

    def resid(pop, y, f, os_):
        co = observe(model, pop, y, f, scheme, noise, os_, 0.0, "random", 0.0)
        return _residuals(model, pop, co, "ekf", True, 0.03, 0.05, 1.0)

    # calibration cohort
    pop_c = make_population(model, P, seed + 1000, 1.0, 0.05, 0.05, 0.5)
    yc, f0 = _truth(model, pop_c, 0, "medium", 0, seed + 1000, P, cache_dir)
    Rc = resid(pop_c, yc, f0, obs_seed + 11)
    fitted = baseline_detectors()
    for d in fitted:
        d.fit(Rc)
    Sc = variant_stats(Rc, fitted)
    n_mon = int(np.median((Rc.active & np.isfinite(Rc.Z)).sum(1)))
    n_burn = int(np.median((~Rc.active & np.isfinite(Rc.Z)).sum(1)))
    thr, cal_rows = {}, []
    for k, s in Sc.items():
        thr[k] = calibrate_threshold(s, Rc.Tm, alpha)
        mx = per_patient_max(s, Rc.Tm)
        cal_rows.append(dict(variant=k, threshold=thr[k], cal_far=float(np.mean(mx > thr[k])),
                             tie_frac=float(np.mean(np.isclose(mx, thr[k]))),
                             thr_q=calibrate_threshold(s, Rc.Tm, alpha, t_to=t_q),
                             thr_h=calibrate_threshold(s, Rc.Tm, alpha, t_to=t_h)))
    cal = pd.DataFrame(cal_rows).set_index("variant")
    del Rc, Sc

    # evaluation cohorts (same patients, common random numbers)
    pop_e = make_population(model, P, seed + 2000, 1.0, 0.05, 0.05, 0.5)
    y0, fe = _truth(model, pop_e, 0, "medium", 0, seed + 2000, P, cache_dir)
    R0 = resid(pop_e, y0, fe, obs_seed + 22)
    S0 = variant_stats(R0, fitted)
    far_rows = []
    grid_t = model.burn_in + L * np.linspace(0.05, 1.0, 20)
    curve_rows = []
    for k, s in S0.items():
        mx = per_patient_max(s, R0.Tm)
        mx_h = per_patient_max(s, R0.Tm, t_to=t_h)
        c = cal.loc[k]
        far_rows.append(dict(variant=k, far=float(np.mean(mx > c.threshold)),
                             far_2x_from_half=float(np.mean(mx > c.thr_h)),
                             far_2x_from_quarter=float(np.mean(mx_h > c.thr_q)),
                             far_4x_from_quarter=float(np.mean(mx > c.thr_q)),
                             cal_far=c.cal_far, tie_frac=c.tie_frac, threshold=c.threshold))
        if k in ("D4_cusum", "D6_sr", "D7_bocpd", "D11_cumbocpd", "D8_conformal", "D9_multiscale"):
            for tt in grid_t:   # cumulative false alarms over monitoring time, threshold from a quarter window
                curve_rows.append(dict(variant=k, t_frac=(tt - model.burn_in) / L,
                                       far=float(np.mean(per_patient_max(s, R0.Tm, t_to=tt) > c.thr_q))))
    del R0

    pat_rows, rel = [], {}
    traj = None
    bins = np.linspace(0, 1, 11)
    rel_acc = np.zeros((3, 10))
    brier = [0.0, 0]

    def add_rel(stat, Tm, onset):
        pr = 1.0 / (1.0 + np.exp(-np.clip(stat, -50, 50)))
        ok = np.isfinite(stat)
        truth = (Tm >= np.asarray(onset)[:, None]).astype(float)
        p, y = pr[ok], truth[ok]
        b = np.clip(np.digitize(p, bins) - 1, 0, 9)
        rel_acc[0] += np.bincount(b, minlength=10)
        rel_acc[1] += np.bincount(b, weights=p, minlength=10)
        rel_acc[2] += np.bincount(b, weights=y, minlength=10)
        brier[0] += float(np.sum((p - y) ** 2)); brier[1] += int(p.size)

    s_null_cum = S0["D11_cumbocpd"]
    add_rel(s_null_cum, np.where(np.isfinite(s_null_cum), 0.0, 0.0) + 0.0, np.full(P, np.inf))  # null: truth 0
    del S0
    for kind in KINDS:
        for lv in LEVELS:
            y, f = _truth(model, pop_e, kind, lv, "random", seed + 2000, P, cache_dir)
            R = resid(pop_e, y, f, obs_seed + 22)
            S = variant_stats(R, fitted)
            add_rel(S["D11_cumbocpd"], R.Tm, f.onset)
            for k, s in S.items():
                ev = evaluate(s, R.Tm, cal.loc[k, "threshold"], f.onset, model.horizon)
                for i in range(P):
                    pat_rows.append((k, KIND_NAMES[kind], lv, i, int(ev["outcome"][i]), float(ev["delay"][i]),
                                     float(f.onset[i])))
            if keep_traj and kind == 3 and lv == "medium":
                traj = dict(Tm=R.Tm[:50], Z=R.Z[:50], active=R.active[:50], onset=f.onset[:50],
                            d7=S["D7_bocpd"][:50], d11=S["D11_cumbocpd"][:50],
                            thr7=cal.loc["D7_bocpd", "threshold"], thr11=cal.loc["D11_cumbocpd", "threshold"])
            del R, S
    meta = dict(model=model.name, noise=noise, scheme=scheme)
    pats = pd.DataFrame(pat_rows, columns=["variant", "kind", "level", "patient", "outcome", "delay", "onset"])
    far = pd.DataFrame(far_rows)
    curve = pd.DataFrame(curve_rows)
    relt = pd.DataFrame(dict(bin_lo=bins[:-1], n=rel_acc[0], sum_p=rel_acc[1], sum_y=rel_acc[2]))
    for dfr in (pats, far, curve, relt):
        for c, v in meta.items():
            dfr[c] = v
    far["n_monitored_median"] = n_mon
    far["n_burnin_median"] = n_burn
    far["horizon_monitored"] = L
    relt["brier_sum"] = brier[0]
    relt["brier_n"] = brier[1]
    print(f"  [revision {model.name} noise={noise} scheme={scheme}] done in {time.time() - t0:.0f}s", flush=True)
    return dict(pats=pats, far=far, curve=curve, rel=relt, traj=traj)


def _cond_id(c):
    return f"{c['model']}_{c['scheme']}_{c['noise']}"


def _run_save(cond, out, kw):
    cid = _cond_id(cond)
    done = os.path.join(out, f"far_{cid}.csv")
    if os.path.exists(done):
        return cid
    keep = cond["model"] == "tumor" and cond["scheme"] == "moderate" and cond["noise"] == 0.1
    r = run_condition_rev(cond, keep_traj=keep, **kw)
    r["pats"].to_csv(os.path.join(out, f"pats_{cid}.csv.gz"), index=False)
    r["curve"].to_csv(os.path.join(out, f"curve_{cid}.csv"), index=False)
    r["rel"].to_csv(os.path.join(out, f"rel_{cid}.csv"), index=False)
    if r["traj"] is not None:
        np.savez_compressed(os.path.join(out, "trajectories_tumor_moderate.npz"), **r["traj"])
    r["far"].to_csv(done, index=False)      # written last: marks the condition as complete
    return cid


def cmd_bench(a):
    out = os.path.join(a.out, "revision", "bench")
    os.makedirs(out, exist_ok=True)
    conds = condition_grid(models=a.models, noises=a.noises, schemes=a.schemes)
    kw = dict(P=a.n_patients, seed=a.seed, alpha=a.alpha, cache_dir=os.path.join(a.out, "cache"))
    if a.n_jobs == 1:
        for c in conds:
            _run_save(c, out, kw)
    else:
        from joblib import Parallel, delayed
        Parallel(n_jobs=a.n_jobs)(delayed(_run_save)(c, out, kw) for c in conds)


# ----------------------------------------------------------------------------------------------
def cmd_equiv(a):
    """cBOCPD (q-array, run length truncated at 50) against 1 - P(r_t >= n_monitored) from an untruncated filter."""
    rows = []
    for mname, scheme in [("tumor", "moderate"), ("tumor", "dense"), ("glucose", "moderate")]:
        model = get_model(mname)
        P = a.n_patients
        pop = make_population(model, P, a.seed + 2000, 1.0, 0.05, 0.05, 0.5)
        y, f = _truth(model, pop, 3, "medium", "random", a.seed + 2000, P, os.path.join(a.out, "cache"))
        obs_seed = a.seed + 3000 + 100 + 7 * SCHEME_ORDER.index(scheme)
        co = observe(model, pop, y, f, scheme, 0.1, obs_seed + 22, 0.0, "random", 0.0)
        R = _residuals(model, pop, co, "ekf", True, 0.03, 0.05, 1.0)
        M = R.Z.shape[1]
        exact = bocpd_family(R, rmax=M + 1, windows=())["cum"]                  # no truncation
        trunc = CumBOCPD().stat(R)                                              # D11 as used in the paper
        big = bocpd_family(R, rmax=M + 1, windows=(10 ** 6,))["W1000000"]       # window = n_monitored, no q array
        ok = np.isfinite(exact) & np.isfinite(trunc)
        pe, pt = 1 / (1 + np.exp(-exact[ok])), 1 / (1 + np.exp(-trunc[ok]))
        pb = 1 / (1 + np.exp(-big[ok]))
        rows.append(dict(model=mname, scheme=scheme, n_obs=M, patients=P,
                         max_abs_diff_prob_qarray_vs_fullwindow_untruncated=float(np.max(np.abs(pe - pb))),
                         max_abs_diff_prob_truncated50_vs_untruncated=float(np.max(np.abs(pe - pt))),
                         mean_abs_diff_prob_truncated50_vs_untruncated=float(np.mean(np.abs(pe - pt)))))
    d = pd.DataFrame(rows)
    os.makedirs(os.path.join(a.out, "revision"), exist_ok=True)
    d.to_csv(os.path.join(a.out, "revision", "equivalence.csv"), index=False)
    print(d.to_string(index=False))


def cmd_acf(a):
    from .extra import default_shifts, _null_R
    rows = []
    for mname in a.models:
        model = get_model(mname)
        for j, (lab, tc) in enumerate(default_shifts()):
            R = _null_R(model, tc, a.n_patients, a.seed + 5000 + j, a.seed + 100 + j, os.path.join(a.out, "cache"))
            r1, sd, n_sig = [], [], 0
            for i in range(R.Z.shape[0]):
                z = R.Z[i][R.active[i] & np.isfinite(R.Z[i])]
                if z.size < 5:
                    continue
                zc = z - z.mean()
                r = float(np.sum(zc[1:] * zc[:-1]) / max(np.sum(zc ** 2), 1e-12))
                r1.append(r); sd.append(float(np.std(z)))
                n_sig += abs(r) > 1.96 / np.sqrt(z.size)
            rows.append(dict(model=mname, shift=lab, patients=len(r1), lag1_acf_median=float(np.median(r1)),
                             lag1_acf_iqr=f"{np.quantile(r1, .25):.2f} to {np.quantile(r1, .75):.2f}",
                             frac_patients_lag1_significant=n_sig / max(len(r1), 1),
                             sd_median=float(np.median(sd))))
    d = pd.DataFrame(rows)
    os.makedirs(os.path.join(a.out, "revision"), exist_ok=True)
    d.to_csv(os.path.join(a.out, "revision", "residual_acf.csv"), index=False)
    print(d.round(3).to_string(index=False))


def cmd_mouse(a):
    from .realdata import load_series
    s = load_series(a.csv, "id", "time", "value", min_obs=a.k_burn + 4)
    allm = load_series(a.csv, "id", "time", "value", min_obs=1)
    n = np.array([v[0].size for v in s.values()])
    nall = np.array([v[0].size for v in allm.values()])
    span = np.array([v[0][-1] - v[0][0] for v in s.values()])
    d = dict(mice_in_file=len(allm), obs_all_median=float(np.median(nall)), mice_used=len(s),
             obs_used_median=float(np.median(n)), obs_used_min=int(n.min()), obs_used_max=int(n.max()),
             days_followed_median=float(np.median(span)), days_min=float(span.min()), days_max=float(span.max()))
    os.makedirs(os.path.join(a.out, "revision"), exist_ok=True)
    json.dump(d, open(os.path.join(a.out, "revision", "mouse_counts.json"), "w"), indent=2)
    print(json.dumps(d, indent=2))


# ----------------------------------------------------------------------------------------------
def _load(out, prefix):
    fs = sorted(f for f in os.listdir(out) if f.startswith(prefix))
    return pd.concat([pd.read_csv(os.path.join(out, f)) for f in fs], ignore_index=True)


def _det_arrays(pats, A, B):
    """Per condition: detection matrices (cells x patients) for variants A and B."""
    out = {}
    sub = pats[pats.variant.isin([A, B])].copy()
    sub["det"] = (sub.outcome == OUT_DET).astype(float)
    for (m, sch, nz), g in sub.groupby(["model", "scheme", "noise"]):
        w = g.pivot_table(index=["kind", "level", "patient"], columns="variant", values="det")
        cells = w.index.droplevel("patient").unique()
        Pn = w.index.get_level_values("patient").nunique()
        a = w[A].values.reshape(len(cells), Pn)
        b = w[B].values.reshape(len(cells), Pn)
        out[(m, sch, nz)] = (a, b, list(cells))
    return out


def hier_boot(arrs, n_boot=2000, seed=0):
    """Two-level bootstrap: conditions (noise x scheme) with replacement, then patients within each condition
    (a patient keeps all of its cells). Returns mean difference and 95% interval."""
    rng = np.random.default_rng(seed)
    keys = list(arrs)
    per_pat = [(arrs[k][0] - arrs[k][1]).mean(0) for k in keys]       # mean over the 9 cells per patient
    est = float(np.mean([d.mean() for d in per_pat]))
    bs = np.empty(n_boot)
    for b in range(n_boot):
        ci = rng.integers(0, len(keys), len(keys))
        bs[b] = np.mean([per_pat[c][rng.integers(0, per_pat[c].size, per_pat[c].size)].mean() for c in ci])
    return est, float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


def cell_tests(arrs, min_effect=0.05, q=0.05):
    """Exact McNemar test per cell with Benjamini-Hochberg control over all cells."""
    rows = []
    for k, (a, b, cells) in arrs.items():
        for j, c in enumerate(cells):
            n10 = int(np.sum((a[j] == 1) & (b[j] == 0))); n01 = int(np.sum((a[j] == 0) & (b[j] == 1)))
            p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 > 0 else 1.0
            rows.append(dict(cond=k, cell=c, diff=float(a[j].mean() - b[j].mean()), p=p))
    d = pd.DataFrame(rows)
    m = len(d)
    order = np.argsort(d.p.values)
    adj = np.empty(m)
    prev = 1.0
    for r, i in enumerate(order[::-1]):
        rank = m - r
        prev = min(prev, d.p.values[i] * m / rank)
        adj[i] = prev
    d["q"] = adj
    return dict(cells=m, gain=int(((d.q < q) & (d["diff"] >= min_effect)).sum()),
                loss=int(((d.q < q) & (d["diff"] <= -min_effect)).sum()),
                any_sig=int((d.q < q).sum()))


def cmd_analyze(a):
    base = os.path.join(a.out, "revision")
    out = os.path.join(base, "bench")
    pats = _load(out, "pats_")
    far = _load(out, "far_")
    curve = _load(out, "curve_")
    rel = _load(out, "rel_")
    res = {}

    # 1. detection and false alarms of every variant
    pats["det"] = (pats.outcome == OUT_DET).astype(float)
    det = pats.groupby(["model", "variant"]).det.mean().rename("detection")
    farm = far.groupby(["model", "variant"])[["far", "far_2x_from_half", "far_2x_from_quarter",
                                              "far_4x_from_quarter"]].mean()
    overview = pd.concat([det, farm], axis=1).reset_index()
    overview.to_csv(os.path.join(base, "variants_overview.csv"), index=False)

    # 2. calibration problems: realised calibration-cohort FAR below 0.02 (threshold sits on a tie)
    bad = far[(far.cal_far < 0.02) | (far.far > 0.10)][["model", "scheme", "noise", "variant", "cal_far",
                                                        "tie_frac", "far", "n_monitored_median",
                                                        "n_burnin_median"]]
    bad.to_csv(os.path.join(base, "calibration_flags.csv"), index=False)
    res["calibration_flags"] = bad.groupby(["model", "scheme", "variant"]).size().reset_index(name="n_cond") \
        .to_dict("records")
    res["monitoring"] = far[far.variant == "D11_cumbocpd"].groupby(["model", "scheme"])[
        ["n_monitored_median", "n_burnin_median", "horizon_monitored"]].first().reset_index().to_dict("records")

    # 3. paired comparisons with hierarchical bootstrap and multiplicity control
    comps = [("D11_cumbocpd", "D7_bocpd"), ("D11_cumbocpd", "D6_sr")] + \
            [(f"BOCPD_W{w}", "D7_bocpd") for w in WINDOWS] + [("cBOCPD_h100", "D7_bocpd")] + \
            [(f"cBOCPD_h{int(round(1 / h))}", "D7_bocpd") for h in HAZARDS if h != 1 / 100.0] + \
            [(f"cBOCPD_h{int(round(1 / h))}", "D6_sr") for h in HAZARDS] + \
            [("D11_cumbocpd", f"BOCPD_W{w}") for w in WINDOWS]
    rows = []
    for A, B in comps:
        arr_all = _det_arrays(pats, A, B)
        for m in ("glucose", "tumor"):
            for excl in (False, True):
                arrs = {k: v for k, v in arr_all.items() if k[0] == m and not (excl and k[1] == "sparse")}
                if not arrs:
                    continue
                est, lo, hi = hier_boot(arrs, a.n_boot)
                ct = cell_tests(arrs)
                rows.append(dict(model=m, A=A, B=B, excl_sparse=excl, detA=float(np.mean([v[0].mean() for v in arrs.values()])),
                                 detB=float(np.mean([v[1].mean() for v in arrs.values()])),
                                 diff=est, lo=lo, hi=hi, **ct))
    cmp_df = pd.DataFrame(rows)
    cmp_df.to_csv(os.path.join(base, "comparisons.csv"), index=False)

    # 4. delay-aware measures
    drows = []
    for m in ("glucose", "tumor"):
        hz = get_model(m).horizon
        for v in ["D4_cusum", "D6_sr", "D7_bocpd", "D8_conformal", "D9_multiscale", "D11_cumbocpd", "BOCPD_W20", "BOCPD_W40",
                  "BOCPD_W80", "cBOCPD_h1000"]:
            g = pats[(pats.model == m) & (pats.variant == v)]
            if g.empty:
                continue
            dl = np.where(g.outcome == OUT_DET, g.delay, np.inf)
            r = dict(model=m, variant=v, detection=float((g.outcome == OUT_DET).mean()))
            for D in DELTAS[m]:
                r[f"within_{int(D)}"] = float(np.mean(dl <= D))
            rem = hz - g.onset.values
            r["rmst"] = float(np.mean(np.minimum(dl, rem)))           # restricted mean time to detection
            r["median_delay_detected"] = float(np.median(dl[np.isfinite(dl)])) if np.isfinite(dl).any() else np.nan
            drows.append(r)
    delay_df = pd.DataFrame(drows)
    delay_df.to_csv(os.path.join(base, "delay.csv"), index=False)
    # conditional delay among patients detected by both methods
    crow = []
    for m in ("glucose", "tumor"):
        for A, B in (("D11_cumbocpd", "D7_bocpd"), ("D11_cumbocpd", "D6_sr"), ("D11_cumbocpd", "BOCPD_W40"),
                     ("D11_cumbocpd", "BOCPD_W80")):
            g = pats[(pats.model == m) & pats.variant.isin([A, B])]
            w = g.pivot_table(index=["scheme", "noise", "kind", "level", "patient"], columns="variant",
                              values="delay")
            both = w.dropna()
            dd = both[A] - both[B]
            crow.append(dict(model=m, A=A, B=B, n_both=int(len(both)), median_A=float(both[A].median()),
                             median_B=float(both[B].median()), median_paired_diff=float(dd.median()),
                             frac_A_earlier=float(np.mean(dd < 0)), frac_equal=float(np.mean(dd == 0))))
    pd.DataFrame(crow).to_csv(os.path.join(base, "delay_conditional.csv"), index=False)
    # detection probability against time since onset (for the figure)
    cur = []
    for m in ("glucose", "tumor"):
        hz = get_model(m).horizon
        grid = np.linspace(0, hz - get_model(m).t_change, 41)
        for v in ["D4_cusum", "D6_sr", "D7_bocpd", "D9_multiscale", "D11_cumbocpd", "BOCPD_W40", "BOCPD_W80"]:
            g = pats[(pats.model == m) & (pats.variant == v)]
            dl = np.where(g.outcome == OUT_DET, g.delay, np.inf)
            for t in grid:
                cur.append(dict(model=m, variant=v, t=t, detected=float(np.mean(dl <= t))))
    pd.DataFrame(cur).to_csv(os.path.join(base, "delay_curve.csv"), index=False)

    # 5. horizon: false alarms when the monitoring period exceeds the calibrated period
    hor = far.groupby(["model", "variant"])[["far", "far_2x_from_half", "far_2x_from_quarter",
                                             "far_4x_from_quarter"]].mean().reset_index()
    hor.to_csv(os.path.join(base, "horizon.csv"), index=False)
    curve.groupby(["model", "variant", "t_frac"]).far.mean().reset_index() \
        .to_csv(os.path.join(base, "far_curve.csv"), index=False)

    # 6. reliability of the cBOCPD posterior probability
    rr = []
    for m in ("glucose", "tumor"):
        g = rel[rel.model == m]
        t = g.groupby("bin_lo")[["n", "sum_p", "sum_y"]].sum().reset_index()
        t["mean_p"], t["obs_freq"] = t.sum_p / t.n, t.sum_y / t.n
        t["model"] = m
        rr.append(t)
        bs = g.drop_duplicates(["scheme", "noise"])
        res[f"brier_{m}"] = float(bs.brier_sum.sum() / bs.brier_n.sum())
    pd.concat(rr).to_csv(os.path.join(base, "reliability.csv"), index=False)

    json.dump(res, open(os.path.join(base, "summary.json"), "w"), indent=2, default=str)
    pd.set_option("display.width", 250)
    print(overview.round(3).to_string(index=False))
    print(cmp_df.round(3).to_string(index=False))
    print(delay_df.round(3).to_string(index=False))
    print(pd.read_csv(os.path.join(base, "delay_conditional.csv")).round(3).to_string(index=False))
    print(hor[hor.variant.isin(list(NAMES) + ["BOCPD_W80", "cBOCPD_h1000", "cBOCPD_h250"])].round(3)
          .to_string(index=False))
    print(bad.round(3).to_string(index=False))
    print(json.dumps(res, indent=1, default=str))


def main(argv=None):
    p = argparse.ArgumentParser(prog="dtmon.revision")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in [("bench", cmd_bench), ("equiv", cmd_equiv), ("acf", cmd_acf), ("mouse", cmd_mouse),
                     ("analyze", cmd_analyze)]:
        sp = sub.add_parser(name)
        sp.add_argument("--out", default="results")
        sp.add_argument("--seed", type=int, default=2026)
        sp.add_argument("--alpha", type=float, default=0.05)
        sp.add_argument("--n-patients", type=int, default=500 if name == "bench" else 300)
        sp.add_argument("--n-jobs", type=int, default=1)
        sp.add_argument("--n-boot", type=int, default=2000)
        sp.add_argument("--models", nargs="+", default=["glucose", "tumor"])
        sp.add_argument("--noises", nargs="+", type=float, default=[0.05, 0.1, 0.2, 0.4])
        sp.add_argument("--schemes", nargs="+", default=["dense", "moderate", "sparse", "realistic"])
        sp.add_argument("--csv", default="data/tumor.csv")
        sp.add_argument("--k-burn", type=int, default=5)
        sp.set_defaults(fn=fn)
    a = p.parse_args(argv)
    t0 = time.time()
    a.fn(a)
    print(f"[revision {a.cmd}] finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
