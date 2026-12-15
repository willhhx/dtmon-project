"""Table S6 (third revision): false-alarm probability beyond the calibrated period, by sampling scheme.

Runs only the calibration cohort and the unperturbed evaluation cohort of dtmon.revision2.run_condition
(same seeds and detectors), so the far_* columns equal those of `python -m dtmon.revision2 bench`.

    python3 scripts/far_by_scheme.py --out results/revision3 --n-jobs 2
"""
import argparse, glob, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dtmon import revision2 as r2

SCHEMES = ["dense", "moderate", "realistic", "sparse"]
UNCAL = {("glucose", "sparse", v) for v in ["B_default", "B_F0.125", "B_F0.25"]}   # Table S7
COLS = ["far", "far_2x_from_half", "far_2x_from_quarter", "far_4x_from_quarter"]


def far_condition(cond, P=500, seed=2026, alpha=0.05, cache_dir=None):
    t0 = time.time()
    model = r2.get_model(cond["model"])
    noise, scheme = cond["noise"], cond["scheme"]
    obs_seed = seed + 3000 + int(round(noise * 1000)) + 7 * r2.SCHEME_ORDER.index(scheme)
    L = model.horizon - model.burn_in
    t_q, t_h = model.burn_in + L / 4.0, model.burn_in + L / 2.0

    def resid(pop, y, f, os_):
        co = r2.observe(model, pop, y, f, scheme, noise, os_, 0.0, "random", 0.0)
        return r2._residuals(model, pop, co, "ekf", True, 0.03, 0.05, 1.0)

    dets = r2.baseline_detectors() + r2.family_detectors(L)
    pop_c = r2.make_population(model, P, seed + 1000, 1.0, 0.05, 0.05, 0.5)
    yc, f0 = r2._truth(model, pop_c, 0, "medium", 0, seed + 1000, P, cache_dir)
    Rc = resid(pop_c, yc, f0, obs_seed + 11)
    for d in dets:
        d.fit(Rc)
    cal = {}
    for d in dets:
        s = d.stat_cached(Rc)
        cal[d.name] = dict(threshold=r2.calibrate_threshold(s, Rc.Tm, alpha),
                           thr_q=r2.calibrate_threshold(s, Rc.Tm, alpha, t_to=t_q),
                           thr_h=r2.calibrate_threshold(s, Rc.Tm, alpha, t_to=t_h))
    del Rc
    pop_e = r2.make_population(model, P, seed + 2000, 1.0, 0.05, 0.05, 0.5)
    y0, fe = r2._truth(model, pop_e, 0, "medium", 0, seed + 2000, P, cache_dir)
    R0 = resid(pop_e, y0, fe, obs_seed + 22)
    rows = []
    for d in dets:
        s, c = d.stat_cached(R0), cal[d.name]
        mx, mx_h = r2.per_patient_max(s, R0.Tm), r2.per_patient_max(s, R0.Tm, t_to=t_h)
        rows.append(dict(variant=d.name, far=float(np.mean(mx > c["threshold"])),
                         far_2x_from_half=float(np.mean(mx > c["thr_h"])),
                         far_2x_from_quarter=float(np.mean(mx_h > c["thr_q"])),
                         far_4x_from_quarter=float(np.mean(mx > c["thr_q"])), **c))
    df = pd.DataFrame(rows)
    df["model"], df["noise"], df["scheme"] = model.name, noise, scheme
    print(f"  [far {model.name} noise={noise} {scheme}] {time.time() - t0:.0f}s", flush=True)
    return df


def _job(c, raw, kw):
    f = os.path.join(raw, f"far_{c['model']}_{c['scheme']}_{c['noise']}.csv")
    if not os.path.exists(f):
        far_condition(c, **kw).to_csv(f, index=False)


def tabulate(raw):
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(raw, "far_*.csv")))])
    by = d.groupby(["model", "variant", "scheme"])[COLS].mean().reset_index()
    by["calibrated"] = [(m, s, v) not in UNCAL for m, s, v in zip(by.model, by.scheme, by.variant)]
    out = []
    for (m, v), x in by.groupby(["model", "variant"]):
        ok = x[x.calibrated]
        for c in COLS:
            row = dict(model=m, variant=v, measure=c)
            for s in SCHEMES:
                y = x[x.scheme == s]
                row[s] = float(y[c].iloc[0]) if len(y) and bool(y.calibrated.iloc[0]) else np.nan
            row["all_calibrated"] = ok[c].mean()
            row["without_sparse"] = ok[ok.scheme != "sparse"][c].mean()
            out.append(row)
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/revision3")
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--n-patients", type=int, default=500)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--models", nargs="+", default=["glucose", "tumor"])
    p.add_argument("--noises", nargs="+", type=float, default=[0.05, 0.1, 0.2, 0.4])
    p.add_argument("--schemes", nargs="+", default=SCHEMES)
    a = p.parse_args()
    raw = os.path.join(a.out, "far_raw"); os.makedirs(raw, exist_ok=True)
    conds = r2.condition_grid(models=a.models, noises=a.noises, schemes=a.schemes)
    conds = sorted(conds, key=lambda c: c["scheme"] != "dense")
    kw = dict(P=a.n_patients, seed=a.seed, cache_dir=os.path.join("results", "cache"))
    if a.n_jobs == 1:
        for c in conds:
            _job(c, raw, kw)
    else:
        from joblib import Parallel, delayed
        Parallel(n_jobs=a.n_jobs)(delayed(_job)(c, raw, kw) for c in conds)
    t = tabulate(raw)
    t.to_csv(os.path.join(a.out, "far_by_scheme.csv"), index=False)
    pd.set_option("display.width", 200)
    print(t[t.measure == "far_2x_from_half"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
