import os, subprocess, sys
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_far_by_scheme_small(tmp_path):
    out = tmp_path / "r3"
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "far_by_scheme.py"), "--out", str(out),
                    "--models", "tumor", "--schemes", "sparse", "--noises", "0.1", "--n-patients", "40"],
                   check=True, cwd=ROOT, capture_output=True)
    t = pd.read_csv(out / "far_by_scheme.csv")
    assert set(t.measure) == {"far", "far_2x_from_half", "far_2x_from_quarter", "far_4x_from_quarter"}
    full = t[(t.variant == "B_full") & (t.measure == "far")]
    assert len(full) == 1 and 0.0 <= float(full["sparse"].iloc[0]) <= 1.0
