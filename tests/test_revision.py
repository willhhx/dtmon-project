import numpy as np
from dtmon.detectors import Residuals
from dtmon.newdet import CumBOCPD
from dtmon.revision import bocpd_family


def _res(Z, burn=10):
    P, M = Z.shape
    Tm = np.tile(np.arange(M, dtype=float), (P, 1))
    return Residuals(Z, Tm, Tm >= burn, np.abs(Z[:, :burn]), float(burn), np.full(P, 6.0))


def test_cumulative_equals_full_window_without_truncation():
    rng = np.random.default_rng(1)
    Z = rng.normal(size=(30, 60))
    Z[:, 40:] += 1.5
    R = _res(Z)
    M = Z.shape[1]
    fam = bocpd_family(R, rmax=M + 1, windows=(10 ** 6,))
    p1 = 1 / (1 + np.exp(-fam["cum"])); p2 = 1 / (1 + np.exp(-fam["W1000000"]))
    ok = np.isfinite(p1)
    assert np.max(np.abs(p1[ok] - p2[ok])) < 1e-6


def test_family_cum_matches_d11_at_same_truncation():
    rng = np.random.default_rng(2)
    R = _res(rng.normal(size=(20, 50)))
    a = bocpd_family(R, rmax=50, windows=())["cum"]
    b = CumBOCPD().stat(R)
    ok = np.isfinite(a)
    assert np.allclose(a[ok], b[ok])
