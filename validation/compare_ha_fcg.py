"""
Compare the package crack growth law (ha_fcg.ha_fcg_rate, the published design
curve of San Marchi et al. 2024) with the independent NIST fits to measured
API 5L X52 data. See published_data.py.

The fits are for 5.51 MPa H2, R = 0.5 and 1 Hz, and the law is evaluated at the
same pressure and R. Writes assets/validation_ha_fcg.png.

    python validation/compare_ha_fcg.py     # about 1 minute
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import default_config
from hydrogen_diffusion import solve_diffusion
from ha_fcg import ha_fcg_rate, cycles_to_years
import published_data as pub
from convergence import integrate

# R = 0.5 and K_max < 40 give dK < 20; the tested range starts at 5.
DK_LO = pub.DK_TESTED[0]
DK_HI = pub.KMAX_LIMIT * (1 - pub.R_TEST)


def ratios(dK, steel):
    """Design curve / NIST fit at the test conditions."""
    return np.array([ha_fcg_rate(k, pub.NIST_P_MPA, pub.R_TEST) / pub.nist_h2(k, steel)
                     for k in dK])


def main():
    cfg = default_config()
    grid = np.geomspace(DK_LO, DK_HI, 500)
    points = [5, 8, 10, 15, 20]

    print(f"Ratio design curve / NIST fit, {pub.NIST_P_MPA} MPa H2, R = {pub.R_TEST}")
    print("| Fit | " + " | ".join(f"dK={k}" for k in points) + " | min | median | max |")
    print("|" + "---|" * (len(points) + 4))
    for steel in ("Vintage", "New"):
        r = ratios(grid, steel)
        cells = " | ".join(f"{v:.2f}" for v in ratios(points, steel))
        print(f"| X52 {steel} | {cells} | {r.min():.2f} | {np.median(r):.2f} | {r.max():.2f} |")

    # Default-case life with the crack growth law replaced, everything else unchanged
    diff = solve_diffusion(cfg["geom"], cfg["h2_transport"], cfg["ops"], cfg["sim"])
    laws = [
        ("package law (design curve)", None),
        ("NIST X52 Vintage fit, 5.51 MPa rates", lambda k: pub.nist_h2(k, "Vintage")),
        ("NIST X52 New fit, 5.51 MPa rates", lambda k: pub.nist_h2(k, "New")),
    ]
    for label, law in laws:
        res = integrate(cfg, diff, 1, law)
        n = res["first_step"]
        inside = sum(1 for _, dk in res["history"] if dk <= DK_HI) / len(res["history"])
        print(f"life, {label}: {n:,} cycles ({cycles_to_years(n, cfg['ops']):.0f} yr), "
              f"{res['mode']}, dK {res['history'][0][1]:.1f} -> {res['dK']:.1f}, "
              f"{inside:.1%} of cycles at dK <= {DK_HI:.0f}")

    plot(cfg["ops"].p_H2_MPa, os.path.join(HERE, "..", "assets", "validation_ha_fcg.png"))


def plot(p_base, path):
    dK = np.geomspace(4, 30, 400)
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.axvspan(DK_LO, DK_HI, color="0.92", label=r"comparison range, $\Delta K$ 5-20")
    for p, ls, lw in ((pub.NIST_P_MPA, "-", 2.5), (p_base, "--", 1.5)):
        ax.loglog(dK, [ha_fcg_rate(k, p, pub.R_TEST) for k in dK], color="#0072B2",
                  ls=ls, lw=lw, label=f"package law (design curve), {p:g} MPa H2")
    ax.loglog(dK, [pub.nist_h2(k, "Vintage") for k in dK], color="black", lw=2,
              label="NIST X52 Vintage fit, 5.51 MPa H2")
    ax.loglog(dK, [pub.nist_h2(k, "New") for k in dK], color="#009E73", lw=2,
              label="NIST X52 New fit, 5.51 MPa H2")
    ax.loglog(dK, [pub.nist_air(k) for k in dK], color="black", lw=1, ls=":",
              label="NIST X52 Vintage, air")
    ax.set_xlabel(r"$\Delta K$ (MPa$\sqrt{m}$)")
    ax.set_ylabel("da/dN (m/cycle)")
    ax.set_title("Design curve against NIST fits to X52 hydrogen data, R = 0.5")
    ax.set_xlim(4, 30)
    ax.set_xticks([4, 5, 8, 10, 15, 20, 30], ["4", "5", "8", "10", "15", "20", "30"])
    ax.set_xticks([], minor=True)
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
