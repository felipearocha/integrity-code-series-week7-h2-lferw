"""
Compare the package HA-FCG law (ha_fcg.ha_fcg_rate, default [ASSUMED]
parameters) with published hydrogen data. Sources: see published_data.py.

The package law has no R-ratio and no frequency term, so the comparison is at
the R = 0.5 of the sources. C_H is the package's own Sieverts concentration at
the test pressure (a crack open to the gas). Writes assets/validation_ha_fcg.png.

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
from hydrogen_diffusion import solve_diffusion, sieverts_surface_concentration
from ha_fcg import ha_fcg_rate, cycles_to_years
import published_data as pub
from convergence import integrate

# R = 0.5 and K_max < 40 give dK < 20; the tested range starts at 5.
DK_LO = pub.DK_TESTED[0]
DK_HI = pub.KMAX_LIMIT * (1 - pub.R_TEST)
# dK at the start of base-case crack growth, up to the validity limit
DK_CRACK_LO = 8.0


def model_rate(dK, p_H2, cfg):
    C_H = sieverts_surface_concentration(cfg["h2_transport"], p_H2)
    return ha_fcg_rate(dK, C_H, cfg["mat"], cfg["h2_embrittlement"])


def references(p_base):
    """(label, pressure, published da/dN(dK))."""
    return [
        ("NIST X52 Vintage fit", pub.NIST_P_MPA, lambda k: pub.nist_h2(k, "Vintage")),
        ("NIST X52 New fit", pub.NIST_P_MPA, lambda k: pub.nist_h2(k, "New")),
        ("Design curve", pub.NIST_P_MPA, lambda k: pub.design_curve(k, pub.NIST_P_MPA)),
        ("Design curve", p_base, lambda k: pub.design_curve(k, p_base)),
    ]


def ratios(dK, p_H2, published, cfg):
    return np.array([model_rate(k, p_H2, cfg) / published(k) for k in dK])


def main():
    cfg = default_config()
    p_base = cfg["ops"].p_H2_MPa
    grid = np.geomspace(DK_LO, DK_HI, 500)
    crack = np.geomspace(DK_CRACK_LO, DK_HI, 500)
    points = [5, 8, 10, 15, 20]

    print(f"Ratio model / published, R = {pub.R_TEST}")
    head = [f"dK={k}" for k in points]
    print("| Published relation | p_H2 (MPa) | " + " | ".join(head) +
          " | min | median | max | median dK 8-20 |")
    print("|" + "---|" * (len(points) + 6))
    for label, p, f in references(p_base):
        r = ratios(grid, p, f, cfg)
        cells = [f"{v:.2f}" for v in ratios(points, p, f, cfg)]
        print(f"| {label} | {p} | " + " | ".join(cells) +
              f" | {r.min():.2f} | {np.median(r):.2f} | {r.max():.2f} | "
              f"{np.median(ratios(crack, p, f, cfg)):.2f} |")

    r_air = [cfg["mat"].C_paris_air * k ** cfg["mat"].m_paris_air / pub.nist_air(k)
             for k in points]
    print("air, model Paris / NIST Vintage air:", [round(v, 2) for v in r_air])
    factor = [pub.design_low(10, p_base, R) for R in (0.1, 0.7)]
    print(f"design curve low-dK, R=0.7 / R=0.1: {factor[1] / factor[0]:.2f} "
          "(package law: 1.00)")

    # Base-case life with the crack growth law replaced, everything else unchanged
    diff = solve_diffusion(cfg["geom"], cfg["h2_transport"], cfg["ops"], cfg["sim"])
    laws = [
        ("package law", None),
        (f"design curve at {p_base} MPa", lambda k, C: pub.design_curve(k, p_base)),
        ("NIST X52 Vintage fit (5.51 MPa rates)", lambda k, C: pub.nist_h2(k, "Vintage")),
        ("NIST X52 New fit (5.51 MPa rates)", lambda k, C: pub.nist_h2(k, "New")),
    ]
    for label, law in laws:
        res = integrate(cfg, diff, 1, law)
        n = res["first_step"]
        inside = sum(1 for _, dk in res["history"] if dk <= DK_HI) / len(res["history"])
        print(f"life, {label}: {n:,} cycles ({cycles_to_years(n, cfg['ops']):.0f} yr), "
              f"{res['mode']}, dK {res['history'][0][1]:.1f} -> {res['dK']:.1f}, "
              f"{inside:.0%} of cycles at dK <= {DK_HI:.0f}")

    plot(cfg, p_base, os.path.join(HERE, "..", "assets", "validation_ha_fcg.png"))


def plot(cfg, p_base, path):
    dK = np.geomspace(4, 30, 400)
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.axvspan(DK_LO, DK_HI, color="0.92", label=r"comparison range, $\Delta K$ 5-20")
    ax.loglog(dK, [model_rate(k, p_base, cfg) for k in dK], color="#D55E00", lw=2.5,
              label=f"package law, {p_base:g} MPa")
    ax.loglog(dK, [model_rate(k, pub.NIST_P_MPA, cfg) for k in dK], color="#D55E00",
              lw=1.5, ls="--", label="package law, 5.51 MPa")
    ax.loglog(dK, [pub.design_curve(k, p_base) for k in dK], color="#0072B2", lw=2.5,
              label=f"design curve (upper bound), {p_base:g} MPa")
    ax.loglog(dK, [pub.nist_h2(k, "Vintage") for k in dK], color="black", lw=2,
              label="NIST X52 Vintage fit, 5.51 MPa H2")
    ax.loglog(dK, [pub.nist_h2(k, "New") for k in dK], color="#009E73", lw=2,
              label="NIST X52 New fit, 5.51 MPa H2")
    ax.loglog(dK, [pub.nist_air(k) for k in dK], color="black", lw=1, ls=":",
              label="NIST X52 Vintage, air")
    ax.set_xlabel(r"$\Delta K$ (MPa$\sqrt{m}$)")
    ax.set_ylabel("da/dN (m/cycle)")
    ax.set_title("Crack growth law against published X52 hydrogen data, R = 0.5")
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
