"""
Step-size convergence of the base-case fracture life.

run_life_prediction advances the crack one cycle per step. This script repeats
its loop with a block of h cycles per step (forward Euler, da = h * da/dN),
using the package's own functions, and interpolates the cycle at which
K_max = K_IC inside the last step so that the result is not quantised to h.

    python validation/convergence.py     # about 1 minute
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from config import default_config
from hydrogen_diffusion import solve_diffusion, get_concentration_at_depth
from pit_to_crack import (
    pit_depth_after_ng_service, hoop_stress, evaluate_pit_state, degraded_threshold,
)
from ha_fcg import newman_raju_simplified, degraded_toughness, ha_fcg_rate


def integrate(cfg, diff, h=1, rate=None):
    """
    Base-case life with h cycles per step. rate(dK) -> m/cycle replaces the
    package crack growth law when given. Returns a dict; 'cycles' is the
    interpolated failure cycle and 'first_step' the first step that meets the
    criterion (equal to LifeResult.failure_cycle when h = 1).
    """
    geom, mat, he = cfg["geom"], cfg["mat"], cfg["h2_embrittlement"]
    pit, ops, sim = cfg["pit"], cfg["ops"], cfg["sim"]
    a = min(pit_depth_after_ng_service(pit), 0.8 * geom.wall_thickness_m)
    s_max = hoop_stress(geom, ops.p_max_MPa)
    ds = s_max - hoop_stress(geom, ops.p_min_MPa)
    if rate is None:
        R = 1.0 - ds / s_max

        def rate(dK):
            return ha_fcg_rate(dK, ops.p_H2_MPa, R)
    spc = 365.25 * 24 * 3600 / ops.cycles_per_year
    t_end = diff.t_grid[-1]
    cracked = False
    previous = None
    history = []                                    # (cycle, dK)

    for n in range(0, sim.max_cycles, h):
        C_H = get_concentration_at_depth(diff, a, min(n * spc, t_end))
        K_max = newman_raju_simplified(s_max, a, geom.wall_thickness_m)
        dK = newman_raju_simplified(ds, a, geom.wall_thickness_m)
        if not cracked:
            cracked = evaluate_pit_state(
                geom, mat, pit, ops, he, C_H,
                pit_depth_m=a, aspect_ratio=pit.aspect_ratio_mean).is_crack
            if not cracked:
                continue
        history.append((n, dK))
        margins = (K_max - degraded_toughness(mat.K_IC_air_seam_MPa_sqrtm, C_H, he),
                   a - 0.9 * geom.wall_thickness_m)
        for mode, i in (("fracture", 0), ("wall_penetration", 1)):
            if margins[i] >= 0:
                frac = n if previous is None else (
                    previous[0] + h * previous[1][i] / (previous[1][i] - margins[i]))
                return {"cycles": frac, "first_step": n, "mode": mode,
                        "a": a, "dK": dK, "history": history}
        previous = (n, margins)
        if dK >= degraded_threshold(mat.K_th_air_seam_MPa_sqrtm, C_H, he):
            a += h * rate(dK)
    return {"cycles": None, "first_step": None, "mode": "no_failure",
            "a": a, "dK": dK, "history": history}


def study(cfg, diff, steps=(160, 80, 40, 20, 10, 5)):
    """Rows of (h, cycles, observed order, Richardson error estimate)."""
    N = [integrate(cfg, diff, h)["cycles"] for h in steps]
    rows = []
    for i, h in enumerate(steps):
        p = err = None
        if i >= 2:
            p = math.log(abs((N[i-1] - N[i-2]) / (N[i] - N[i-1])), 2)
            err = abs(N[i] - N[i-1]) / (2 ** p - 1)
        rows.append((h, N[i], p, err))
    return rows


def main():
    cfg = default_config()
    diff = solve_diffusion(cfg["geom"], cfg["h2_transport"], cfg["ops"], cfg["sim"])
    one = integrate(cfg, diff, 1)
    print(f"h = 1: first step meeting criterion {one['first_step']}, "
          f"interpolated {one['cycles']:.1f}")
    rows = study(cfg, diff)
    print("| Step h (cycles) | Life (cycles) | Observed order | Error estimate (cycles) |")
    print("|---|---|---|---|")
    for h, n, p, err in rows:
        print(f"| {h} | {n:,.1f} | {'' if p is None else f'{p:.2f}'} | "
              f"{'' if err is None else f'{err:.1f}'} |")
    h, n, p, err = rows[-1]
    n_inf = n + (n - rows[-2][1]) / (2 ** p - 1)
    print(f"Richardson limit {n_inf:,.1f}; h = 1 differs from it by "
          f"{one['cycles'] - n_inf:+.1f} cycles ({(one['cycles'] / n_inf - 1):+.3%})")


if __name__ == "__main__":
    main()
