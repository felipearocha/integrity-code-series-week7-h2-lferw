"""
INTEGRITY CODE SERIES -- Week 7
Hydrogen-Assisted Fatigue Crack Growth (HA-FCG) and Integrated Life Prediction

Crack growth law: the pressure-dependent fatigue DESIGN CURVE for carbon steel
in gaseous hydrogen of San Marchi et al. (2024), PVP2024-122529, Table 2:

    da/dN = C * f(R) * dK^m * f(P)      [m/cycle, MPa*sqrt(m)]

    dK <  dKa          air:        C = 3.8e-12, m = 3.07, f = (2.88/(2.88-R))^3.07
    dKa <= dK < dKc    low dK:     C = 3.5e-14, m = 6.5,  f = (1+0.43R)/(1-R), f(P) = g(P)
    dK >= dKc          high dK:    C = 1.5e-11, m = 3.66, f = (1+2R)/(1-R)

    g(P) = 0.071 P_H^0.51
    dKa  = (8.6 - 3.0R + 7.9R^2 - 9.4R^3) P_H^-0.15
    dKc  = (21.66 + 10R - 3.7R^2) P_H^-0.18

It is an upper bound on laboratory data, not a best estimate, so the crack
growth rate is high and the life computed with it is on the conservative side.
Printed limits: P_H <= 20.7 MPa, K_max < 40 MPa*sqrt(m), tensile strength
< 915 MPa. Outside them the equations are still evaluated and the result is
flagged (LifeResult.curve_limits_exceeded). The source tests are at about 1 Hz;
there is no frequency term.

Stress intensity factor for semi-elliptical surface crack in cylinder:
    K = F * sigma * sqrt(pi * a)

    where F is a simplified Newman-Raju geometry factor:
    F = 1.12 * sqrt(sec(pi*a / (2*t))).

    Note: Full Newman-Raju solution depends on a/t, a/c, and angular position.
    [ASSUMED] this simplified F is used here. For production use,
    implement the full parametric Newman-Raju solution.

Failure criterion:
    K_max >= K_IC(C_H)

    K_IC(C_H) = K_IC_air * exp(-lambda_K * C_H / C_ref)
    with floor at K_IC_min.

Integrated simulation flow:
    1. Compute pre-existing pit depth from NG service
    2. Start hydrogen diffusion
    3. At each time step:
        a. Get C_H at pit/crack tip depth (degrades K_th and K_IC only)
        b. Check pit-to-crack transition
        c. If crack: advance via HA-FCG
        d. Check failure criterion
    4. Record remaining life
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional, List

from config import (
    PipeGeometry, MaterialProps, HydrogenTransport, HydrogenEmbrittlement,
    PitGrowth, OperatingConditions, SimControl, default_config
)
from hydrogen_diffusion import solve_diffusion, get_concentration_at_depth
from pit_to_crack import (
    pit_depth_after_ng_service, hoop_stress, evaluate_pit_state,
    degraded_threshold
)


# ============================================================
# STRESS INTENSITY FACTOR
# ============================================================
def newman_raju_simplified(sigma_MPa: float, a_m: float, t_m: float) -> float:
    """
    Simplified stress intensity factor for semi-elliptical surface crack.

    K = F * sigma * sqrt(pi * a)

    F = 1.12 * f_w(a/t)
    where f_w = [sec(pi*a / (2*t))]^0.5 (finite width correction),
    with a/t capped at 0.95. Aspect ratio a/c does not enter this form.

    Parameters
    ----------
    sigma_MPa : float
    a_m : float
        Crack depth [m].
    t_m : float
        Wall thickness [m].

    Returns
    -------
    K : float [MPa*sqrt(m)]
    """
    a_over_t = a_m / t_m
    a_over_t = min(a_over_t, 0.95)  # prevent singularity

    # Finite width (thickness) correction
    f_w = np.sqrt(1.0 / np.cos(np.pi * a_over_t / 2.0))

    # Geometry factor with shallow crack correction
    F = 1.12 * f_w

    K = F * sigma_MPa * np.sqrt(np.pi * a_m)
    return K


# ============================================================
# HYDROGEN-DEGRADED PROPERTIES
# ============================================================
def degraded_toughness(
    K_IC_air: float,
    C_H: float,
    he: HydrogenEmbrittlement,
) -> float:
    """
    K_IC(C_H) = K_IC_air * exp(-lambda_K * C_H / C_ref)
    with floor at K_IC_min.
    """
    K_IC_H = K_IC_air * np.exp(-he.lambda_K * C_H / he.C_ref_mol_m3)
    return max(K_IC_H, he.K_IC_min_MPa_sqrtm)


# ============================================================
# CRACK GROWTH: PUBLISHED DESIGN CURVE
# ============================================================
# [SOURCE: San Marchi, Ronevich, Bortot, Ortolani, Xu, Rana 2024,
#  PVP2024-122529 (SAND2024-11526C), Table 2]
# https://www.osti.gov/servlets/purl/2587558
AIR_C, AIR_M, AIR_CH = 3.8e-12, 3.07, 2.88        # [SOURCE: Table 2, dK < dKa]
LOW_C, LOW_M, LOW_CH = 3.5e-14, 6.5, 0.43         # [SOURCE: Table 2, dKa <= dK < dKc]
HIGH_C, HIGH_M, HIGH_CH = 1.5e-11, 3.66, 2.0      # [SOURCE: Table 2, dK >= dKc]
G_COEF, G_EXP = 0.071, 0.51                       # [SOURCE: Table 2, g(P)]
P_H_LIMIT_MPA = 20.7                              # [SOURCE: Table 2 caption]
KMAX_LIMIT_MPA_SQRTM = 40.0                       # [SOURCE: Section 5]
SMTS_LIMIT_MPA = 915.0                            # [SOURCE: Table 3a caption]


def ha_fcg_transitions(p_H2_MPa: float, R: float) -> Tuple[float, float]:
    """
    (dKa, dKc) [MPa*sqrt(m)]: air to low-dK, and low-dK to high-dK branch.
    [SOURCE: San Marchi et al. 2024, PVP2024-122529, Table 2]
    """
    dKa = (8.6 - 3.0 * R + 7.9 * R**2 - 9.4 * R**3) * p_H2_MPa ** -0.15
    dKc = (21.66 + 10.0 * R - 3.7 * R**2) * p_H2_MPa ** -0.18
    return dKa, dKc


def ha_fcg_rate(dK_MPa_sqrtm: float, p_H2_MPa: float, R: float) -> float:
    """
    Design-curve fatigue crack growth rate in gaseous hydrogen (upper bound).
    [SOURCE: San Marchi et al. 2024, PVP2024-122529, Table 2]

    Parameters
    ----------
    dK_MPa_sqrtm : float
        Stress intensity factor range [MPa*sqrt(m)].
    p_H2_MPa : float
        Hydrogen partial pressure [MPa]; 0 gives the air curve.
    R : float
        Stress intensity ratio K_min / K_max.

    Returns
    -------
    da_dN : float [m/cycle]
    """
    if dK_MPa_sqrtm <= 0:
        return 0.0
    air = AIR_C * (AIR_CH / (AIR_CH - R)) ** AIR_M * dK_MPa_sqrtm ** AIR_M
    if p_H2_MPa <= 0:
        return air
    dKa, dKc = ha_fcg_transitions(p_H2_MPa, R)
    if dK_MPa_sqrtm < dKa:
        return air
    if dK_MPa_sqrtm < dKc:
        g = G_COEF * p_H2_MPa ** G_EXP
        return LOW_C * (1 + LOW_CH * R) / (1 - R) * dK_MPa_sqrtm ** LOW_M * g
    return HIGH_C * (1 + HIGH_CH * R) / (1 - R) * dK_MPa_sqrtm ** HIGH_M


# ============================================================
# INTEGRATED LIFE PREDICTION
# ============================================================
@dataclass
class LifeResult:
    """Result of integrated remaining life calculation."""
    initial_pit_depth_m: float
    aspect_ratio: float
    pit_transitioned: bool
    transition_cycle: int
    failure_cycle: int
    failure_crack_depth_m: float
    K_IC_at_failure: float
    K_max_at_failure: float
    C_H_at_failure: float
    crack_history_a: np.ndarray       # crack depth vs cycle
    crack_history_K: np.ndarray       # K_max vs cycle
    crack_history_C_H: np.ndarray     # C_H at crack tip vs cycle
    crack_history_cycles: np.ndarray  # cycle numbers
    converged: bool
    failure_mode: str                  # 'fracture', 'wall_penetration', 'no_failure'
    curve_limits_exceeded: Tuple[str, ...] = ()   # printed design-curve limits
    kmax_limit_cycle: int = -1         # first cycle with K_max >= 40, -1 if never


def run_life_prediction(
    geom: PipeGeometry,
    mat: MaterialProps,
    h2t: HydrogenTransport,
    he: HydrogenEmbrittlement,
    pit: PitGrowth,
    ops: OperatingConditions,
    sim: SimControl,
    pit_depth_override: float = None,
    aspect_ratio_override: float = None,
    diffusion_result=None,
) -> LifeResult:
    """
    Run integrated pit-to-crack-to-failure life prediction.

    Sequence:
    1. Determine pit depth from NG service (or override)
    2. Pre-compute hydrogen diffusion through wall
    3. Check pit-to-crack transition
    4. If crack: integrate HA-FCG cycle by cycle
    5. Check failure at each cycle

    Parameters
    ----------
    geom, mat, h2t, he, pit, ops, sim : config objects
    pit_depth_override : float, optional
    aspect_ratio_override : float, optional
    diffusion_result : DiffusionResult, optional
        Pre-computed diffusion result to avoid re-solving.

    Returns
    -------
    LifeResult
    """
    # Step 1: Initial pit depth
    a0 = pit_depth_override if pit_depth_override is not None else pit_depth_after_ng_service(pit)
    a0 = min(a0, 0.8 * geom.wall_thickness_m)
    ar = aspect_ratio_override if aspect_ratio_override is not None else pit.aspect_ratio_mean

    # Step 2: Hydrogen diffusion (pre-compute if not provided)
    if diffusion_result is None:
        diffusion_result = solve_diffusion(geom, h2t, ops, sim)

    # Step 3: Operating stress
    sigma_max = hoop_stress(geom, ops.p_max_MPa)
    sigma_min = hoop_stress(geom, ops.p_min_MPa)
    dsigma = sigma_max - sigma_min
    R = sigma_min / sigma_max if sigma_max > 0 else 0.0
    limits = []
    if ops.p_H2_MPa > P_H_LIMIT_MPA:
        limits.append("p_H2 > 20.7 MPa")
    if mat.SMTS_MPa >= SMTS_LIMIT_MPA:
        limits.append("tensile strength >= 915 MPa")
    kmax_limit_cycle = -1

    # Time per cycle
    seconds_per_cycle = 365.25 * 24 * 3600 / ops.cycles_per_year
    t_max_diffusion = diffusion_result.t_grid[-1]

    # History storage (adaptive: store every Nth cycle)
    store_interval = max(1, sim.max_cycles // 5000)
    history_a = []
    history_K = []
    history_C_H = []
    history_cycles = []

    # Step 4: Integration loop
    a_current = a0
    transition_cycle = -1
    pit_transitioned = False
    failure_cycle = sim.max_cycles
    failure_mode = "no_failure"
    K_max_final = 0.0
    K_IC_final = 0.0
    C_H_final = 0.0
    converged = True

    for cycle in range(sim.max_cycles):
        t_current_s = cycle * seconds_per_cycle
        t_clamp = min(t_current_s, t_max_diffusion)

        # Get hydrogen concentration at current crack/pit depth
        C_H = get_concentration_at_depth(diffusion_result, a_current, t_clamp)

        # Current K at max load
        K_max = newman_raju_simplified(sigma_max, a_current, geom.wall_thickness_m)
        dK = newman_raju_simplified(dsigma, a_current, geom.wall_thickness_m)

        # Check pit-to-crack transition (only once)
        if not pit_transitioned:
            pit_state = evaluate_pit_state(
                geom, mat, pit, ops, he, C_H,
                pit_depth_m=a_current, aspect_ratio=ar,
            )
            if pit_state.is_crack:
                pit_transitioned = True
                transition_cycle = cycle
            else:
                # Pit still growing slowly (no cyclic growth yet, just record)
                if cycle % store_interval == 0:
                    history_a.append(a_current)
                    history_K.append(K_max)
                    history_C_H.append(C_H)
                    history_cycles.append(cycle)
                continue  # skip crack growth

        # Hydrogen-degraded toughness
        K_IC_H = degraded_toughness(mat.K_IC_air_seam_MPa_sqrtm, C_H, he)

        # Store history
        if cycle % store_interval == 0:
            history_a.append(a_current)
            history_K.append(K_max)
            history_C_H.append(C_H)
            history_cycles.append(cycle)

        # Check failure: fracture
        if K_max >= K_IC_H:
            failure_cycle = cycle
            failure_mode = "fracture"
            K_max_final = K_max
            K_IC_final = K_IC_H
            C_H_final = C_H
            break

        # Check failure: wall penetration
        if a_current >= 0.9 * geom.wall_thickness_m:
            failure_cycle = cycle
            failure_mode = "wall_penetration"
            K_max_final = K_max
            K_IC_final = K_IC_H
            C_H_final = C_H
            break

        # Check threshold
        K_th_H = degraded_threshold(mat.K_th_air_seam_MPa_sqrtm, C_H, he)
        if dK < K_th_H:
            # Below threshold, no crack growth this cycle
            continue

        # Crack growth
        if kmax_limit_cycle < 0 and K_max >= KMAX_LIMIT_MPA_SQRTM:
            kmax_limit_cycle = cycle
            limits.append("K_max >= 40 MPa*sqrt(m)")
        da = ha_fcg_rate(dK, ops.p_H2_MPa, R)
        a_current += da

    else:
        # Reached max_cycles without failure
        failure_mode = "no_failure"
        converged = True
        K_max_final = K_max if pit_transitioned else 0.0
        K_IC_final = K_IC_H if pit_transitioned else mat.K_IC_air_seam_MPa_sqrtm
        C_H_final = C_H if pit_transitioned else 0.0

    return LifeResult(
        initial_pit_depth_m=a0,
        aspect_ratio=ar,
        pit_transitioned=pit_transitioned,
        transition_cycle=transition_cycle,
        failure_cycle=failure_cycle,
        failure_crack_depth_m=a_current,
        K_IC_at_failure=K_IC_final,
        K_max_at_failure=K_max_final,
        C_H_at_failure=C_H_final,
        crack_history_a=np.array(history_a),
        crack_history_K=np.array(history_K),
        crack_history_C_H=np.array(history_C_H),
        crack_history_cycles=np.array(history_cycles),
        converged=converged,
        failure_mode=failure_mode,
        curve_limits_exceeded=tuple(limits),
        kmax_limit_cycle=kmax_limit_cycle,
    )


def cycles_to_years(cycles: int, ops: OperatingConditions) -> float:
    """Convert fatigue cycles to calendar years."""
    return cycles / ops.cycles_per_year


def maop_under_b3112(geom: PipeGeometry, mat: MaterialProps, ops: OperatingConditions) -> float:
    """
    MAOP in the form of the ASME B31.12 design equation for steel pipelines.

    P = 2 * SMYS * t * F * H_f / D

    where F = design factor and H_f = material performance factor.

    [ASSUMED] F = 0.50 and H_f = 0.54 are placeholders chosen to show a
    hydrogen de-rating. Neither is read from the code book: take both from
    the governing B31.12 edition before any use.
    """
    H_f = 0.54  # [ASSUMED] placeholder material performance factor
    F = ops.design_factor_b3112
    P = 2.0 * mat.SMYS_MPa * geom.wall_thickness_m * F * H_f / geom.outer_diameter_m
    return P
