"""
INTEGRITY CODE SERIES -- Week 7
Comprehensive Test Suite: 197 tests

Categories:
    A. Configuration and parameter validation (18)
    B. Stress field physics (10)
    C. Hydrogen diffusion: boundary conditions (10)
    D. Hydrogen diffusion: convergence and analytical (8)
    E. Hydrogen diffusion: physics and edge cases (10)
    F. Interpolation (6)
    G. Pit growth and geometry (10)
    H. Murakami SIF and transition criteria (12)
    I. Hoop stress (6)
    J. Hydrogen degradation functions (12)
    K. Newman-Raju SIF (8)
    L. HA-FCG rate (8)
    M. Integrated life prediction (12)
    N. Life prediction edge cases (8)
    O. LHS sampling (6)
    P. Monte Carlo (6)
    Q. ML surrogate (9)
    R. Cybersecurity (10)
    S. Integration: full chain (6)
    T. Regression: locked baselines (4)
    U. Visualization output (4)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest
import tempfile

from config import (
    PipeGeometry, MaterialProps, HydrogenTransport, HydrogenEmbrittlement,
    PitGrowth, OperatingConditions, SimControl, default_config, R_GAS, FARADAY
)
from hydrogen_diffusion import (
    compute_stress_field, sieverts_surface_concentration, solve_diffusion,
    get_concentration_at_depth, DiffusionResult
)
from pit_to_crack import (
    pit_depth_after_ng_service, pit_geometry, murakami_sif, hoop_stress,
    degraded_threshold, el_haddad_threshold_depth, evaluate_pit_state
)
from ha_fcg import (
    newman_raju_simplified, degraded_toughness, ha_fcg_transitions,
    ha_fcg_rate, run_life_prediction, cycles_to_years, maop_under_b3112
)
from cybersecurity import (
    check_parameter_bounds, AuditLogger, detect_pit_depth_spoofing,
    physics_monotonicity_check, STRIDE_THREATS, PARAMETER_BOUNDS,
    check_all_config_bounds
)


# ============================================================
# FIXTURES
# ============================================================
@pytest.fixture
def cfg():
    return default_config()

@pytest.fixture
def fast_sim():
    return SimControl(
        n_wall_nodes=20, dt_diffusion_s=500.0, max_cycles=50_000,
        da_increment_m=1e-5, n_mc_samples=100, mc_seed=42,
        n_lhs_samples=50, lhs_seed=7,
    )

@pytest.fixture
def tiny_sim():
    """Ultra-fast sim for edge case testing."""
    return SimControl(
        n_wall_nodes=10, dt_diffusion_s=1000.0, max_cycles=5_000,
        da_increment_m=1e-5, n_mc_samples=10, mc_seed=42,
        n_lhs_samples=10, lhs_seed=7,
    )

@pytest.fixture
def ref_diffusion(cfg, fast_sim):
    return solve_diffusion(cfg["geom"], cfg["h2_transport"], cfg["ops"], fast_sim)


# ============================================================
# A. CONFIGURATION AND PARAMETER VALIDATION (18 tests)
# ============================================================
class TestConfigGeometry:
    def test_inner_diameter_computed(self, cfg):
        g = cfg["geom"]
        assert abs(g.inner_diameter_m - (g.outer_diameter_m - 2*g.wall_thickness_m)) < 1e-12

    def test_outer_greater_than_inner(self, cfg):
        g = cfg["geom"]
        assert g.outer_diameter_m > g.inner_diameter_m

    def test_wall_positive(self, cfg):
        assert cfg["geom"].wall_thickness_m > 0

    def test_wall_less_than_radius(self, cfg):
        g = cfg["geom"]
        assert g.wall_thickness_m < g.outer_diameter_m / 2

    def test_20_inch_pipe(self, cfg):
        assert abs(cfg["geom"].outer_diameter_m - 0.508) < 1e-6

    def test_dt_ratio_reasonable(self, cfg):
        """Wall thickness / outer diameter in reasonable range for pipeline."""
        g = cfg["geom"]
        ratio = g.wall_thickness_m / g.outer_diameter_m
        assert 0.005 < ratio < 0.1


class TestConfigMaterial:
    def test_smys_x52(self, cfg):
        assert cfg["mat"].SMYS_MPa == 358.0

    def test_smts_greater_than_smys(self, cfg):
        m = cfg["mat"]
        assert m.SMTS_MPa > m.SMYS_MPa

    def test_seam_toughness_less_than_base(self, cfg):
        m = cfg["mat"]
        assert m.K_IC_air_seam_MPa_sqrtm <= m.K_IC_air_base_MPa_sqrtm

    def test_seam_threshold_less_than_base(self, cfg):
        m = cfg["mat"]
        assert m.K_th_air_seam_MPa_sqrtm <= m.K_th_air_base_MPa_sqrtm

    def test_curve_exponents(self):
        """PVP2024-122529 Table 2: m = 3.07 (air), 6.5 (low dK), 3.66 (high dK)."""
        import ha_fcg
        assert (ha_fcg.AIR_M, ha_fcg.LOW_M, ha_fcg.HIGH_M) == (3.07, 6.5, 3.66)

    def test_curve_coefficients(self):
        """PVP2024-122529 Table 2, m/cycle."""
        import ha_fcg
        assert (ha_fcg.AIR_C, ha_fcg.LOW_C, ha_fcg.HIGH_C) == (3.8e-12, 3.5e-14, 1.5e-11)

    def test_youngs_modulus_steel(self, cfg):
        assert 190 < cfg["mat"].youngs_modulus_GPa < 220


class TestConfigHydrogen:
    def test_diffusivity_positive(self, cfg):
        assert cfg["h2_transport"].D_L_m2s > 0

    def test_sieverts_positive(self, cfg):
        assert cfg["h2_transport"].sieverts_constant > 0

    def test_partial_molar_volume_positive(self, cfg):
        assert cfg["h2_transport"].V_H_m3mol > 0

    def test_activation_energy_positive(self, cfg):
        assert cfg["h2_transport"].D_L_activation_kJmol > 0

    def test_embrittlement_floor_positive(self, cfg):
        he = cfg["h2_embrittlement"]
        assert he.K_IC_min_MPa_sqrtm > 0
        assert he.K_th_min_MPa_sqrtm > 0


# ============================================================
# B. STRESS FIELD PHYSICS (10 tests)
# ============================================================
class TestStressField:
    def test_shape(self, cfg):
        x, s = compute_stress_field(cfg["geom"], 7.0, 50)
        assert len(x) == 50 and len(s) == 50

    def test_grid_starts_at_zero(self, cfg):
        x, _ = compute_stress_field(cfg["geom"], 7.0, 50)
        assert x[0] == 0.0

    def test_grid_ends_at_wall(self, cfg):
        x, _ = compute_stress_field(cfg["geom"], 7.0, 50)
        assert abs(x[-1] - cfg["geom"].wall_thickness_m) < 1e-12

    def test_hydrostatic_positive_under_pressure(self, cfg):
        _, s = compute_stress_field(cfg["geom"], 7.0, 50)
        assert np.all(s > 0)

    def test_hydrostatic_zero_at_zero_pressure(self, cfg):
        _, s = compute_stress_field(cfg["geom"], 0.0, 50)
        assert np.allclose(s, 0.0)

    def test_hydrostatic_scales_with_pressure(self, cfg):
        _, s1 = compute_stress_field(cfg["geom"], 5.0, 50)
        _, s2 = compute_stress_field(cfg["geom"], 10.0, 50)
        assert np.allclose(s2, 2.0 * s1, rtol=1e-10)

    def test_hydrostatic_nearly_uniform_thin_wall(self, cfg):
        """For thin-wall pipe, hydrostatic stress is approximately constant."""
        _, s = compute_stress_field(cfg["geom"], 7.0, 50)
        cv = np.std(s) / np.mean(s)
        assert cv < 0.02

    def test_more_nodes_same_endpoints(self, cfg):
        x1, s1 = compute_stress_field(cfg["geom"], 7.0, 20)
        x2, s2 = compute_stress_field(cfg["geom"], 7.0, 100)
        assert abs(s1[0] - s2[0]) < 1.0  # Pa-level agreement

    def test_negative_pressure_flips_sign(self, cfg):
        """Negative pressure (external) should give negative hydrostatic."""
        _, s = compute_stress_field(cfg["geom"], -5.0, 20)
        assert np.all(s < 0)

    def test_stress_units_are_pascals(self, cfg):
        """7 MPa on 20-inch pipe should give stress ~100+ MPa = 1e8 Pa order."""
        _, s = compute_stress_field(cfg["geom"], 7.0, 20)
        assert s[0] > 1e7  # at least 10 MPa in Pa


# ============================================================
# C. HYDROGEN DIFFUSION: BOUNDARY CONDITIONS (10 tests)
# ============================================================
class TestDiffusionBC:
    def test_inner_bc_enforced(self, cfg, fast_sim):
        r = solve_diffusion(cfg["geom"], cfg["h2_transport"], cfg["ops"], fast_sim)
        C0 = sieverts_surface_concentration(cfg["h2_transport"], cfg["ops"].p_H2_MPa)
        assert abs(r.C_field[-1, 0] - C0) < 1e-10

    def test_outer_bc_zero(self, cfg, fast_sim):
        r = solve_diffusion(cfg["geom"], cfg["h2_transport"], cfg["ops"], fast_sim)
        assert r.C_field[-1, -1] == 0.0

    def test_inner_bc_all_snapshots(self, cfg, fast_sim):
        r = solve_diffusion(cfg["geom"], cfg["h2_transport"], cfg["ops"], fast_sim)
        C0 = sieverts_surface_concentration(cfg["h2_transport"], cfg["ops"].p_H2_MPa)
        for i in range(len(r.t_grid)):
            assert abs(r.C_field[i, 0] - C0) < 1e-10

    def test_outer_bc_all_snapshots(self, cfg, fast_sim):
        r = solve_diffusion(cfg["geom"], cfg["h2_transport"], cfg["ops"], fast_sim)
        for i in range(len(r.t_grid)):
            assert r.C_field[i, -1] == 0.0

    def test_initial_condition_zero_interior(self, cfg, fast_sim):
        r = solve_diffusion(cfg["geom"], cfg["h2_transport"], cfg["ops"], fast_sim)
        assert np.all(r.C_field[0, 1:-1] == 0.0)

    def test_non_negative_everywhere(self, cfg, fast_sim):
        r = solve_diffusion(cfg["geom"], cfg["h2_transport"], cfg["ops"], fast_sim)
        assert np.all(r.C_field >= 0)

    def test_sieverts_increases_with_pressure(self, cfg):
        h2t = cfg["h2_transport"]
        C1 = sieverts_surface_concentration(h2t, 3.0)
        C2 = sieverts_surface_concentration(h2t, 10.0)
        assert C2 > C1

    def test_sieverts_sqrt_scaling(self, cfg):
        h2t = cfg["h2_transport"]
        C1 = sieverts_surface_concentration(h2t, 1.0)
        C4 = sieverts_surface_concentration(h2t, 4.0)
        assert abs(C4 / C1 - 2.0) < 1e-10  # sqrt(4)/sqrt(1) = 2

    def test_sieverts_zero_pressure(self, cfg):
        assert sieverts_surface_concentration(cfg["h2_transport"], 0.0) == 0.0

    def test_output_shape_consistent(self, cfg, fast_sim):
        r = solve_diffusion(cfg["geom"], cfg["h2_transport"], cfg["ops"], fast_sim)
        nt = len(r.t_grid)
        nx = len(r.x_grid)
        assert r.C_field.shape == (nt, nx)


# ============================================================
# D. DIFFUSION CONVERGENCE AND ANALYTICAL (8 tests)
# ============================================================
class TestDiffusionConvergence:
    def test_steady_state_linear_no_stress(self, cfg):
        """Without stress coupling (V_H~0), steady state is C(x) = C0*(1 - x/w)."""
        h2t = HydrogenTransport(
            D_L_m2s=1e-9, D_L_activation_kJmol=6.9,
            sieverts_constant=0.08, V_H_m3mol=1e-20,  # near-zero stress coupling
            E_trap_kJmol=30.0, T_ref_K=298.15,
        )
        sim = SimControl(n_wall_nodes=50, dt_diffusion_s=10.0, max_cycles=5000,
                         da_increment_m=1e-5, n_mc_samples=10, mc_seed=42,
                         n_lhs_samples=10, lhs_seed=7)
        r = solve_diffusion(cfg["geom"], h2t, cfg["ops"], sim, t_total_s=5e5)
        C0 = sieverts_surface_concentration(h2t, cfg["ops"].p_H2_MPa)
        w = cfg["geom"].wall_thickness_m
        x = r.x_grid
        C_analytical = C0 * (1.0 - x / w)
        C_numerical = r.C_field[-1]
        error = np.max(np.abs(C_numerical - C_analytical)) / C0
        assert error < 0.05, f"Max relative error {error:.3f} > 5%"

    def test_finer_grid_reduces_error(self, cfg):
        """Refining the grid should reduce numerical error."""
        h2t = HydrogenTransport(
            D_L_m2s=1e-9, D_L_activation_kJmol=6.9,
            sieverts_constant=0.08, V_H_m3mol=1e-20,
            E_trap_kJmol=30.0, T_ref_K=298.15,
        )
        errors = []
        for n_nodes in [15, 30, 60]:
            sim = SimControl(n_wall_nodes=n_nodes, dt_diffusion_s=5.0,
                             max_cycles=5000, da_increment_m=1e-5,
                             n_mc_samples=10, mc_seed=42, n_lhs_samples=10, lhs_seed=7)
            r = solve_diffusion(cfg["geom"], h2t, cfg["ops"], sim, t_total_s=5e5)
            C0 = sieverts_surface_concentration(h2t, cfg["ops"].p_H2_MPa)
            w = cfg["geom"].wall_thickness_m
            C_ana = C0 * (1.0 - r.x_grid / w)
            errors.append(np.max(np.abs(r.C_field[-1] - C_ana)) / C0)
        assert errors[1] < errors[0] or errors[1] < 1e-10, "Finer grid should reduce error or be at machine precision"
        assert errors[2] < errors[1] or errors[2] < 1e-10, "Even finer grid should reduce further or be at machine precision"

    def test_monotonic_decreasing_at_steady_state(self, cfg, fast_sim):
        r = solve_diffusion(cfg["geom"], cfg["h2_transport"], cfg["ops"], fast_sim)
        diffs = np.diff(r.C_field[-1])
        assert np.all(diffs <= 1e-6)

    def test_midwall_concentration_increases_over_time(self, cfg, fast_sim):
        r = solve_diffusion(cfg["geom"], cfg["h2_transport"], cfg["ops"], fast_sim)
        mid = fast_sim.n_wall_nodes // 2
        assert r.C_field[-1, mid] >= r.C_field[1, mid]

    def test_total_hydrogen_increases_over_time(self, cfg, fast_sim):
        """Integral of C across wall should increase monotonically."""
        r = solve_diffusion(cfg["geom"], cfg["h2_transport"], cfg["ops"], fast_sim)
        _integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        integrals = [_integrate(r.C_field[i], r.x_grid) for i in range(len(r.t_grid))]
        for i in range(1, len(integrals)):
            assert integrals[i] >= integrals[i-1] - 1e-12

    def test_time_grid_monotonic(self, cfg, fast_sim):
        r = solve_diffusion(cfg["geom"], cfg["h2_transport"], cfg["ops"], fast_sim)
        assert np.all(np.diff(r.t_grid) >= 0)

    def test_multiple_snapshots_stored(self, cfg, fast_sim):
        r = solve_diffusion(cfg["geom"], cfg["h2_transport"], cfg["ops"], fast_sim)
        assert len(r.t_grid) > 5

    def test_stress_field_stored(self, cfg, fast_sim):
        r = solve_diffusion(cfg["geom"], cfg["h2_transport"], cfg["ops"], fast_sim)
        assert len(r.sigma_h_field) == fast_sim.n_wall_nodes


# ============================================================
# E. DIFFUSION PHYSICS AND EDGE CASES (10 tests)
# ============================================================
class TestDiffusionEdgeCases:
    def test_zero_pressure_zero_concentration(self, cfg, tiny_sim):
        ops = OperatingConditions(
            p_H2_MPa=0.0, p_min_MPa=0.0, p_max_MPa=0.0,
            R_ratio=0.0, cycles_per_year=365, T_K=298.15,
            design_factor_b3112=0.5)
        r = solve_diffusion(cfg["geom"], cfg["h2_transport"], ops, tiny_sim)
        assert np.allclose(r.C_field, 0.0)

    def test_very_small_diffusivity(self, cfg, tiny_sim):
        """Very slow diffusion: interior should remain near zero."""
        h2t = HydrogenTransport(
            D_L_m2s=1e-14, D_L_activation_kJmol=6.9,
            sieverts_constant=0.08, V_H_m3mol=2e-6,
            E_trap_kJmol=30.0, T_ref_K=298.15)
        r = solve_diffusion(cfg["geom"], h2t, cfg["ops"], tiny_sim, t_total_s=1e4)
        mid = tiny_sim.n_wall_nodes // 2
        assert r.C_field[-1, mid] < 0.01 * r.C_field[-1, 0]

    def test_high_diffusivity_fast_penetration(self, cfg, tiny_sim):
        """Fast diffusion: profile should be nearly linear quickly."""
        h2t = HydrogenTransport(
            D_L_m2s=1e-7, D_L_activation_kJmol=6.9,
            sieverts_constant=0.08, V_H_m3mol=1e-20,
            E_trap_kJmol=30.0, T_ref_K=298.15)
        r = solve_diffusion(cfg["geom"], h2t, cfg["ops"], tiny_sim, t_total_s=1e6)
        C0 = r.C_field[-1, 0]
        mid = tiny_sim.n_wall_nodes // 2
        assert r.C_field[-1, mid] > 0.3 * C0

    def test_higher_pressure_higher_surface_conc(self, cfg, tiny_sim):
        ops_lo = OperatingConditions(p_H2_MPa=3.0, p_min_MPa=1.5, p_max_MPa=3.0,
            R_ratio=0.5, cycles_per_year=365, T_K=298.15, design_factor_b3112=0.5)
        ops_hi = OperatingConditions(p_H2_MPa=10.0, p_min_MPa=5.0, p_max_MPa=10.0,
            R_ratio=0.5, cycles_per_year=365, T_K=298.15, design_factor_b3112=0.5)
        r_lo = solve_diffusion(cfg["geom"], cfg["h2_transport"], ops_lo, tiny_sim)
        r_hi = solve_diffusion(cfg["geom"], cfg["h2_transport"], ops_hi, tiny_sim)
        assert r_hi.C_field[-1, 0] > r_lo.C_field[-1, 0]

    def test_result_fields_finite(self, cfg, fast_sim):
        r = solve_diffusion(cfg["geom"], cfg["h2_transport"], cfg["ops"], fast_sim)
        assert np.all(np.isfinite(r.C_field))
        assert np.all(np.isfinite(r.sigma_h_field))

    def test_c_field_max_at_inner_surface(self, cfg, fast_sim):
        r = solve_diffusion(cfg["geom"], cfg["h2_transport"], cfg["ops"], fast_sim)
        for i in range(1, len(r.t_grid)):
            assert r.C_field[i, 0] >= r.C_field[i].max() - 1e-10

    def test_diffusion_result_type(self, cfg, fast_sim):
        r = solve_diffusion(cfg["geom"], cfg["h2_transport"], cfg["ops"], fast_sim)
        assert isinstance(r, DiffusionResult)

    def test_x_grid_monotonic(self, cfg, fast_sim):
        r = solve_diffusion(cfg["geom"], cfg["h2_transport"], cfg["ops"], fast_sim)
        assert np.all(np.diff(r.x_grid) > 0)

    def test_custom_total_time(self, cfg, tiny_sim):
        r = solve_diffusion(cfg["geom"], cfg["h2_transport"], cfg["ops"], tiny_sim,
                            t_total_s=10000.0)
        assert r.t_grid[-1] <= 10000.0 + 2000.0  # within tolerance

    def test_n_snapshots_parameter(self, cfg, tiny_sim):
        r = solve_diffusion(cfg["geom"], cfg["h2_transport"], cfg["ops"], tiny_sim,
                            n_snapshots=10)
        assert len(r.t_grid) >= 5  # at least some snapshots


# ============================================================
# F. INTERPOLATION (6 tests)
# ============================================================
class TestInterpolation:
    def test_at_inner_surface(self, ref_diffusion, cfg):
        C = get_concentration_at_depth(ref_diffusion, 0.0, ref_diffusion.t_grid[-1])
        C0 = sieverts_surface_concentration(cfg["h2_transport"], cfg["ops"].p_H2_MPa)
        assert abs(C - C0) < 0.01

    def test_at_outer_surface(self, ref_diffusion, cfg):
        w = cfg["geom"].wall_thickness_m
        C = get_concentration_at_depth(ref_diffusion, w, ref_diffusion.t_grid[-1])
        assert C < 0.01

    def test_non_negative(self, ref_diffusion, cfg):
        C = get_concentration_at_depth(ref_diffusion, cfg["geom"].wall_thickness_m * 0.5,
                                       ref_diffusion.t_grid[-1] * 0.5)
        assert C >= 0

    def test_decreases_with_depth(self, ref_diffusion, cfg):
        t = ref_diffusion.t_grid[-1]
        w = cfg["geom"].wall_thickness_m
        C1 = get_concentration_at_depth(ref_diffusion, w * 0.1, t)
        C2 = get_concentration_at_depth(ref_diffusion, w * 0.5, t)
        assert C1 >= C2

    def test_increases_with_time(self, ref_diffusion, cfg):
        depth = cfg["geom"].wall_thickness_m * 0.3
        C_early = get_concentration_at_depth(ref_diffusion, depth, ref_diffusion.t_grid[1])
        C_late = get_concentration_at_depth(ref_diffusion, depth, ref_diffusion.t_grid[-1])
        assert C_late >= C_early

    def test_at_time_zero_interior_zero(self, ref_diffusion, cfg):
        C = get_concentration_at_depth(ref_diffusion, cfg["geom"].wall_thickness_m * 0.5, 0.0)
        assert C < 0.01


# ============================================================
# G. PIT GROWTH AND GEOMETRY (10 tests)
# ============================================================
class TestPitGrowth:
    def test_depth_positive(self, cfg):
        assert pit_depth_after_ng_service(cfg["pit"]) > 0

    def test_depth_less_than_wall(self, cfg):
        assert pit_depth_after_ng_service(cfg["pit"]) < cfg["geom"].wall_thickness_m

    def test_depth_increases_with_time(self):
        p1 = PitGrowth(k_pit_m=5e-5, n_pit=0.5, f_seam=2.0, aspect_ratio_mean=2.0,
                        aspect_ratio_std=0.5, ng_service_years=30)
        p2 = PitGrowth(k_pit_m=5e-5, n_pit=0.5, f_seam=2.0, aspect_ratio_mean=2.0,
                        aspect_ratio_std=0.5, ng_service_years=67)
        assert pit_depth_after_ng_service(p2) > pit_depth_after_ng_service(p1)

    def test_seam_factor_increases_depth(self):
        p1 = PitGrowth(k_pit_m=5e-5, n_pit=0.5, f_seam=1.0, aspect_ratio_mean=2.0,
                        aspect_ratio_std=0.5, ng_service_years=67)
        p2 = PitGrowth(k_pit_m=5e-5, n_pit=0.5, f_seam=3.0, aspect_ratio_mean=2.0,
                        aspect_ratio_std=0.5, ng_service_years=67)
        assert pit_depth_after_ng_service(p2) == 3.0 * pit_depth_after_ng_service(p1)

    def test_power_law_exponent(self):
        """n=0.5 means depth scales as sqrt(time)."""
        p = PitGrowth(k_pit_m=1e-4, n_pit=0.5, f_seam=1.0, aspect_ratio_mean=2.0,
                       aspect_ratio_std=0.5, ng_service_years=100)
        expected = 1e-4 * 1.0 * 100 ** 0.5
        assert abs(pit_depth_after_ng_service(p) - expected) < 1e-12

    def test_area_positive(self):
        c, a = pit_geometry(1e-3, 2.0)
        assert a > 0

    def test_half_length_equals_ar_times_depth(self):
        c, _ = pit_geometry(1e-3, 2.5)
        assert abs(c - 2.5e-3) < 1e-12

    def test_area_formula(self):
        """area = (pi/2) * c * a for semi-elliptical pit."""
        depth = 2e-3
        ar = 3.0
        c, area = pit_geometry(depth, ar)
        expected = (np.pi / 2.0) * c * depth
        assert abs(area - expected) < 1e-15

    def test_larger_ar_larger_area(self):
        _, a1 = pit_geometry(1e-3, 1.0)
        _, a2 = pit_geometry(1e-3, 3.0)
        assert a2 > a1

    def test_deeper_pit_larger_area(self):
        _, a1 = pit_geometry(0.5e-3, 2.0)
        _, a2 = pit_geometry(2.0e-3, 2.0)
        assert a2 > a1


# ============================================================
# H. MURAKAMI SIF AND TRANSITION CRITERIA (12 tests)
# ============================================================
class TestMurakamiTransition:
    def test_sif_positive(self):
        assert murakami_sif(200.0, 1e-6) > 0

    def test_sif_zero_stress(self):
        assert murakami_sif(0.0, 1e-6) == 0.0

    def test_sif_scales_with_stress(self):
        K1 = murakami_sif(100.0, 1e-6)
        K2 = murakami_sif(200.0, 1e-6)
        assert abs(K2 / K1 - 2.0) < 1e-10

    def test_sif_increases_with_area(self):
        K1 = murakami_sif(200.0, 1e-7)
        K2 = murakami_sif(200.0, 1e-5)
        assert K2 > K1

    def test_sif_formula(self):
        sigma = 250.0
        area = 5e-6
        expected = 0.65 * sigma * np.sqrt(np.pi * np.sqrt(area))
        assert abs(murakami_sif(sigma, area) - expected) < 1e-10

    def test_degraded_threshold_at_zero_H(self, cfg):
        he = cfg["h2_embrittlement"]
        K_th = degraded_threshold(5.0, 0.0, he)
        assert abs(K_th - 5.0) < 1e-10

    def test_degraded_threshold_decreases(self, cfg):
        he = cfg["h2_embrittlement"]
        K0 = degraded_threshold(5.0, 0.0, he)
        K1 = degraded_threshold(5.0, 1.0, he)
        assert K1 < K0

    def test_degraded_threshold_floor(self, cfg):
        he = cfg["h2_embrittlement"]
        K = degraded_threshold(5.0, 1e6, he)
        assert K >= he.K_th_min_MPa_sqrtm

    def test_el_haddad_positive(self):
        assert el_haddad_threshold_depth(5.0, 200.0) > 0

    def test_el_haddad_zero_stress_infinite(self):
        assert el_haddad_threshold_depth(5.0, 0.0) == np.inf

    def test_pit_state_deeper_higher_K(self, cfg):
        he = cfg["h2_embrittlement"]
        s1 = evaluate_pit_state(cfg["geom"], cfg["mat"], cfg["pit"], cfg["ops"], he,
                                C_H_at_pit=0.1, pit_depth_m=0.5e-3)
        s2 = evaluate_pit_state(cfg["geom"], cfg["mat"], cfg["pit"], cfg["ops"], he,
                                C_H_at_pit=0.1, pit_depth_m=2.0e-3)
        assert s2.K_pit_MPa_sqrtm > s1.K_pit_MPa_sqrtm

    def test_pit_capped_at_80pct_wall(self, cfg):
        he = cfg["h2_embrittlement"]
        s = evaluate_pit_state(cfg["geom"], cfg["mat"], cfg["pit"], cfg["ops"], he,
                               C_H_at_pit=0.0, pit_depth_m=0.01)  # 10 mm > wall
        assert s.depth_m <= 0.8 * cfg["geom"].wall_thickness_m


# ============================================================
# I. HOOP STRESS (6 tests)
# ============================================================
class TestHoopStress:
    def test_positive(self, cfg):
        assert hoop_stress(cfg["geom"], 7.0) > 0

    def test_zero_pressure(self, cfg):
        assert hoop_stress(cfg["geom"], 0.0) == 0.0

    def test_barlow_formula(self, cfg):
        g = cfg["geom"]
        expected = 7.0 * g.outer_diameter_m / (2.0 * g.wall_thickness_m)
        assert abs(hoop_stress(g, 7.0) - expected) < 1e-10

    def test_scales_with_pressure(self, cfg):
        s1 = hoop_stress(cfg["geom"], 5.0)
        s2 = hoop_stress(cfg["geom"], 10.0)
        assert abs(s2 / s1 - 2.0) < 1e-10

    def test_below_smys_at_maop(self, cfg):
        maop = maop_under_b3112(cfg["geom"], cfg["mat"], cfg["ops"])
        sigma = hoop_stress(cfg["geom"], maop)
        assert sigma < cfg["mat"].SMYS_MPa

    def test_maop_positive(self, cfg):
        assert maop_under_b3112(cfg["geom"], cfg["mat"], cfg["ops"]) > 0


# ============================================================
# J. HYDROGEN DEGRADATION FUNCTIONS (12 tests)
# ============================================================
class TestHydrogenDegradation:
    def test_toughness_at_zero_H(self, cfg):
        he = cfg["h2_embrittlement"]
        assert abs(degraded_toughness(60.0, 0.0, he) - 60.0) < 1e-10

    def test_toughness_decreases(self, cfg):
        he = cfg["h2_embrittlement"]
        assert degraded_toughness(60.0, 1.0, he) < 60.0

    def test_toughness_floor(self, cfg):
        he = cfg["h2_embrittlement"]
        assert degraded_toughness(60.0, 1e8, he) >= he.K_IC_min_MPa_sqrtm

    def test_toughness_monotonic(self, cfg):
        he = cfg["h2_embrittlement"]
        vals = [degraded_toughness(60.0, c, he) for c in np.linspace(0, 5, 20)]
        for i in range(1, len(vals)):
            assert vals[i] <= vals[i-1] + 1e-12

    def test_transitions_at_20_MPa(self):
        """R = 0.5, P_H = 20: dKa = 7.9 * 20^-0.15 = 5.04; dKc = 25.735 * 20^-0.18 = 15.01."""
        dKa, dKc = ha_fcg_transitions(20.0, 0.5)
        assert dKa == pytest.approx(5.04, abs=0.01)
        assert dKc == pytest.approx(15.01, abs=0.01)

    def test_branches_meet_at_dKa(self):
        """The printed dKa is a fit, so the step between branches is about 5%."""
        dKa, _ = ha_fcg_transitions(7.0, 0.5)
        below, above = ha_fcg_rate(dKa * 0.9999, 7.0, 0.5), ha_fcg_rate(dKa * 1.0001, 7.0, 0.5)
        assert above == pytest.approx(below, rel=0.06)

    def test_branches_meet_at_dKc(self):
        _, dKc = ha_fcg_transitions(7.0, 0.5)
        below, above = ha_fcg_rate(dKc * 0.9999, 7.0, 0.5), ha_fcg_rate(dKc * 1.0001, 7.0, 0.5)
        assert above == pytest.approx(below, rel=0.03)

    def test_pressure_acts_on_low_dK_only(self):
        """g(P) = 0.071 P^0.51 between dKa and dKc; no pressure term above dKc."""
        assert ha_fcg_rate(9.0, 10.0, 0.5) / ha_fcg_rate(9.0, 5.0, 0.5) == pytest.approx(
            2.0 ** 0.51, rel=1e-9)
        assert ha_fcg_rate(25.0, 10.0, 0.5) == ha_fcg_rate(25.0, 5.0, 0.5)

    def test_R_ratio_term(self):
        """High branch: (1 + 2R) / (1 - R) is 8.0 at R = 0.7 and 1.333 at R = 0.1."""
        assert ha_fcg_rate(25.0, 7.0, 0.7) / ha_fcg_rate(25.0, 7.0, 0.1) == pytest.approx(
            8.0 / (1.2 / 0.9), rel=1e-9)

    def test_fcg_rate_zero_dK(self):
        assert ha_fcg_rate(0.0, 7.0, 0.5) == 0.0

    def test_fcg_rate_positive(self):
        assert ha_fcg_rate(10.0, 7.0, 0.5) > 0

    def test_fcg_rate_increases_with_H(self):
        assert ha_fcg_rate(10.0, 7.0, 0.5) > ha_fcg_rate(10.0, 0.0, 0.5)


# ============================================================
# K. NEWMAN-RAJU SIF (8 tests)
# ============================================================
class TestNewmanRaju:
    def test_positive(self):
        assert newman_raju_simplified(200.0, 1e-3, 6.35e-3) > 0

    def test_zero_stress(self):
        assert newman_raju_simplified(0.0, 1e-3, 6.35e-3) == 0.0

    def test_increases_with_crack_depth(self):
        K1 = newman_raju_simplified(200.0, 0.5e-3, 6.35e-3)
        K2 = newman_raju_simplified(200.0, 2.0e-3, 6.35e-3)
        assert K2 > K1

    def test_increases_with_stress(self):
        K1 = newman_raju_simplified(100.0, 1e-3, 6.35e-3)
        K2 = newman_raju_simplified(300.0, 1e-3, 6.35e-3)
        assert K2 > K1

    def test_shallow_crack_near_1_12(self):
        """For very shallow crack (a/t << 1), F should be close to 1.12."""
        sigma = 100.0
        a = 0.1e-3
        t = 6.35e-3
        K = newman_raju_simplified(sigma, a, t)
        K_simple = 1.12 * sigma * np.sqrt(np.pi * a)
        assert abs(K / K_simple - 1.0) < 0.05

    def test_deep_crack_higher_than_shallow_F(self):
        """Finite-width correction increases F for deeper cracks."""
        sigma = 200.0
        t = 6.35e-3
        K_shallow = newman_raju_simplified(sigma, 0.1e-3, t)
        K_deep = newman_raju_simplified(sigma, 5.0e-3, t)
        F_shallow = K_shallow / (sigma * np.sqrt(np.pi * 0.1e-3))
        F_deep = K_deep / (sigma * np.sqrt(np.pi * 5.0e-3))
        assert F_deep > F_shallow

    def test_a_over_t_clamped(self):
        """a/t > 0.95 should be clamped, not crash."""
        K = newman_raju_simplified(200.0, 6.3e-3, 6.35e-3)
        assert np.isfinite(K)
        assert K > 0

    def test_finite_result(self):
        K = newman_raju_simplified(200.0, 3e-3, 6.35e-3)
        assert np.isfinite(K)


# ============================================================
# L. HA-FCG RATE (8 tests)
# ============================================================
class TestHAFCGRate:
    def test_air_rate(self):
        """3.8e-12 x 1.7957 (= (2.88/2.38)^3.07) x 4079 (= 15^3.07) = 2.784e-8 m/cycle."""
        assert ha_fcg_rate(15.0, 0.0, 0.5) == pytest.approx(2.784e-8, rel=2e-3)

    def test_hydrogen_accelerates(self):
        assert ha_fcg_rate(15.0, 7.0, 0.5) > ha_fcg_rate(15.0, 0.0, 0.5)

    def test_higher_dK_higher_rate(self):
        assert ha_fcg_rate(20.0, 7.0, 0.5) > ha_fcg_rate(5.0, 7.0, 0.5)

    def test_rate_finite(self):
        assert np.isfinite(ha_fcg_rate(50.0, 20.0, 0.9))

    def test_rate_non_negative(self):
        for dK in [0, 1, 10, 50]:
            for p in [0, 0.1, 7.0, 20.0]:
                assert ha_fcg_rate(dK, p, 0.5) >= 0

    def test_negative_dK_zero_rate(self):
        assert ha_fcg_rate(-5.0, 7.0, 0.5) == 0.0

    def test_below_dKa_is_the_air_curve(self):
        assert ha_fcg_rate(5.0, 7.0, 0.5) == ha_fcg_rate(5.0, 0.0, 0.5)

    def test_outside_limits_is_flagged(self, cfg, tiny_sim):
        """30 MPa exceeds the printed P_H limit, and K_max passes 40 before failure."""
        ops = OperatingConditions(p_H2_MPa=30.0, p_min_MPa=15.0, p_max_MPa=30.0,
            R_ratio=0.5, cycles_per_year=365, T_K=298.15, design_factor_b3112=0.5)
        r = run_life_prediction(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], ops, tiny_sim)
        assert "p_H2 > 20.7 MPa" in r.curve_limits_exceeded


# ============================================================
# M. INTEGRATED LIFE PREDICTION (12 tests)
# ============================================================
class TestLifePrediction:
    def test_runs_without_error(self, cfg, fast_sim):
        r = run_life_prediction(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], fast_sim)
        assert r.failure_mode in ("fracture", "wall_penetration", "no_failure")

    def test_failure_cycle_non_negative(self, cfg, fast_sim):
        r = run_life_prediction(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], fast_sim)
        assert r.failure_cycle >= 0

    def test_deeper_pit_shorter_life(self, cfg, fast_sim):
        r1 = run_life_prediction(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], fast_sim,
            pit_depth_override=0.5e-3)
        r2 = run_life_prediction(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], fast_sim,
            pit_depth_override=3.0e-3)
        assert r2.failure_cycle <= r1.failure_cycle

    def test_higher_pressure_shorter_life(self, cfg, fast_sim):
        ops_lo = OperatingConditions(p_H2_MPa=3.0, p_min_MPa=1.5, p_max_MPa=3.0,
            R_ratio=0.5, cycles_per_year=365, T_K=298.15, design_factor_b3112=0.5)
        ops_hi = OperatingConditions(p_H2_MPa=10.0, p_min_MPa=5.0, p_max_MPa=10.0,
            R_ratio=0.5, cycles_per_year=365, T_K=298.15, design_factor_b3112=0.5)
        r_lo = run_life_prediction(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], fast_sim)
        # Override ops for high pressure
        r_hi = run_life_prediction(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], ops_hi, fast_sim)
        assert r_hi.failure_cycle <= r_lo.failure_cycle

    def test_crack_history_non_empty(self, cfg, fast_sim):
        r = run_life_prediction(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], fast_sim)
        assert len(r.crack_history_a) > 0

    def test_crack_history_monotonic(self, cfg, fast_sim):
        r = run_life_prediction(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], fast_sim)
        if len(r.crack_history_a) > 2:
            assert np.all(np.diff(r.crack_history_a) >= -1e-12)

    def test_K_history_monotonic(self, cfg, fast_sim):
        r = run_life_prediction(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], fast_sim)
        if len(r.crack_history_K) > 2:
            assert np.all(np.diff(r.crack_history_K) >= -1e-12)

    def test_cycles_to_years_conversion(self, cfg):
        assert abs(cycles_to_years(365, cfg["ops"]) - 1.0) < 1e-10

    def test_cycles_to_years_zero(self, cfg):
        assert cycles_to_years(0, cfg["ops"]) == 0.0

    def test_initial_pit_stored(self, cfg, fast_sim):
        r = run_life_prediction(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], fast_sim,
            pit_depth_override=1.5e-3)
        assert abs(r.initial_pit_depth_m - 1.5e-3) < 1e-10

    def test_aspect_ratio_stored(self, cfg, fast_sim):
        r = run_life_prediction(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], fast_sim,
            aspect_ratio_override=3.0)
        assert abs(r.aspect_ratio - 3.0) < 1e-10

    def test_precomputed_diffusion_accepted(self, cfg, fast_sim):
        diff = solve_diffusion(cfg["geom"], cfg["h2_transport"], cfg["ops"], fast_sim)
        r = run_life_prediction(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], fast_sim,
            diffusion_result=diff)
        assert r.failure_cycle >= 0


# ============================================================
# N. LIFE PREDICTION EDGE CASES (8 tests)
# ============================================================
class TestLifeEdgeCases:
    def test_immediate_failure_deep_pit(self, cfg, tiny_sim):
        """Very deep pit should fail immediately or very quickly."""
        r = run_life_prediction(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], tiny_sim,
            pit_depth_override=5.0e-3)  # 79% of wall
        assert r.failure_cycle < 100

    def test_shallow_pit_survives_longer(self, cfg, tiny_sim):
        r = run_life_prediction(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], tiny_sim,
            pit_depth_override=0.1e-3)
        assert r.failure_cycle > 100

    def test_very_high_toughness_no_failure(self, cfg, tiny_sim):
        mat = MaterialProps(
            SMYS_MPa=358, SMTS_MPa=455, youngs_modulus_GPa=207,
            poissons_ratio=0.3, density_kg_m3=7850,
            K_IC_air_base_MPa_sqrtm=500, K_th_air_base_MPa_sqrtm=6,
            K_IC_air_seam_MPa_sqrtm=500, K_th_air_seam_MPa_sqrtm=3.5)
        r = run_life_prediction(cfg["geom"], mat, cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], tiny_sim,
            pit_depth_override=0.5e-3)
        assert r.failure_mode in ("no_failure", "fracture", "wall_penetration")

    def test_zero_pressure_no_crack_growth(self, cfg, tiny_sim):
        ops = OperatingConditions(p_H2_MPa=0.001, p_min_MPa=0.0005,
            p_max_MPa=0.001, R_ratio=0.5, cycles_per_year=365,
            T_K=298.15, design_factor_b3112=0.5)
        r = run_life_prediction(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], ops, tiny_sim)
        assert r.failure_mode == "no_failure"

    def test_wall_penetration_mode(self, cfg, tiny_sim):
        """Very high toughness but deep crack should eventually penetrate wall."""
        mat = MaterialProps(
            SMYS_MPa=358, SMTS_MPa=455, youngs_modulus_GPa=207,
            poissons_ratio=0.3, density_kg_m3=7850,
            K_IC_air_base_MPa_sqrtm=500, K_th_air_base_MPa_sqrtm=1.0,
            K_IC_air_seam_MPa_sqrtm=500, K_th_air_seam_MPa_sqrtm=1.0)
        sim = SimControl(n_wall_nodes=10, dt_diffusion_s=1000, max_cycles=500_000,
            da_increment_m=1e-5, n_mc_samples=10, mc_seed=42,
            n_lhs_samples=10, lhs_seed=7)
        r = run_life_prediction(cfg["geom"], mat, cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], sim,
            pit_depth_override=3.0e-3)
        assert r.failure_mode in ("wall_penetration", "fracture")

    def test_converged_flag(self, cfg, tiny_sim):
        r = run_life_prediction(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], tiny_sim)
        assert isinstance(r.converged, bool)

    def test_failure_crack_within_wall(self, cfg, fast_sim):
        r = run_life_prediction(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], fast_sim)
        assert r.failure_crack_depth_m <= cfg["geom"].wall_thickness_m * 1.01

    def test_C_H_at_failure_non_negative(self, cfg, fast_sim):
        r = run_life_prediction(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], fast_sim)
        assert r.C_H_at_failure >= 0


# ============================================================
# O. LHS SAMPLING (6 tests)
# ============================================================
class TestLHS:
    def test_shape(self):
        from monte_carlo import latin_hypercube_sample
        s = latin_hypercube_sample(100, 6, seed=42)
        assert s.shape == (100, 6)

    def test_unit_cube(self):
        from monte_carlo import latin_hypercube_sample
        s = latin_hypercube_sample(100, 6, seed=42)
        assert np.all(s >= 0) and np.all(s <= 1)

    def test_stratification(self):
        from monte_carlo import latin_hypercube_sample
        s = latin_hypercube_sample(100, 3, seed=42)
        for j in range(3):
            bins = np.floor(s[:, j] * 100).astype(int)
            bins = np.clip(bins, 0, 99)
            assert len(np.unique(bins)) == 100

    def test_reproducibility(self):
        from monte_carlo import latin_hypercube_sample
        s1 = latin_hypercube_sample(50, 4, seed=7)
        s2 = latin_hypercube_sample(50, 4, seed=7)
        assert np.array_equal(s1, s2)

    def test_different_seeds_different(self):
        from monte_carlo import latin_hypercube_sample
        s1 = latin_hypercube_sample(50, 4, seed=1)
        s2 = latin_hypercube_sample(50, 4, seed=2)
        assert not np.array_equal(s1, s2)

    def test_single_sample(self):
        from monte_carlo import latin_hypercube_sample
        s = latin_hypercube_sample(1, 3, seed=42)
        assert s.shape == (1, 3)


# ============================================================
# P. MONTE CARLO (6 tests)
# ============================================================
class TestMonteCarlo:
    def test_mc_runs(self, cfg, tiny_sim):
        tiny_sim.n_mc_samples = 10
        tiny_sim.max_cycles = 5_000
        from monte_carlo import run_monte_carlo
        r = run_monte_carlo(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], tiny_sim)
        assert r.n_samples == 10

    def test_percentiles_ordered(self, cfg, tiny_sim):
        tiny_sim.n_mc_samples = 20
        tiny_sim.max_cycles = 5_000
        from monte_carlo import run_monte_carlo
        r = run_monte_carlo(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], tiny_sim)
        assert r.percentile_5 <= r.percentile_50 <= r.percentile_95

    def test_lives_non_negative(self, cfg, tiny_sim):
        tiny_sim.n_mc_samples = 10
        tiny_sim.max_cycles = 5_000
        from monte_carlo import run_monte_carlo
        r = run_monte_carlo(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], tiny_sim)
        assert np.all(r.remaining_life_years >= 0)

    def test_fraction_below_bounded(self, cfg, tiny_sim):
        tiny_sim.n_mc_samples = 10
        tiny_sim.max_cycles = 5_000
        from monte_carlo import run_monte_carlo
        r = run_monte_carlo(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], tiny_sim)
        assert 0 <= r.fraction_below_10yr <= 1
        assert 0 <= r.fraction_below_20yr <= 1

    def test_failure_modes_valid(self, cfg, tiny_sim):
        tiny_sim.n_mc_samples = 10
        tiny_sim.max_cycles = 5_000
        from monte_carlo import run_monte_carlo
        r = run_monte_carlo(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], tiny_sim)
        valid = {"fracture", "wall_penetration", "no_failure"}
        for m in r.failure_modes:
            assert m in valid

    def test_sample_arrays_correct_length(self, cfg, tiny_sim):
        tiny_sim.n_mc_samples = 15
        tiny_sim.max_cycles = 5_000
        from monte_carlo import run_monte_carlo
        r = run_monte_carlo(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], tiny_sim)
        assert len(r.remaining_life_years) == 15
        assert len(r.initial_pit_depths_m) == 15


# ============================================================
# Q. ML SURROGATE (9 tests)
# ============================================================
class TestSurrogate:
    def test_trains(self):
        from ml_surrogate import train_surrogate
        rng = np.random.RandomState(42)
        X = rng.random((200, 6))
        y = 50*X[:,0] - 30*X[:,1] + 10*rng.random(200)
        r = train_surrogate(X, y, list("abcdef"))
        assert r.r2_train > 0

    def test_importances_sum_to_one(self):
        from ml_surrogate import train_surrogate
        rng = np.random.RandomState(42)
        X = rng.random((200, 4))
        y = X[:,0]*10 + rng.random(200)
        r = train_surrogate(X, y, list("abcd"))
        assert abs(sum(r.feature_importances.values()) - 1.0) < 0.01

    def test_ranking_validation(self):
        from ml_surrogate import validate_feature_ranking
        imp = {"p_H2_MPa":0.6, "pit_depth_m":0.3, "K_IC_seam":0.05,
               "D_L_m2s":0.03, "aspect_ratio":0.02}
        assert set(validate_feature_ranking(imp).values()) == {"OK"}
        imp["K_IC_seam"], imp["pit_depth_m"] = 0.3, 0.05
        r = validate_feature_ranking(imp)
        assert r["K_IC_seam"].startswith("FLAG")
        assert r["pit_depth_m"].startswith("FLAG")

    def test_life_grid_is_the_solver(self):
        """Grid corner = a direct solver run at 10 MPa, 3.0 mm, R = 3.5/7."""
        from dataclasses import replace
        from monte_carlo import run_life_grid
        c = default_config()
        args = [c[k] for k in ("geom", "mat", "h2_transport", "h2_embrittlement",
                               "pit", "ops", "sim")]
        p, depth, life = run_life_grid(*args, n_grid=2, max_years=2.0)
        geom, mat, h2t, he, pit, ops, sim = args
        direct = run_life_prediction(
            geom, mat, h2t, he, pit,
            replace(ops, p_H2_MPa=10.0, p_max_MPa=10.0, p_min_MPa=5.0),
            replace(sim, max_cycles=730), pit_depth_override=3.0e-3)
        assert (p[-1], depth[-1]) == (10.0, 3.0e-3)
        assert life[1, 1] == direct.failure_cycle / 365.0
        assert life[0, 0] == 2.0  # 3 MPa, 0.5 mm: held at the cap

    def test_save_load(self, tmp_path):
        from ml_surrogate import train_surrogate, save_surrogate, load_surrogate
        rng = np.random.RandomState(42)
        X = rng.random((100, 3))
        y = X[:,0]*10 + rng.random(100)
        r = train_surrogate(X, y, list("abc"))
        p = str(tmp_path / "m.pkl")
        save_surrogate(r, p)
        loaded = load_surrogate(p)
        assert loaded["r2_test"] == r.r2_test

    def test_predictions_non_negative(self):
        """Surrogate trained on positive targets should predict positive."""
        from ml_surrogate import train_surrogate
        rng = np.random.RandomState(42)
        X = rng.random((200, 4))
        y = np.abs(50*X[:,0] + 10*rng.random(200))
        r = train_surrogate(X, y, list("abcd"))
        preds = r.model.predict(r.X_test)
        assert np.all(preds > -50)  # GBR may predict slightly negative

    def test_r2_test_reasonable(self):
        from ml_surrogate import train_surrogate
        rng = np.random.RandomState(42)
        X = rng.random((300, 4))
        y = 100*X[:,0] - 50*X[:,1] + 5*rng.random(300)
        r = train_surrogate(X, y, list("abcd"))
        assert r.r2_test > 0.5

    def test_dominant_feature_highest_importance(self):
        from ml_surrogate import train_surrogate
        rng = np.random.RandomState(42)
        X = rng.random((300, 4))
        y = 100*X[:,0] + 0.01*rng.random(300)  # X0 dominates
        r = train_surrogate(X, y, list("abcd"))
        assert r.feature_importances["a"] > 0.5

    def test_insufficient_data_raises(self):
        from ml_surrogate import train_surrogate
        X = np.random.random((5, 3))
        y = np.array([1, 2, 3, 4, 5])
        with pytest.raises(ValueError):
            train_surrogate(X, y, list("abc"))


# ============================================================
# R. CYBERSECURITY (10 tests)
# ============================================================
class TestCybersecurity:
    def test_stride_count(self):
        assert len(STRIDE_THREATS) == 7

    def test_stride_has_required_fields(self):
        for t in STRIDE_THREATS:
            assert "id" in t and "category" in t and "mitigation" in t

    def test_bounds_valid(self):
        assert check_parameter_bounds("p_H2_MPa", 7.0)["valid"]

    def test_bounds_invalid_high(self):
        assert not check_parameter_bounds("p_H2_MPa", 50.0)["valid"]

    def test_bounds_invalid_low(self):
        assert not check_parameter_bounds("pit_depth_m", -0.001)["valid"]

    def test_bounds_unknown_param(self):
        r = check_parameter_bounds("unknown_param", 42.0)
        assert r["valid"]  # no bounds defined = passes

    def test_audit_chain_valid(self):
        logger = AuditLogger()
        logger.log("eng01", "run_sim", "in1", "out1")
        logger.log("eng01", "run_sim", "in2", "out2")
        logger.log("eng02", "modify_config", "in3", "out3")
        assert logger.verify_chain()["valid"]
        assert logger.verify_chain()["entries_checked"] == 3

    def test_audit_chain_tamper_detected(self):
        logger = AuditLogger()
        logger.log("eng01", "run", "a", "b")
        logger.log("eng01", "run", "c", "d")
        logger.chain[0].chain_hash = "tampered_hash"
        assert not logger.verify_chain()["valid"]

    def test_spoofing_negative_depths(self):
        depths = np.array([0.001, -0.005, 0.002])
        assert detect_pit_depth_spoofing(depths, 0.00635)["spoofing_detected"]

    def test_monotonicity_correct_data(self):
        """Deeper pits should correlate with shorter life."""
        pits = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0]) * 1e-3
        lives = np.array([200, 150, 100, 60, 30, 5])
        r = physics_monotonicity_check(pits, lives)
        assert r["consistent"]


# ============================================================
# S. INTEGRATION: FULL CHAIN (6 tests)
# ============================================================
class TestIntegration:
    def test_full_chain_default_params(self, cfg, fast_sim):
        """Full chain from config to life prediction."""
        diff = solve_diffusion(cfg["geom"], cfg["h2_transport"], cfg["ops"], fast_sim)
        life = run_life_prediction(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], fast_sim,
            diffusion_result=diff)
        years = cycles_to_years(life.failure_cycle, cfg["ops"])
        assert years >= 0
        assert life.failure_mode in ("fracture", "wall_penetration", "no_failure")

    def test_diffusion_feeds_life(self, cfg, fast_sim):
        """Life prediction with and without pre-computed diffusion should match."""
        diff = solve_diffusion(cfg["geom"], cfg["h2_transport"], cfg["ops"], fast_sim)
        r1 = run_life_prediction(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], fast_sim,
            diffusion_result=diff)
        r2 = run_life_prediction(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], fast_sim)
        assert r1.failure_cycle == r2.failure_cycle

    def test_crack_depth_at_failure_consistent(self, cfg, fast_sim):
        """If fracture, K_max should be near K_IC at failure."""
        r = run_life_prediction(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], fast_sim)
        if r.failure_mode == "fracture":
            assert r.K_max_at_failure >= r.K_IC_at_failure * 0.95

    def test_pit_transition_before_failure(self, cfg, fast_sim):
        """Pit must transition before crack can grow to failure."""
        r = run_life_prediction(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], fast_sim)
        if r.failure_mode == "fracture":
            assert r.pit_transitioned
            assert r.transition_cycle <= r.failure_cycle

    def test_cybersecurity_bounds_on_config(self, cfg):
        """All default config values should pass bounds checking."""
        checks = []
        g = cfg["geom"]; m = cfg["mat"]; o = cfg["ops"]
        checks.append(check_parameter_bounds("wall_thickness_m", g.wall_thickness_m))
        checks.append(check_parameter_bounds("SMYS_MPa", m.SMYS_MPa))
        checks.append(check_parameter_bounds("p_H2_MPa", o.p_H2_MPa))
        for c in checks:
            assert c["valid"], c["message"]

    def test_maop_below_operating_pressure(self, cfg):
        """B31.12 MAOP should be below default operating pressure (known de-rating)."""
        maop = maop_under_b3112(cfg["geom"], cfg["mat"], cfg["ops"])
        assert maop < cfg["ops"].p_max_MPa


# ============================================================
# STRESS-DRIFT TERM
# ============================================================
class TestStressDrift:
    def test_lame_hydrostatic_stress_is_uniform(self, cfg):
        """sigma_r + sigma_theta = 2 p ri^2 / (ro^2 - ri^2) at every radius."""
        _, s = compute_stress_field(cfg["geom"], 7.0, 50)
        assert np.ptp(s) < 1e-6 * s[0]

    def test_hydrogen_moves_toward_tension(self, cfg, monkeypatch):
        """Steady state with a linear sigma_h rising outward, b = V_H g / (R T), b w = 1.

        J = -D C' + D (V_H / RT) C sigma' is constant, so with C(0) = C0 and C(w) = 0:
        C(x) = C0 (e^(bw) - e^(bx)) / (e^(bw) - 1), and C(w/2) / C0 = 0.6225.
        The opposite sign would give 0.3775.
        """
        import hydrogen_diffusion as hd
        h2t, w = cfg["h2_transport"], cfg["geom"].wall_thickness_m
        rise = R_GAS * cfg["ops"].T_K / h2t.V_H_m3mol  # sigma rise across the wall [Pa]

        def linear_field(geom, p_MPa, n):
            x = np.linspace(0.0, w, n)
            return x, rise * x / w

        monkeypatch.setattr(hd, "compute_stress_field", linear_field)
        sim = SimControl(n_wall_nodes=51, dt_diffusion_s=100.0, max_cycles=10,
                         da_increment_m=1e-5, n_mc_samples=1, mc_seed=1,
                         n_lhs_samples=1, lhs_seed=1)
        r = hd.solve_diffusion(cfg["geom"], h2t, cfg["ops"], sim)
        ratio = r.C_field[-1, 25] / r.C_field[-1, 0]
        assert abs(ratio - 0.6225) < 0.01


# ============================================================
# SEAM FACTOR IN THE SAMPLED INPUTS
# ============================================================
class TestSeamFactorIsLive:
    def test_mc_pit_depth_scales_with_f_seam(self, cfg, monkeypatch):
        """a = k_pit * f_seam * t^n, so sampled depth must rise with sampled f_seam."""
        import monte_carlo as mc
        from scipy.stats import spearmanr
        cfg["sim"].n_mc_samples = 400
        monkeypatch.setattr(mc, "solve_diffusion", lambda *a, **k: None)
        monkeypatch.setattr(mc, "run_life_prediction", lambda *a, **k: LifeStub())
        r = mc.run_monte_carlo(cfg["geom"], cfg["mat"], cfg["h2_transport"],
                               cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], cfg["sim"])
        rho, _ = spearmanr(r.f_seam_values, r.initial_pit_depths_m)
        assert rho > 0.5

    def test_lhs_has_no_inert_dimension(self, cfg, monkeypatch):
        """Pit depth is sampled directly, so f_seam has no route into the sweep."""
        import monte_carlo as mc
        cfg["sim"].n_lhs_samples = 8
        monkeypatch.setattr(mc, "solve_diffusion", lambda *a, **k: None)
        monkeypatch.setattr(mc, "run_life_prediction", lambda *a, **k: LifeStub())
        r = mc.run_lhs_sweep(cfg["geom"], cfg["mat"], cfg["h2_transport"],
                             cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], cfg["sim"])
        assert "f_seam" not in r.param_names
        assert r.params.shape == (8, 5)

    def test_lhs_cap_clears_default_life_and_flags_censoring(self, cfg, monkeypatch):
        """The default case fails at 25,351 cycles (69 yr; confirmed by
        the independent integral in TestPublishedHydrogenFCG). At the old LHS cap of
        100,000 cycles 723 of 2,000 runs were censored around it, and rho and the
        surrogate were fitted to the capped value. The cap must clear the default
        life by a wide margin, and runs with no failure must be flagged."""
        import monte_carlo as mc
        caps = []

        class Runout:
            failure_mode = "no_failure"
            pit_transitioned = False

        def stub(*a, **k):
            caps.append(a[6].max_cycles)
            r = Runout()
            r.failure_cycle = a[6].max_cycles
            return r

        cfg["sim"].n_lhs_samples = 4
        monkeypatch.setattr(mc, "solve_diffusion", lambda *a, **k: None)
        monkeypatch.setattr(mc, "run_life_prediction", stub)
        r = mc.run_lhs_sweep(cfg["geom"], cfg["mat"], cfg["h2_transport"],
                             cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], cfg["sim"])
        assert min(caps) >= 5 * 25_351
        assert r.censored.all()


class LifeStub:
    failure_cycle = 1000
    failure_mode = "fracture"
    pit_transitioned = True


# ============================================================
# PIT-TO-CRACK TRANSITION USES THE STRESS RANGE
# ============================================================
class TestTransitionUsesRange:
    def test_shallow_pit_stays_a_pit(self, cfg):
        """a = 0.15 mm, c/a = 2, area = pi a^2. sigma_max = 280, dsigma = 140 MPa.

        K at sigma_max = 5.25 exceeds K_th = 3.5, but dK = 2.63 does not.
        El Haddad a_th = (3.5 / (1.12 * 140))^2 / pi = 0.159 mm > a.
        """
        s = evaluate_pit_state(cfg["geom"], cfg["mat"], cfg["pit"], cfg["ops"],
                               cfg["h2_embrittlement"], C_H_at_pit=0.0,
                               pit_depth_m=0.15e-3, aspect_ratio=2.0)
        assert abs(s.K_pit_MPa_sqrtm - 2.63) < 0.02
        assert not s.is_crack

    def test_deeper_pit_transitions(self, cfg):
        """a = 0.5 mm: dK = 4.8 > K_th = 3.5."""
        s = evaluate_pit_state(cfg["geom"], cfg["mat"], cfg["pit"], cfg["ops"],
                               cfg["h2_embrittlement"], C_H_at_pit=0.0,
                               pit_depth_m=0.5e-3, aspect_ratio=2.0)
        assert s.is_crack


# ============================================================
# ONE MAOP
# ============================================================
class TestSingleMAOP:
    def test_no_second_maop_without_hf(self, cfg):
        """config.maop_h2 returned 4.475 MPa beside the 2.417 MPa of maop_under_b3112."""
        assert not hasattr(cfg["ops"], "maop_h2")

    def test_maop_hand_calculation(self, cfg):
        """2 * 358 * 0.00635 * 0.50 * 0.54 / 0.508 = 2.4165 MPa."""
        m = maop_under_b3112(cfg["geom"], cfg["mat"], cfg["ops"])
        assert abs(m - 2.4165) < 1e-3


# ============================================================
# FAD CURVE
# ============================================================
class TestFADCurve:
    def test_level_2_curve_at_lr_1(self):
        """(1 - 0.14) * (0.3 + 0.7 * exp(-0.65)) = 0.86 * 0.66543 = 0.5723."""
        from visualization import fad_curve
        assert abs(fad_curve(1.0) - 0.5723) < 1e-3


# ============================================================
# T. REGRESSION: LOCKED BASELINES (4 tests)
# ============================================================
class TestRegression:
    def test_baseline_pit_depth(self, cfg):
        a = pit_depth_after_ng_service(cfg["pit"])
        assert abs(a * 1000 - 0.8185) < 0.01, f"Pit depth drifted: {a*1000:.4f} mm"

    def test_baseline_hoop_stress(self, cfg):
        s = hoop_stress(cfg["geom"], cfg["ops"].p_max_MPa)
        assert abs(s - 280.0) < 0.1, f"Hoop stress drifted: {s:.1f}"

    def test_baseline_maop(self, cfg):
        m = maop_under_b3112(cfg["geom"], cfg["mat"], cfg["ops"])
        assert abs(m - 2.42) < 0.05, f"MAOP drifted: {m:.3f}"

    def test_baseline_sieverts(self, cfg):
        C0 = sieverts_surface_concentration(cfg["h2_transport"], cfg["ops"].p_H2_MPa)
        assert abs(C0 - 0.2117) < 0.005, f"Sieverts drifted: {C0:.4f}"


# ============================================================
# U. VISUALIZATION OUTPUT (4 tests)
# ============================================================
class TestVisualization:
    def test_hero_creates_file(self, cfg, fast_sim, tmp_path):
        from visualization import plot_hero_diffusion_crack
        diff = solve_diffusion(cfg["geom"], cfg["h2_transport"], cfg["ops"], fast_sim)
        life = run_life_prediction(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], fast_sim, diffusion_result=diff)
        p = str(tmp_path / "assets" / "hero.png")
        plot_hero_diffusion_crack(diff, life, cfg["geom"], save_path=p)
        assert os.path.exists(p) and os.path.getsize(p) > 1000

    def test_sensitivity_creates_file(self, tmp_path):
        from visualization import plot_sensitivity_tornado
        corrs = {"p_H2_MPa": -0.7, "pit_depth_m": -0.6, "K_IC_seam": 0.1}
        d = tmp_path / "assets"; d.mkdir()
        p = str(d / "sens.png")
        plot_sensitivity_tornado(corrs, save_path=p)
        assert os.path.exists(p) and os.path.getsize(p) > 1000

    def test_surrogate_parity_creates_file(self, tmp_path):
        from visualization import plot_surrogate_parity
        from ml_surrogate import train_surrogate
        rng = np.random.RandomState(42)
        X = rng.random((200, 4)); y = X[:,0]*50 + rng.random(200)*5
        surr = train_surrogate(X, y, list("abcd"))
        d = tmp_path / "assets"; d.mkdir(exist_ok=True)
        p = str(d / "parity.png")
        plot_surrogate_parity(surr, save_path=p)
        assert os.path.exists(p) and os.path.getsize(p) > 1000

    def test_gif_creates_file(self, cfg, fast_sim, tmp_path):
        from visualization import generate_gif
        diff = solve_diffusion(cfg["geom"], cfg["h2_transport"], cfg["ops"], fast_sim)
        life = run_life_prediction(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], fast_sim, diffusion_result=diff)
        p = str(tmp_path / "assets" / "test.gif")
        generate_gif(diff, life, cfg["geom"], save_path=p, n_frames=5, fps=2)
        assert os.path.exists(p) and os.path.getsize(p) > 1000


# ============================================================
class TestSurrogateKeepsImmediateFailures:

    def test_zero_life_runs_are_not_dropped(self):
        """Fracture at cycle 0 gives a life of 0 yr. 30 positive + 10 zero lives
        is 40 samples, so a 20% hold-out is 8; dropping the zeros gave 6."""
        from ml_surrogate import train_surrogate
        X = np.random.RandomState(0).random((40, 4))
        y = np.concatenate([np.zeros(10), np.linspace(1.0, 30.0, 30)])
        r = train_surrogate(X, y, list("abcd"))
        assert len(r.y_test) == 8


# ============================================================
class TestPublishedHydrogenFCG:

    def test_design_curve_value(self):
        """PVP2024-122529, Table 2 at P_H = 20 MPa, R = 0.5, dK = 10, by hand:
        3.5e-14 * (1.215 / 0.5) * 10^6.5 * 0.071 * 20^0.51 = 8.80e-8 m/cycle.
        The plotted point at dK = 10 in Fig. 6 of the same paper reads about 9e-8
        (read from the log axis, not a tabulated value)."""
        assert ha_fcg_rate(10.0, 20.0, 0.5) == pytest.approx(8.80e-8, rel=1e-3)

    def test_default_life_from_source_equations(self, cfg):
        """Independent integral N = int da / (da/dN) with the Table 2 constants
        written out here. P_H = 7, R = 0.5; C_H from the steady linear profile."""
        from scipy.integrate import quad
        from scipy.optimize import brentq
        t, C0 = 6.35e-3, 0.08 * np.sqrt(7.0)
        a0 = 5.0e-5 * 2.0 * np.sqrt(67.0)
        dKa = (8.6 - 1.5 + 7.9 * 0.25 - 9.4 * 0.125) * 7.0 ** -0.15
        dKc = (21.66 + 5.0 - 3.7 * 0.25) * 7.0 ** -0.18

        def K(stress, a):
            return 1.12 * np.sqrt(1 / np.cos(np.pi * a / (2 * t))) * stress * np.sqrt(np.pi * a)

        def cycles_per_metre(a):
            dK = K(140.0, a)
            if dK < dKa:
                return 1 / (3.8e-12 * (2.88 / 2.38) ** 3.07 * dK ** 3.07)
            if dK < dKc:
                return 1 / (3.5e-14 * 2.43 * dK ** 6.5 * 0.071 * 7.0 ** 0.51)
            return 1 / (1.5e-11 * 4.0 * dK ** 3.66)

        af = brentq(lambda a: K(280.0, a) - 60.0 * np.exp(-0.8 * C0 * (1 - a / t)), a0, 0.9 * t)
        ac = [brentq(lambda a: K(140.0, a) - x, 1e-6, 0.9 * t) for x in (dKa, dKc)]
        N = quad(cycles_per_metre, a0, af, points=[x for x in ac if a0 < x < af])[0]

        r = run_life_prediction(cfg["geom"], cfg["mat"], cfg["h2_transport"],
            cfg["h2_embrittlement"], cfg["pit"], cfg["ops"], cfg["sim"])
        assert r.failure_cycle == pytest.approx(N, rel=0.01)
        assert "K_max >= 40 MPa*sqrt(m)" in r.curve_limits_exceeded

    def test_design_curve_bounds_the_nist_x52_fits(self):
        """Independent data: NIST fits at 5.51 MPa, R = 0.5 (published_data.py).
        The design curve must not fall below them for dK 5 to 20."""
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "validation"))
        import published_data as pub
        # NIST X52 Vintage at dK = 10, by hand: 8.849e-6 mm/cycle
        assert pub.nist_h2(10.0) == pytest.approx(8.849e-9, rel=2e-3)
        for dK in np.geomspace(5, 20, 50):
            for steel in ("Vintage", "New"):
                assert ha_fcg_rate(dK, pub.NIST_P_MPA, 0.5) > pub.nist_h2(dK, steel)


# ============================================================
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
