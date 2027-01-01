# INTEGRITY CODE SERIES — Week 7
## Hydrogen Conversion of Aging LF-ERW Pipeline: Coupled Diffusion-Fracture Life Prediction

[![CI](https://github.com/felipearocha/integrity-code-series-week7-h2-lferw/actions/workflows/ci.yml/badge.svg)](https://github.com/felipearocha/integrity-code-series-week7-h2-lferw/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Tests: 197 passing](https://img.shields.io/badge/tests-197%20passing-brightgreen.svg)](tests)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20172481.svg)](https://doi.org/10.5281/zenodo.20172481)

---

## Problem Statement

Can a 1959-vintage 20-inch API 5L X52 low-frequency ERW pipeline with pre-existing selective seam corrosion pits be safely converted from natural gas to hydrogen service?

This is the same pipe specification that failed at Willow River, Minnesota on January 16, 2026 (PHMSA Corrective Action Order, which identifies 20-inch 1959 API 5L X52 LF-ERW pipe).

ASME is developing a hydrogen chapter in B31.8, moving pipeline requirements out of B31.12.

## Key Results

From `python run_all.py`, with the default [ASSUMED] parameters. These are model outputs for a demonstration case, not a conversion assessment.

| Case | Result |
|------|--------|
| Default case, 0.82 mm pit, 7 MPa | Fracture at 25,351 cycles (69 years) |
| Monte Carlo, 10,000 samples | P5 = 1.4 yr, P50 = 25 yr, P95 = 259 yr |
| Fraction of samples below 10 yr | 28.4% |
| Surrogate on held-out LHS runs that fail before the cap | R² = 0.993, MAE = 14.8 yr (median held-out life 14 yr) |

| LHS parameter (2,000 samples) | Spearman rho |
|-------------------------------|--------------|
| Hydrogen pressure | -0.81 |
| Initial pit depth | -0.54 |
| Seam toughness K_IC | +0.05 |
| Aspect ratio c/a | +0.02 |
| Diffusivity D_L | 0.00 |

The crack growth law is a published **design curve, an upper bound** on laboratory data, so these lives are on the conservative side as far as crack growth goes. That does not make them conservative overall: see [Limitations](#limitations).

The LHS sweep runs to 1,000,000 cycles (2,740 years). 59 of the 2,000 runs (3.0%) reach that cap without failing. They tie at the cap in the Spearman ranks, above every failure, and are left out of the surrogate. Another 52 runs (2.6%) fracture at the first cycle (life 0); the surrogate is trained and tested with them.

**The surrogate is not a life predictor.** The R² is carried by the long lives. The mean absolute error is 1.1 yr for held-out lives below 10 yr, 5.7 yr from 10 to 100 yr and 48 yr above 100 yr. On the 12 held-out runs with life 0 it predicts -2.4 to +1.1 years, and 26 held-out runs with a positive life are predicted at or below zero. The [iso-risk map](assets/iso_risk_contour.png) does not use the surrogate: it is the physics solver on a regular 40 x 40 grid of hydrogen pressure (3 to 10 MPa, steps of 0.18 MPa) by initial pit depth (0.5 to 3.0 mm, steps of 0.064 mm), with every other input at its default and runs stopped at 300 years. Contours are interpolated between grid points. Above 8.95 MPa the map is above yield (see [Limitations](#limitations)).

Monte Carlo and LHS runs are not individually flagged against the design-curve limits; any run whose degraded K_IC exceeds 40 MPa√m ends outside the K_max limit.

Pressure dominates: it sets the stress and the pressure term of the growth law. Diffusivity has no influence: the wall reaches its steady hydrogen profile within days, while crack growth takes years.

The fracture life above is not a safe life: see the FAD note in [Limitations](#limitations).

![Hydrogen concentration through the wall over the first week, and crack depth versus fatigue cycles to fracture](assets/hero_h2_crack.png)

![Monte Carlo remaining life: CDF with P5, P50 and P95, and histogram with the censored runouts at the cycle cap](assets/mc_cdf.png)

## Validation

**Verification, not validation, for the crack growth law itself.** `ha_fcg_rate` is the published design curve (term 4 below), so agreement with that curve only shows that it was typed in correctly. A test reproduces it at one point by hand: $8.8\times10^{-8}$ m/cycle at 20 MPa, R = 0.5, ΔK = 10, against about $9\times10^{-8}$ read from Fig. 6 of the source (an axis reading; the paper tabulates no rates).

**Consistency check against NIST X52 fits, not a validation of life prediction.** The design curve is an upper bound, so lying above fits to measured data is expected by construction. NIST fitted measured API 5L X52 data separately. Ratio of the design curve to each fit at the fit's conditions (5.51 MPa H2, R = 0.5), ΔK 5 to 20 MPa√m:

| NIST fit | ΔK 5 | ΔK 8 | ΔK 10 | ΔK 15 | ΔK 20 | Min | Median (log-spaced) | Max |
|---|---|---|---|---|---|---|---|---|
| X52 Vintage | 2.15 | 3.79 | 5.15 | 5.72 | 5.99 | 1.91 | 5.15 | 6.62 |
| X52 New | 1.57 | 1.61 | 1.86 | 2.59 | 3.61 | 1.13 | 1.86 | 3.82 |

The design curve stays above both NIST fitted curves over the whole range, by a factor of 1.1 to 6.6 in rate. This is a statement about the fitted curves, not about the scatter of the data points. The air branch is 1.4 to 2.2 times the NIST Vintage air fit.

![Design curve against NIST X52 fits on log-log axes, with the comparison range shaded](assets/validation_ha_fcg.png)

Default case with only the crack growth law replaced (ΔK runs from 8.0 to 28.6 MPa√m; about 99% of the cycles are at ΔK ≤ 20). The NIST rates were measured at 5.51 MPa and the default case is at 7 MPa:

| Crack growth law | Life, cycles | Years |
|---|---|---|
| Package: design curve, 7 MPa | 25,351 | 69 |
| NIST X52 New fit, 5.51 MPa rates | 53,107 | 145 |
| NIST X52 Vintage fit, 5.51 MPa rates | 136,436 | 374 |

**Units.** Amaro Table 2 states mm/cycle in its metric form, and this is how it is used. Check: the Table 1 upper bound at ΔK = 10 gives $8.3\times10^{-5}$ mm/cycle, which is where the dashed curve of the paper's Fig. 11 lies on its mm/cycle axis; read as m/cycle it would be 1,000 times higher and off that chart.

**Sources.** Amaro, White, Looney, Drexler, Slifka (2018), *J. Pressure Vessel Technol.* 140, 021403, [10.1115/1.4038824](https://doi.org/10.1115/1.4038824), Table 2 and Eqs. 5, 6, 10-12 ([NIST copy](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=919464)). San Marchi, Ronevich, Bortot, Ortolani, Xu, Rana (2024), PVP2024-122529, Table 2 ([OSTI](https://www.osti.gov/servlets/purl/2587558)); it documents the technical basis of ASME B31.12 Code Case 220, and the constants here come from the paper, not from the code text.

**Not validated:**

- the ERW seam or bond line (no LF-ERW seam data were used or compared here);
- the pit-to-crack transition;
- loading frequency (see [Limitations](#limitations));
- the hydrogen degradation of $K_{IC}$ and $K_{th}$, and the Sieverts constant;
- the simplified stress intensity factor;
- the pipe-scale life: there is no comparison with any full-scale test.

### Step-size convergence

`run_life_prediction` takes one cycle per step. Repeating its loop with h cycles per step (`validation/convergence.py`):

| Step h, cycles | Life, cycles | Observed order | Error estimate, cycles |
|---|---|---|---|
| 160 | 25,824.8 | | |
| 80 | 25,606.0 | | |
| 40 | 25,481.7 | 0.82 | 163.7 |
| 20 | 25,415.2 | 0.90 | 76.6 |
| 10 | 25,381.7 | 0.99 | 33.9 |
| 5 | 25,364.7 | 0.98 | 17.5 |

The order approaches 1, as expected for forward Euler. The Richardson limit is 25,347.2 cycles; one cycle per step gives 25,350.9 (interpolated), 0.015% above it.

```bash
python validation/compare_ha_fcg.py   # ratios, lives and the figure
python validation/convergence.py      # convergence table
```

## Governing Equations

[**view the full rendered reference**](https://htmlpreview.github.io/?https://github.com/felipearocha/integrity-code-series-week7-h2-lferw/blob/main/docs/equations.html)

Every constant is tagged `[ASSUMED]` (requires experimental calibration) or is a published standard or physical-constant value. The physics is a 5-mechanism sequential chain; the full MathJax reference is in **[docs/equations.html](docs/equations.html)**.

**1. Hydrogen diffusion: Fick's law with a stress-drift term** (`src/hydrogen_diffusion.py`):

```math
\frac{\partial C_L}{\partial t} = D_L\,\frac{\partial^2 C_L}{\partial x^2} - D_L\,\frac{V_H}{RT}\,\frac{\partial}{\partial x}\left(C_L\,\frac{\partial \sigma_h}{\partial x}\right)
```

$C_L$ is lattice hydrogen in mol/m³, $D_L$ diffusivity in m²/s, $V_H$ partial molar volume in m³/mol, $\sigma_h$ hydrostatic stress in Pa, $x$ depth from the inner wall, $R$ the gas constant, $T$ temperature in K.

Sievert's-law inner-surface boundary condition, with wall thickness $w$ and $S$ in mol/(m³ MPa^0.5):

```math
C_L(0,t) = C_0 = S\sqrt{p_{H_2}}, \qquad C_L(w,t) = 0, \qquad C_L(x,0) = 0
```

**2. Pit growth at the ERW seam** (power law from prior NG service, `src/pit_to_crack.py`):

```math
a_{\text{pit}}(t) = k_{\text{pit}}\,f_{\text{seam}}\,t^{\,n_{\text{pit}}}
```

$a_{\text{pit}}$ is pit depth in m, $t$ service years, $f_{\text{seam}}$ the seam enhancement factor.

**3. Pit-to-crack transition** (Murakami $\sqrt{\text{area}}$ stress intensity range against the hydrogen-degraded threshold):

```math
\Delta K_{\text{pit}} = 0.65\,\Delta\sigma\,\sqrt{\pi\sqrt{\text{area}}}, \qquad \text{area} = \frac{\pi}{2}\,c\,a
```

```math
K_{th}(C_H) = \max\left[K_{th,\text{air}}\,\exp\left(-\lambda_{th}\,\frac{C_H}{C_{\text{ref}}}\right),\; K_{th,\min}\right]
```

$\Delta\sigma$ is the cyclic hoop stress range in MPa, $a$ pit depth, $c$ half-length, $C_H$ the hydrogen concentration at the tip. The pit becomes a crack when $\Delta K_{\text{pit}} \ge K_{th}$ or when $a$ reaches the threshold crack depth (the El Haddad length form, with the applied range $\Delta\sigma$ where El Haddad et al. 1979 use the fatigue limit):

```math
a_{th} = \frac{1}{\pi}\left(\frac{K_{th}}{F\,\Delta\sigma}\right)^{2}, \qquad F = 1.12
```

**4. Fatigue crack growth in gaseous hydrogen: published design curve** (San Marchi et al. 2024, PVP2024-122529, Table 2; `src/ha_fcg.py`):

```math
\frac{da}{dN} =
\begin{cases}
3.8\times10^{-12}\left(\dfrac{2.88}{2.88-R}\right)^{3.07}\Delta K^{3.07} & \Delta K < \Delta K_a \\
3.5\times10^{-14}\,\dfrac{1+0.43R}{1-R}\,\Delta K^{6.5}\,g(P) & \Delta K_a \le \Delta K < \Delta K_c \\
1.5\times10^{-11}\,\dfrac{1+2R}{1-R}\,\Delta K^{3.66} & \Delta K \ge \Delta K_c
\end{cases}
```

```math
g(P) = 0.071\,P_H^{0.51},\qquad \Delta K_a = (8.6-3.0R+7.9R^2-9.4R^3)\,P_H^{-0.15},\qquad \Delta K_c = (21.66+10R-3.7R^2)\,P_H^{-0.18}
```

$da/dN$ is in m/cycle, $\Delta K$ in MPa√m, $P_H$ the hydrogen partial pressure in MPa and $R$ the ratio $K_{\min}/K_{\max}$. Here $R = p_{\min}/p_{\max} = 3.5/7 = 0.5$, from the configured pressure cycle (the minimum pressure is [ASSUMED]); the LHS sweep and the iso-risk grid keep that ratio as pressure varies. It is a **design (upper-bound) curve**. Printed limits: $P_H \le 20.7$ MPa, $K_{\max} < 40$ MPa√m and tensile strength below 915 MPa. The code evaluates the equations outside them and flags the result (`LifeResult.curve_limits_exceeded`, printed by `run_all.py`).

The stress intensity is $K = F\,\sigma\sqrt{\pi a}$ with

```math
F = 1.12\,\sqrt{\sec\left(\frac{\pi a}{2t}\right)}
```

where $t$ is the wall thickness. This is a simplified form, not the Newman-Raju (1981) parametric equation.

**5. Failure criterion** (hydrogen-degraded toughness):

```math
K_{\max} \ge K_{IC}(C_H), \qquad K_{IC}(C_H) = \max\left[K_{IC,\text{air}}\,\exp\left(-\lambda_K\,\frac{C_H}{C_{\text{ref}}}\right),\; K_{IC,\min}\right]
```

**MAOP in the ASME B31.12 form** (`src/ha_fcg.py → maop_under_b3112`):

```math
P = \frac{2\,\text{SMYS}\,t\,F\,H_f}{D}
```

$D$ is outside diameter. $F = 0.50$ and $H_f = 0.54$ are **[ASSUMED]** placeholders, not read from the code book. Result: 2.42 MPa.

## Repository Structure

```
integrity-code-series-week7-h2-lferw/
    src/
        config.py                    # All parameters, [ASSUMED] flags
        hydrogen_diffusion.py        # 1D through-wall H diffusion PDE
        pit_to_crack.py              # Murakami SIF, transition criteria
        ha_fcg.py                    # HA-FCG + integrated life engine
        monte_carlo.py               # MC + LHS parametric sweep
        ml_surrogate.py              # GBR surrogate, feature ranking
        cybersecurity.py             # STRIDE, audit chain, sensor integrity
        visualization.py             # All plots + animated GIF
    validation/
        published_data.py            # NIST X52 fits, with source
        compare_ha_fcg.py            # Design curve vs NIST fits, figure
        convergence.py               # Step-size study of the base-case life
    tests/
        test_suite.py                # 197 tests
    docs/
        equations.html               # Rendered (MathJax) governing equations
    assets/                          # Generated visuals
    run_all.py                       # Full chain + all figures
    README.md
    requirements.txt
```

## Execution Order

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run test suite (about 3 minutes)
python -m pytest tests/ -v

# 3. Smoke-run the whole chain: 20 MC + 60 LHS samples, figures to a temp folder (about 2 minutes)
python run_all.py --quick

# 4. Full run: 10,000 MC + 2,000 LHS samples, regenerates assets/ (all cores by default;
#    about 65 minutes with --workers 4)
python run_all.py
```

## Key Assumptions Requiring Experimental Calibration

All parameters flagged [ASSUMED] in config.py. Critical ones:

- Sievert's constant S: governs surface hydrogen uptake
- Hydrogen embrittlement exponents (lambda_K, lambda_th): control property degradation rate
- ERW seam toughness K_IC and threshold K_th: must be measured on actual seam material in pressurized H2
- Seam enhancement factor f_seam: depends on specific manufacturing vintage
- Design factor F and performance factor H_f: placeholders in the MAOP

## Limitations

- **The growth law is an upper bound, not a best estimate.** On the default case the NIST X52 fits give 2 to 5 times longer life; see [Validation](#validation).
- **The default case ends outside the curve's K_max limit.** K_max passes 40 MPa√m at cycle 25,165, and the last 186 cycles run from 40 to 57 MPa√m, where fracture is predicted. The source calls 40 an appropriate bound for some vintage pipeline steels.
- **No frequency term.** The design-curve source tests are at about 1 Hz; the default case is one cycle per day, about 1e-5 Hz, and no test at that rate was used. The sources do not agree on what this means: Ronevich et al. (SAND2024-13063J) report frequency-independent results at 1 Hz for the rates they examined, San Marchi et al. (PVP2019-93907) say the effect tends to saturate below 1 Hz with an exception for a high-strength steel, and Amaro et al. (2018) say the growth rate of pipeline steels is sensitive to loading frequency. No correction is applied.
- **No residual stress.** The design-curve paper says Code Case 220 adjusts R for weld residual stress. The package uses R from the pressure cycle only.
- **Threshold gate on top of the design curve.** The package stops growth below an assumed, hydrogen-degraded $K_{th}$. The design curve itself has no threshold. The default case starts above it.
- **The stress-drift term is zero here.** For the Lamé field $\sigma_r + \sigma_\theta$ is constant through the wall, so $\sigma_h$ is uniform. The term is implemented and tested, but crack-tip stress is not modelled, so stress does not concentrate hydrogen in this package.
- **No trapping.** Only lattice diffusion is solved. `E_trap_kJmol` is a stored value that no equation uses.
- **Aspect ratio has no effect.** The growth-stage stress intensity does not depend on $c/a$. In the pit-to-crack check the Murakami criterion can only be met before the threshold-depth criterion when $c/a > (2/\pi)(1.12/0.65)^4 \approx 5.6$, above the sampled values, so the +0.02 Spearman rho is sampling noise.
- **Dissolved hydrogen does not drive crack growth.** The growth law uses the gas pressure. The calculated concentration enters only through $K_{IC}$ and $K_{th}$. It is read from the uncracked wall at depth $a$; giving the tip $C_0$ instead changes the default life from 25,351 to 25,317 cycles.
- **Flaw location.** The flaw is treated as internal and gas-wetted: hydrogen enters at the inner wall and the growth law takes the gas pressure as input. An external flaw would not see the gas-side hydrogen environment assumed by the growth law, so these results do not apply to external pits. The pit-growth constants are [ASSUMED] and are not calibrated to internal corrosion data.
- **The sweep goes above yield.** Barlow hoop stress exceeds SMYS above 8.95 MPa; 300 of the 2,000 LHS runs sit there, outside the range of linear-elastic fracture mechanics.
- **The default case runs above the MAOP.** 7 MPa is 78% of SMYS and 2.9 times the placeholder MAOP of 2.42 MPa. It is a stress case, not a proposed operating point.
- **Pits do not grow in hydrogen service.** Pit depth is fixed at conversion; only a crack grows.
- **Plastic collapse does not end the life calculation.** Life stops at $K_{\max} \ge K_{IC}$ or at 90% wall. The FAD trajectory of the default case leaves the envelope much earlier, at 22,614 cycles (62 years), so the 69-year figure is a fracture life, not a safe life.
- **Life is capped.** Monte Carlo stops at 200,000 cycles (548 years; 1.1% of samples censored) and the LHS sweep at 1,000,000 cycles (2,740 years; 3.0% censored). The surrogate predicts only lives that end in failure before the cap.

## Cybersecurity (STRIDE)

7 threats documented (STRIDE + data poisoning). SHA-256 hash-chain audit logging.
Sensor spoofing detection for ILI data. Physics monotonicity check for training data
integrity. See `src/cybersecurity.py`.

## Escalation Table

| Dimension | Week 5 (MIC) | Week 6 (Galvanic) | **Week 7 (H2+LF-ERW)** |
|---|---|---|---|
| Physics coupling | Reaction-diffusion ODE | 2D Laplace + BV | **Transport PDE + fracture ODE** |
| Mechanism chain | Single (biofilm + acid) | Single (galvanic) | **5-mechanism sequential** |
| Probabilistic | Parametric sweep only | MCMC inverse | **Monte Carlo 10,000 + LHS** |
| Spatial | 1D chainage | 2D cross-section | **1D radial + through-wall** |
| Regulatory | None | None | **B31.12-form MAOP / PHMSA context** |

## Source Confidence Tiers

Every parameter in `config.py` is either a published standard or physical-constant value, or explicitly flagged `[ASSUMED]`. The tags follow three tiers:

- **T1 (standard, handbook, measured):** physical constants (Faraday, gas constant), API 5L X52 specification values (SMYS 358 MPa, SMTS 455 MPa), the partial molar volume of H in Fe (literature consensus), and the crack growth design curve (San Marchi et al. 2024, Table 2).
- **T2 (established closed-form derivations):** the Lamé thick-cylinder stress field, Barlow hoop stress, the Murakami √area surface-defect SIF, the threshold crack depth in the El Haddad form, the simplified surface-crack SIF, and the API 579-1/ASME FFS-1 Level 2 FAD curve as quoted in Bourga et al. 2016 (PVP2016-63876).
- **T3 (`[ASSUMED]` phenomenological fits requiring calibration):** the Sievert's constant S, lattice diffusivity D_L, the hydrogen-degradation exponents (lambda_K, lambda_th), the ERW-seam toughness and threshold values, the pit-growth constants (k_pit, n_pit, f_seam), and the MAOP factors F and H_f.

T3 values are marked `[ASSUMED]` at the point of use and must be measured in pressurized hydrogen before any engineering application.

## Disclaimer

Research tool only. Not for design, fitness-for-service, or safety-critical decisions
without site-specific calibration and independent PE review.

Not for production engineering decisions without experimental calibration of all
`[ASSUMED]` parameters. The hydrogen-degradation functions are phenomenological fits, not
measured constants. The crack growth law is a published design curve.

## License

MIT — Felipe Rocha. See [LICENSE](LICENSE).

## How to Cite

If this software contributes to your work, please cite both the software (this repository) and the underlying methods it implements.

**Software (archived release):**

> Rocha, F. (2026). *Integrity Code Series - Week 7 - Hydrogen Conversion of Aging LF-ERW Pipeline: Coupled Diffusion-Fracture Life Prediction* (Version 1.0.1) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.20172481

**BibTeX:**

```bibtex
@software{rocha_2026_week7,
  author       = {Rocha, Felipe},
  title        = {{Integrity Code Series - Week 7 - Hydrogen Conversion of Aging LF-ERW Pipeline: Coupled Diffusion-Fracture Life Prediction}},
  year         = 2026,
  publisher    = {Zenodo},
  version      = {v1.0.1},
  doi          = {10.5281/zenodo.20172481},
  url          = {https://doi.org/10.5281/zenodo.20172481}
}
```

| DOI | Points to |
|-----|-----------|
| [`10.5281/zenodo.20172481`](https://doi.org/10.5281/zenodo.20172481) (concept) | Always resolves to the latest version — use this for citation. |
| [`10.5281/zenodo.20172482`](https://doi.org/10.5281/zenodo.20172482) (version) | Pinned to v1.0.1 specifically — use when reproducibility matters. |

A machine-readable citation file is also available in [`CITATION.cff`](CITATION.cff) - GitHub will display a "Cite this repository" widget at the top right of the repo page that exports BibTeX / APA / RIS automatically.

## Integrity Code Series

Part of an ongoing series of physics-first integrity simulators by Felipe Rocha:

| # | Repo | Domain |
|---|---|---|
| Week 3 | [integrity-code-series-week3-f1-lap-simulation](https://github.com/felipearocha/integrity-code-series-week3-f1-lap-simulation) | F1 lap simulation (six-state model) |
| Week 6 | [integrity-code-series-week6-smartphone-galvanic](https://github.com/felipearocha/integrity-code-series-week6-smartphone-galvanic) | Smartphone galvanic corrosion (Laplace + Butler-Volmer) |
| **Week 7** | **[integrity-code-series-week7-h2-lferw](https://github.com/felipearocha/integrity-code-series-week7-h2-lferw)** | **LF-ERW H2 conversion (H diffusion + HA-FCG + B31.12-form MAOP) — this repo** |
| Week 8 | [integrity-code-series-week8-creep-fatigue-heater](https://github.com/felipearocha/integrity-code-series-week8-creep-fatigue-heater) | Creep-fatigue 9Cr-1Mo (Norton/Omega + Coffin-Manson) |
| Week 9 | [integrity-code-series-week9-cui](https://github.com/felipearocha/integrity-code-series-week9-cui) | CUI thermohygro-electrochemical (2 PDEs + Butler-Volmer, Strang) |
| Week 10 | [integrity-code-series-week10-nnph-scc](https://github.com/felipearocha/integrity-code-series-week10-nnph-scc) | NNpHSCC full-physics (Chen-Sutherby-Xing + BS 7910) |
| Week 11 | [integrity-code-series-week11-erosion-corrosion-multiphase](https://github.com/felipearocha/integrity-code-series-week11-erosion-corrosion-multiphase) | Erosion-corrosion multiphase (NORSOK M-506 + DNV-RP-O501 + G119 + API 579) |
