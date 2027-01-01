# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

The Fixed entries and the Changed entry about Limitations quote results computed with the earlier crack growth law. Current results are in the first entry below.

### Changed
- The iso-risk map is computed with the physics solver on a 40 x 40 grid of pressure x pit depth, no longer with the GBR surrogate, whose staircases and spikes were artefacts.
- The surrogate feature-ranking check expects hydrogen pressure and pit depth as the two leading inputs (it expected K_IC in the top three).
- Monte Carlo CDF figure: percentiles moved to a legend, one decimal under 10 yr.
- The LHS sweep takes R from the configured pressure cycle instead of repeating 0.5 (same value, same results).
- The flaw is stated to be internal and gas-wetted; the NIST comparison is described as a consistency check.
- **Crack growth law replaced.** The assumed single-slope law (3e-12 dK^3 times a hydrogen factor) is now the pressure-dependent design curve of San Marchi et al. 2024 (PVP2024-122529, Table 2), an upper bound. `C_paris_air`, `m_paris_air`, `alpha_H`, `beta_H`, `max_enhancement` and `hydrogen_enhancement_factor` are removed; `ha_fcg_rate` now takes (dK, p_H2, R). Default-case life 101,801 -> 25,351 cycles (279 -> 69 yr). Monte Carlo P5/P50/P95 47/189/431 -> 1.4/25/259 yr; below 10 yr 0.8% -> 28.4%. Spearman: p_H2 -0.86 -> -0.81, pit depth -0.46 -> -0.54, K_IC +0.11 -> +0.05. Surrogate R^2 0.994 -> 0.993, MAE 15.0 -> 14.8 yr. FAD exit about 60,000 -> 22,614 cycles. MAOP unchanged (2.42 MPa). All figures regenerated.
- Results outside the printed limits of the curve (p_H2, K_max, tensile strength) are flagged; the `p_H2_MPa` upper bound in `cybersecurity.py` is 20.0 -> 20.7.
- `run_all.py --workers N` (default: all cores).
- LHS runs above SMYS recounted: 300 of 2,000, not 299 (the sample does not depend on the growth law).
- Limitations now state: aspect ratio has no effect below c/a 5.6; hydrogen at the tip comes from the uncracked wall (82,545 instead of 101,801 cycles if the tip sees C0); 299 of 2,000 LHS runs exceed SMYS
- The a_th criterion is described as the threshold crack depth, not the El Haddad intrinsic size
- `F` and `H_f` are tagged `[ASSUMED]`: the cited B31.12 table could not be verified
- Oriani attribution removed: the model has no trapping
- News items that could not be verified removed from the README

### Fixed
- Surrogate training dropped the 52 of 2,000 LHS runs that fracture at the first cycle (life 0 yr) as if they were errors. They are now kept. Held-out set 381 -> 392 runs, R^2 0.993 -> 0.994, MAE 19.0 -> 15.0 yr. Parity and iso-risk figures regenerated; the parity axis now shows predictions below zero.
- LHS censoring: the sweep stopped at 100,000 cycles (274 yr), below the 279 yr default case, so 723 of 2,000 runs (154 of the 390 held-out runs) sat at the cap and Spearman rho and the surrogate were fitted to the capped value. The cap is now 1,000,000 cycles (2,740 yr): 43 runs (2.2%) censored. Censored runs are flagged and left out of the surrogate. Spearman rho: p_H2 -0.832 -> -0.855, pit depth -0.431 -> -0.460, K_IC +0.117 -> +0.109, c/a +0.026 -> +0.025, D_L +0.001 -> +0.004. Surrogate R^2 0.997 -> 0.993, MAE 3.5 -> 19.0 yr (lives now span 0 to 2,740 yr). Tornado, parity and iso-risk figures regenerated.
- Sign of the stress-drift term in the diffusion PDE: hydrogen now moves toward tension. With a linear test field C(w/2)/C0 goes 0.3775 -> 0.6225. No effect at the default Lame field, where sigma_h is uniform.
- `f_seam` was sampled and never used. It now scales pit depth in the Monte Carlo and is removed from the LHS sweep, which samples pit depth directly (6 -> 5 parameters).
- Pit-to-crack transition compares the threshold with the stress range: at a = 0.15 mm, K 5.25 -> dK 2.63 MPa sqrt(m); El Haddad a_th 0.040 -> 0.159 mm.
- `config.maop_h2` removed: it gave 4.475 MPa beside 2.417 MPa from `maop_under_b3112`.
- `plot_fad` used a hardcoded 7.0 MPa.
- FAD curve relabelled API 579-1 Level 2: the formula is that curve, not the BS 7910 Option 1 curve it was labelled as.
- All figures regenerated at the documented sample counts. The published Monte Carlo figure was a 200-sample run: P50 112 -> 189 yr, fraction below 10 yr 15% -> 0.8%.

### Docs
- docs: insert real Zenodo DOIs (concept 10.5281/zenodo.20172481, version 10.5281/zenodo.20172482)

### CI
- ci: drop Python 3.10 from matrix (modern scipy/numpy require >=3.11)
- ci: let test failures fail the job (remove `|| true`); bump checkout and setup-python to v7
- ci: Dependabot keeps pip floors unless required and groups github-actions updates

### Added
- `validation/`: comparison of the design curve with the NIST X52 fits (Amaro et al. 2018) at 5.51 MPa, R = 0.5: design/NIST 1.9 to 6.6 (Vintage) and 1.1 to 3.8 (New) over dK 5 to 20.
- Step-size convergence of the default-case life: observed order 0.98, Richardson limit 25,347.2 cycles.
- Tests of the design curve, including a hand value and an independent integral of the default-case life (193 -> 196).
- `run_all.py`: full chain and all figures from one command, with a `--quick` smoke run

### Removed
- `assets/surrogate_model.pkl`: unused, and no longer loadable with the required scikit-learn
- NACE TM0316 from the metadata: no part of this package implements it

## [1.0.1] - 2026-05-13

### Changed
- chore(release): prep v1.0.1 — Zenodo metadata, DOI badge, How to Cite
- chore(meta): add CI matrix, Dependabot, and Integrity Code Series cross-links

[1.0.1]: https://github.com/felipearocha/integrity-code-series-week7-h2-lferw/releases/tag/v1.0.1

## [1.0.0] - 2026-03-31

### Other
- Week 7: Hydrogen conversion of aging LF-ERW pipeline
- Initial commit

[1.0.0]: https://github.com/felipearocha/integrity-code-series-week7-h2-lferw/releases/tag/v1.0.0
