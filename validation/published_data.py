"""
Published hydrogen-assisted fatigue crack growth (HA-FCG) relations used by
validation/compare_ha_fcg.py. Only constants printed in the two sources below.
Units here: dK in MPa*sqrt(m), da/dN in m/cycle, pressure in MPa.

SOURCE A: fits to measured API 5L X52 data (NIST laboratory specimens).
  R. L. Amaro, R. M. White, C. P. Looney, E. S. Drexler, A. J. Slifka (2018),
  "Development of a Model for Hydrogen-Assisted Fatigue Crack Growth of
  Pipeline Steel", J. Pressure Vessel Technol. 140(2), 021403.
  DOI 10.1115/1.4038824.
  https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=919464
  Used: Table 2 (appendix), rows "X52 Vintage" and "X52 New" at 0 and 5.51 MPa,
  R = 0.5, 1 Hz; Eqs. (5), (6), (10)-(12); threshold pressure 0.02 MPa (Eq. 4).
  Units: the caption of Table 3 says m/cycle. That is not consistent with the
  paper's own Table 1, whose English constant 2.1746e-10 (in/cycle, ksi*in^0.5)
  converts to the printed metric 4.0812e-9 only as mm/cycle. Table 2 is read
  here as mm/cycle.
  The paper prints no numeric dK range for these fits.

SOURCE B: pressure-dependent fatigue DESIGN CURVE (an upper bound, not a fit).
  C. San Marchi, J. A. Ronevich, P. Bortot, M. Ortolani, K. Xu, M. Rana (2024),
  "Technical Basis for Fatigue Crack Growth Rules in Gaseous Hydrogen for ASME
  B31.12 Code Case 220 and for Revision of ASME VIII-3 Code Case 2938-1",
  PVP2024-122529, SAND2024-11526C. https://www.osti.gov/servlets/purl/2587558
  Used: Table 2 (all constants, g(P), dKa, dKc). The numbers are taken from
  this paper, not from the text of the Code Case.
  Printed limits: P_H <= 20.7 MPa; K_max < 40 MPa*sqrt(m); tensile strength
  < 915 MPa.

Tested dK range, used to bound the comparison: "predominantly over a K range
from 5 to 25 MPa m^1/2" (J. A. Ronevich, M. Agnani, C. San Marchi, SAND2024-13063J,
https://www.osti.gov/pages/servlets/purl/2455116, section "Results").
"""

R_TEST = 0.5
NIST_P_MPA = 5.51
NIST_FREQ_HZ = 1.0
DK_TESTED = (5.0, 25.0)
KMAX_LIMIT = 40.0
P_LIMIT_MPA = 20.7

# Source A, Table 2: (prefactor [mm/cycle], exponent)
NIST_X52 = {
    "Vintage": {"air": (1.82e-9, 3.3934),
                "transient": (2.52e-14, 8.2592),
                "steady": (4.20e-8, 3.3123)},
    "New": {"air": (1.61e-9, 3.5021),
            "transient": (1.59e-12, 7.1574),
            "steady": (6.80e-8, 3.2774)},
}


def nist_air(dK, steel="Vintage"):
    a, B = NIST_X52[steel]["air"]
    return a * dK ** B * 1e-3


def nist_h2(dK, steel="Vintage"):
    """Total rate in 5.51 MPa H2: air + series combination of the two H terms."""
    c = NIST_X52[steel]
    a3, B3 = c["transient"]
    a4, B4 = c["steady"]
    hydrogen = 1.0 / (1.0 / (a3 * dK ** B3) + 1.0 / (a4 * dK ** B4))
    return nist_air(dK, steel) + hydrogen * 1e-3


def design_curve_transitions(p_H2, R=R_TEST):
    """(dKa, dKc): air to low-dK, and low-dK to high-dK."""
    dKa = (8.6 - 3.0 * R + 7.9 * R**2 - 9.4 * R**3) * p_H2 ** -0.15
    dKc = (21.66 + 10.0 * R - 3.7 * R**2) * p_H2 ** -0.18
    return dKa, dKc


def design_air(dK, R=R_TEST):
    return 3.8e-12 * (2.88 / (2.88 - R)) ** 3.07 * dK ** 3.07


def design_low(dK, p_H2, R=R_TEST):
    g = 0.071 * p_H2 ** 0.51
    return 3.5e-14 * (1 + 0.43 * R) / (1 - R) * dK ** 6.5 * g


def design_high(dK, R=R_TEST):
    return 1.5e-11 * (1 + 2.0 * R) / (1 - R) * dK ** 3.66


def design_curve(dK, p_H2, R=R_TEST):
    dKa, dKc = design_curve_transitions(p_H2, R)
    if dK < dKa:
        return design_air(dK, R)
    if dK < dKc:
        return design_low(dK, p_H2, R)
    return design_high(dK, R)
