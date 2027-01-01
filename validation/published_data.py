"""
NIST fits to measured X52 hydrogen-assisted fatigue crack growth (HA-FCG) data,
used by validation/compare_ha_fcg.py. Only constants printed in the source below.
Units here: dK in MPa*sqrt(m), da/dN in m/cycle, pressure in MPa.

SOURCE: fits to measured API 5L X52 data (NIST laboratory specimens).
  R. L. Amaro, R. M. White, C. P. Looney, E. S. Drexler, A. J. Slifka (2018),
  "Development of a Model for Hydrogen-Assisted Fatigue Crack Growth of
  Pipeline Steel", J. Pressure Vessel Technol. 140, 021403.
  DOI 10.1115/1.4038824.
  https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=919464
  Used: Table 2 (appendix), rows "X52 Vintage" and "X52 New" at 0 and 5.51 MPa,
  R = 0.5, 1 Hz; Eqs. (5), (6), (10)-(12); threshold pressure 0.02 MPa (Eq. 4).
  Units: the caption of Table 3 says m/cycle. That is not consistent with the
  paper's own Table 1, whose English constant 2.1746e-10 (in/cycle, ksi*in^0.5)
  converts to the printed metric 4.0812e-9 only as mm/cycle. Table 2 is read
  here as mm/cycle. Its Figs. 2 and 11 are plotted in mm/cycle and the
  upper bound of Table 1 falls on the curve of Fig. 11 only in that unit.
  The paper prints no numeric dK range for these fits.

The package crack growth law (src/ha_fcg.py) is the design curve of San Marchi
et al. (2024), PVP2024-122529, Table 2; these NIST fits are independent of it.

Tested dK range, used to bound the comparison: "predominantly over a K range
from 5 to 25 MPa m^1/2" (J. A. Ronevich, M. Agnani, C. San Marchi, SAND2024-13063J,
https://www.osti.gov/pages/servlets/purl/2455116, section "Results").
"""

R_TEST = 0.5
NIST_P_MPA = 5.51
NIST_FREQ_HZ = 1.0
DK_TESTED = (5.0, 25.0)
KMAX_LIMIT = 40.0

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
