"""Canonical param identity.

Two flavours of param code coexist:

* **Flat WMO IDs** (``2t``, ``10u``, ``tp``, ...): the WMO
  shortName already bakes level + leveltype into a single atomic name.
  These pass through unchanged.
* **Pressure-level codes** (``t@850hPa``, ...): a generic WMO short like
  ``t`` is level-agnostic in the WMO table, so we combine it with a level
  + unit suffix via the ``@`` separator. Presence of ``@`` is the
  discriminator the parser uses to switch shapes.

``Param.from_grib`` constructs a Param from raw GRIB metadata, applying
provider-specific shortName aliasing (``CLCT → tcc``, ``CAPE_INS → cape``),
routing time-accumulated radiation fluxes to their distinct ``_acc`` codes,
and validating that the result is in our known-param set.
``Param.from_code`` is the inverse: parse a canonical string back to a
Param. Together they're the only public surface of this module.
"""

import re
from dataclasses import dataclass


_UNIT_TO_LEVELTYPE = {
    "hPa": "isobaricInhPa",
    "m": "heightAboveGround",
}

_LEVELTYPE_TO_UNIT = {value: key for key, value in _UNIT_TO_LEVELTYPE.items()}

# Generic WMO shortNames we ingest at pressure levels. Value is the
# display unit; the leveltype is always ``isobaricInhPa`` for these and
# the level varies per message.
_PRESSURE_PARAMS = {
    "t": "°C",
    "cc": "%",
    "z": "m",
}

# Generic WMO shortNames that may be qualified by a geometric height.
# The source advertises the levels it actually publishes; Param only validates
# the qualifier syntax, just as it does for arbitrary pressure levels.
_HEIGHT_PARAMS = {
    "cc": "%",
}

_LEVEL_PARAMS = {**_PRESSURE_PARAMS, **_HEIGHT_PARAMS}

# Flat WMO param IDs (no ``@``): each is its own atomic identity with
# leveltype + level baked into the definition. Some decompose as
# ``{level}{short}`` (``2t``, ``10u``) but not all (``tp``, ``tcc``), so
# an explicit table keeps the convention honest.
_FLAT_PARAMS = {
    "2t":        ("heightAboveGround",  2, "°C"),
    "2d":        ("heightAboveGround",  2, "°C"),
    "2r":        ("heightAboveGround",  2, "%"),
    "skt":       ("surface",            0, "°C"),
    "10u":       ("heightAboveGround", 10, "m/s"),
    "10v":       ("heightAboveGround", 10, "m/s"),
    "10si":      ("heightAboveGround", 10, "m/s"),
    "10wdir":    ("heightAboveGround", 10, "degrees"),
    "tp":        ("surface",            0, "mm"),

    "cp":        ("surface",            0, "mm"),   # accumulated convective precipitation
    "arain":     ("surface",            0, "mm"),   # accumulated liquid precipitation
    "lsp":       ("surface",            0, "mm"),   # accumulated large-scale precipitation
    "sfwe":      ("surface",            0, "mm"),   # accumulated snowfall water equivalent
    "lsr":       ("surface",            0, "mm"),   # accumulated large-scale rain
    "cr":        ("surface",            0, "mm"),   # accumulated convective rain
    "lsfwe":     ("surface",            0, "mm"),   # accumulated large-scale snowfall water equivalent
    "csfwe":     ("surface",            0, "mm"),   # accumulated convective snowfall water equivalent
    "gp":        ("surface",            0, "mm"),   # accumulated graupel
    "hailwe":    ("surface",            0, "mm"),   # accumulated hail water equivalent
    "fp":        ("surface",            0, "mm"),   # accumulated freezing rain water equivalent
    "ip":        ("surface",            0, "mm"),   # accumulated ice pellets water equivalent
    "sf":        ("surface",            0, "cm"),   # accumulated snowfall depth
    # Snowpack state on the ground (WMO SNOD/SDWE/SDEN).
    "sd":        ("surface",            0, "cm"),   # snowpack depth
    "sdwe":      ("surface",            0, "mm"),   # snowpack water equivalent
    "sden":      ("surface",            0, "kg/m³"), # snowpack density
    # ptype codes (WMO code table 4.201): 0 none, 1 rain, 3 freezing rain,
    # 5 snow, 6 wet snow, 7 rain/snow mixture, 8 ice pellets, 12 freezing
    # drizzle.
    "ptype":     ("surface",            0, ""),

    # Step-mean rate of each accumulation. The instantaneous form is <code>rate.
    "avg_tprate":      ("surface",       0, "mm/h"),
    "avg_lsprate":     ("surface",       0, "mm/h"),
    "avg_cprate":      ("surface",       0, "mm/h"),
    "avg_arainrate":   ("surface",       0, "mm/h"),
    "avg_sfwerate":    ("surface",       0, "mm/h"),
    "avg_lsrrate":     ("surface",       0, "mm/h"),
    "avg_crrate":      ("surface",       0, "mm/h"),
    "avg_lsfwerate":   ("surface",       0, "mm/h"),
    "avg_csfwerate":   ("surface",       0, "mm/h"),
    "avg_gprate":      ("surface",       0, "mm/h"),
    "avg_hailwerate":  ("surface",       0, "mm/h"),
    "avg_fprate":      ("surface",       0, "mm/h"),
    "avg_iprate":      ("surface",       0, "mm/h"),
    "avg_sfrate":      ("surface",       0, "cm/h"),

    "tcc":       ("entireAtmosphere",   0, "%"),
    # ICON-ART cloud cover by layer (DWD shortNames CLCL/CLCM/CLCH).
    # Layer tops in hPa: low <800, mid 400–800, high >400.
    "lcc":       ("isobaricLayer",    800, "%"),
    "mcc":       ("isobaricLayer",    400, "%"),
    "hcc":       ("isobaricLayer",      0, "%"),
    "heatx":     ("heightAboveGround",  2, "°C"),
    "utci_shade": ("heightAboveGround", 2, "°C"),
    # Surface radiation fluxes feeding the mean-radiant-temperature recipe:
    # global-horizontal / net / longwave-down / direct-beam shortwave, and net
    # longwave (native for centres that publish it, reconstructed elsewhere).
    "ssrd":      ("surface",            0, "W/m²"),
    "ssr":       ("surface",            0, "W/m²"),
    "strd":      ("surface",            0, "W/m²"),
    "fdir":      ("surface",            0, "W/m²"),
    "str":       ("surface",            0, "W/m²"),
    # Accumulated-energy forms (J/m², since-init) of the radiation fluxes above,
    # as ECMWF GRIB publishes them. Kept as distinct codes so the bare names
    # stay the instantaneous/mean W/m² flux; a deaccumulation recipe converts
    # *_acc -> flux. Never surfaced to the client (like cossza).
    "ssrd_acc":  ("surface",            0, "J/m²"),
    "ssr_acc":   ("surface",            0, "J/m²"),
    "strd_acc":  ("surface",            0, "J/m²"),
    "str_acc":   ("surface",            0, "J/m²"),
    # Solar geometry (dimensionless cosine) and the radiant/comfort indices it
    # feeds. cossza is a derivation intermediate -- never native, never shown --
    # so its unit is nominal; mrt and utci sit at body height with the other
    # thermal indices.
    "cossza":    ("surface",            0, ""),
    # Climatological surface albedo (dimensionless), a derivation intermediate --
    # feeds net shortwave (ssr = ssrd*(1-albedo)) where a model publishes no ssr.
    "albedo":    ("surface",            0, ""),
    "mrt":       ("heightAboveGround",  2, "°C"),
    "utci":      ("heightAboveGround",  2, "°C"),
}

# Met Office NetCDF (CF ``standard_name``, ``height`` coordinate in metres)
# -> WMO short. CF standard names are coarser than GRIB shortNames
# (``air_temperature`` is screen temperature *or* pressure-level
# temperature), so the height coordinate disambiguates: 1.5 m = screen,
# 10 m = 10-metre diagnostics. ``None`` keys the column quantities with no
# height coordinate (total cloud, precipitation accumulation). The short
# then resolves through ``_FLAT_PARAMS`` for canonical leveltype/level/unit,
# exactly as a flat WMO ID from GRIB does.
#
# Pressure-level files are intentionally absent: their data var has no
# height coordinate, so (``air_temperature``, None) misses the table and
# ``from_netcdf`` raises -- the reader skips the file. That's how Met
# Office PL self-skips without a dedicated guard (the all-levels PL files
# are hundreds of MB; we don't ingest them). Adding PL later is a new
# branch keyed on the ``pressure`` coordinate, not an entry here.
_NETCDF_SURFACE_TO_SHORT: dict[tuple[str, float | None], str] = {
    ("air_temperature", 1.5):                        "2t",
    ("dew_point_temperature", 1.5):                  "2d",
    ("wind_speed", 10.0):                            "10si",
    ("wind_from_direction", 10.0):                   "10wdir",
    ("cloud_area_fraction", None):                   "tcc",
    ("lwe_thickness_of_precipitation_amount", None): "tp",
    # Surface radiation + radiative skin temp (no height coordinate). MOGREPS-G
    # only -- the deterministic product omits net shortwave, so it can't serve
    # the MRT recipe and never asks for these.
    ("surface_downwelling_shortwave_flux_in_air", None):        "ssrd",
    ("surface_direct_downwelling_shortwave_flux_in_air", None): "fdir",
    ("net_downward_shortwave_flux_in_air", None):               "ssr",
    ("surface_downwelling_longwave_flux_in_air", None):         "strd",
    ("surface_temperature", None):                              "skt",
}

_NETCDF_LEVEL_TO_SHORT: dict[str, str] = {
    "cloud_volume_fraction_in_atmosphere_layer": "cc",
}

_NETCDF_PRESSURE_TO_SHORT: dict[str, str] = {
    "cloud_volume_fraction_in_atmosphere_layer": "cc",
    "geopotential_height": "z",
}


# Provider and legacy GRIB shortNames mapped to canonical codes.
# eccodes reports DWD's CLCT as-is rather than translating to tcc.
# Applied at GRIB-read time inside ``Param.from_grib``.
_SHORTNAME_ALIASES = {
    "CLCT":     "tcc",
    "CLCL":     "lcc",
    "CLCM":     "mcc",
    "CLCH":     "hcc",
    "sf":       "sfwe",
    "lsrr":     "lsrrate",
    "crr":      "crrate",
    "tgrp":     "gp",
    "HAIL_GSP": "hailwe",
    "sde":     "sd",
    "sd":      "sdwe",
    "rsn":     "sden",
    "tirf":     "arain",
    "tsnowp":   "sfwe",
    "fzrawe":   "fp",
    "acpcp":    "cp",
}

# Codes whose time-accumulated form (GRIB stepType=accum) takes a distinct
# accumulation code: radiation fluxes accumulate into their _acc energy form,
# DWD's rate-named rain cells into their accumulation (lsrrate -> lsr).
# Applied only when the message carries accumulation metadata, so an
# instantaneous rate is not misrouted.
_GRIB_ACCUMULATED_CODES = {
    "ssrd": "ssrd_acc",
    "ssr":  "ssr_acc",
    "strd": "strd_acc",
    "str":  "str_acc",
    "lsrrate":    "lsr",
    "crrate":     "cr",
    "iprate":     "ip",
}
_CODE_TO_GRIB_SHORT = {
    **{acc: short for short, acc in _GRIB_ACCUMULATED_CODES.items() if acc.endswith("_acc")},
    "sfwe": "sf",
    "sdwe": "sd",
    "sden": "rsn",
}

# WMO GRIB2 (discipline, parameterCategory, parameterNumber) triplets to
# (canonical_short, GRIB_units) used by ``resolve_unknown_triplet`` as a
# fallback when eccodes returns shortName='unknown'. eccodes' bundled
# definitions favour ECMWF's centre-local table; centres that publish
# strict WMO codes (CMC, NCEP, JMA) end up with 'unknown' for entries
# ECMWF never used (notably (0,1,8) total precipitation and (0,6,1)
# total cloud cover -- ECMWF encodes those as their own paramIds 228228
# and 164). Triplet identification is the canonical GRIB2 path; this
# table is the bridge for centres that don't share ECMWF's local table.
_WMO_TRIPLET_TO_SHORT: dict[tuple[int, int, int], tuple[str, str]] = {
    (0, 1, 8):   ("tp", "kg m**-2"),
    (0, 1, 221): ("arain", "kg m**-2"),
    (0, 6, 1):   ("tcc", "%"),
}


def resolve_unknown_triplet(
    discipline: int, category: int, parameter: int,
) -> tuple[str, str] | None:
    """When eccodes returns shortName='unknown', look up the WMO triplet
    in ``_WMO_TRIPLET_TO_SHORT`` and return (canonical_short, units).
    Returns None for triplets we don't recognize -- callers should skip
    the message rather than raise."""
    return _WMO_TRIPLET_TO_SHORT.get((discipline, category, parameter))

_LEVELPART_RE = re.compile(r"^(\d+)([a-zA-Z]+)$")
_PERIOD_RE = re.compile(r"^(\d+)h$")


@dataclass(frozen=True)
class Param:
    wmo_short: str           # WMO shortName, post provider-alias normalization
    leveltype: str           # canonical GRIB typeOfLevel
    level: int               # canonical level value
    display_unit: str        # our display unit (°C, mm, m/s, %, hPa, J/kg, m)
    period: int | None = None  # accumulation/statistic window in hours; None = non-windowed

    @property
    def code(self) -> str:
        """Canonical string identifier. Flat WMO IDs return ``wmo_short``
        unchanged (``2t``, ``tcc``); a pressure level appends
        ``@{level}hPa``; a period window appends ``~{N}h`` last
        (``tp~1h``, ``t@850hPa~3h``). Period trails so ``~`` is always
        the final qualifier."""
        s = self.wmo_short
        if self.leveltype == "isobaricInhPa":
            s += f"@{self.level}hPa"
        elif self.leveltype == "heightAboveGround" and self.wmo_short in _HEIGHT_PARAMS:
            s += f"@{self.level}m"
        if self.period is not None:
            s += f"~{self.period}h"
        return s

    @property
    def grib_param(self) -> str:
        """The GRIB shortName this param appears under in a message or .index:
        wmo_short for everything except the accumulated codes, which appear
        under their bare short (ssrd_acc -> ssrd, sfwe -> sf)."""
        return _CODE_TO_GRIB_SHORT.get(self.wmo_short, self.wmo_short)

    @classmethod
    def from_grib(
        cls, short: str, leveltype: str, level: int, *, accumulated: bool = False,
    ) -> "Param":
        """Construct from raw GRIB metadata. Applies provider-specific
        shortName aliasing; for flat WMO IDs the GRIB-reported leveltype
        and level are ignored in favour of the canonical table values
        (the WMO shortName already determines them). ``accumulated`` (the
        caller reads it from the message's typeOfStatisticalProcessing, as
        ``from_netcdf`` reads ``period`` from the file's bounds) routes a
        radiation flux short to its distinct _acc code. Raises ValueError
        if the resulting short isn't one we recognize."""
        short = _SHORTNAME_ALIASES.get(short, short)
        if accumulated:
            short = _GRIB_ACCUMULATED_CODES.get(short, short)
        if short in _FLAT_PARAMS:
            lt, lvl, unit = _FLAT_PARAMS[short]
            return cls(wmo_short=short, leveltype=lt, level=lvl, display_unit=unit)
        if (
            short in _PRESSURE_PARAMS and leveltype == "isobaricInhPa"
        ) or (
            short in _HEIGHT_PARAMS and leveltype == "heightAboveGround"
        ):
            return cls(
                wmo_short=short, leveltype=leveltype, level=level,
                display_unit=_LEVEL_PARAMS[short],
            )
        raise ValueError(
            f"unrecognized param: short={short!r} leveltype={leveltype!r} level={level}"
        )

    @classmethod
    def from_netcdf(
        cls, standard_name: str, *,
        height: float | None = None, pressure: float | None = None,
        period: int | None = None,
    ) -> "Param":
        """Construct from a Met Office NetCDF variable's CF metadata: its
        ``standard_name``, the value of its ``height`` coordinate (metres)
        or ``pressure`` coordinate (pascals), and -- for accumulations -- the
        window in hours. Surface fields resolve through
        ``_NETCDF_SURFACE_TO_SHORT``; height- and pressure-level variables
        resolve through their respective metadata mappings. Pressure values
        are canonicalized to hPa in the resulting code. ``period`` attaches
        the accumulation window (``tp`` -> ``tp~Nh``). Raises ValueError for
        fields we don't ingest."""
        short = _NETCDF_SURFACE_TO_SHORT.get((standard_name, height))
        if short is not None:
            leveltype, level, unit = _FLAT_PARAMS[short]
            return cls(wmo_short=short, leveltype=leveltype, level=level,
                       display_unit=unit, period=period)

        level_short = _NETCDF_LEVEL_TO_SHORT.get(standard_name)
        if level_short is not None and height is not None:
            return cls(
                wmo_short=level_short,
                leveltype="heightAboveGround",
                level=int(height),
                display_unit=_LEVEL_PARAMS[level_short],
                period=period,
            )

        pressure_short = _NETCDF_PRESSURE_TO_SHORT.get(standard_name)
        if pressure_short is not None and pressure is not None:
            return cls(
                wmo_short=pressure_short,
                leveltype="isobaricInhPa",
                level=int(pressure / 100),
                display_unit=_LEVEL_PARAMS[pressure_short],
                period=period,
            )

        raise ValueError(
            f"unrecognized NetCDF field: standard_name={standard_name!r} "
            f"height={height!r}"
        )

    @classmethod
    def from_code(cls, code: str) -> "Param":
        """Parse a canonical string identifier back to a Param. Handles
        flat WMO IDs (``2t``, ``tcc``, ...), pressure-level ``@``-codes
        (``t@850hPa``, ...) and period-qualified ``~``-codes (``tp~1h``,
        ``t@850hPa~3h``). Raises ValueError on any code that doesn't match
        a known param — exception type matches ``from_grib`` so callers
        see one shape for invalid input."""
        # Period (~Nh) trails any level suffix; peel it off first, then
        # parse the base as a flat or @-level code and attach the window.
        period = None
        if "~" in code:
            code, periodpart = code.rsplit("~", 1)
            m = _PERIOD_RE.match(periodpart)
            if m is None:
                raise ValueError(f"malformed period suffix: {periodpart!r}")
            period = int(m.group(1))

        if "@" in code:
            short, levelpart = code.split("@", 1)
            if short not in _LEVEL_PARAMS:
                raise ValueError(f"unknown level-qualified short: {short!r}")
            m = _LEVELPART_RE.match(levelpart)
            if m is None or m.group(2) not in _UNIT_TO_LEVELTYPE:
                raise ValueError(f"malformed level suffix: {levelpart!r}")
            return cls(
                wmo_short=short,
                leveltype=_UNIT_TO_LEVELTYPE[m.group(2)],
                level=int(m.group(1)),
                display_unit=_LEVEL_PARAMS[short],
                period=period,
            )
        if code not in _FLAT_PARAMS:
            raise ValueError(f"unknown param code: {code!r}")
        leveltype, level, unit = _FLAT_PARAMS[code]
        return cls(wmo_short=code, leveltype=leveltype, level=level,
                   display_unit=unit, period=period)
