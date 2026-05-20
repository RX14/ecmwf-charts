"""Canonical param identity.

Two flavours of param code coexist:

* **Flat WMO IDs** (``2t``, ``10u``, ``tp``, ``tcwv``, ...): the WMO
  shortName already bakes level + leveltype into a single atomic name.
  These pass through unchanged.
* **Pressure-level codes** (``t@850hPa``, ``r@850hPa``, ...): generic
  WMO shorts like ``t`` / ``r`` / ``d`` / ``u`` / ``v`` are level-agnostic
  in the WMO table, so we combine them with a level + unit suffix via
  the ``@`` separator. Presence of ``@`` is the discriminator the parser
  uses to switch shapes.

``Param.from_grib`` constructs a Param from raw GRIB metadata, applying
provider-specific shortName aliasing (``CLCT → tcc``, ``CAPE_INS → cape``)
and validating that the result is in our known-param set.
``Param.from_code`` is the inverse: parse a canonical string back to a
Param. Together they're the only public surface of this module.
"""

import re
from dataclasses import dataclass


_UNIT_TO_LEVELTYPE = {
    "hPa": "isobaricInhPa",
}

# Generic WMO shortNames we ingest at pressure levels. Value is the
# display unit; the leveltype is always ``isobaricInhPa`` for these and
# the level varies per message.
_PRESSURE_PARAMS = {
    "t": "°C", "dpt": "°C", "thw": "°C",
    "r": "%", "q": "g/kg",
    "u": "m/s", "v": "m/s", "ws": "m/s",
    "gh": "m",
}

# Flat WMO param IDs (no ``@``): each is its own atomic identity with
# leveltype + level baked into the definition. Some decompose as
# ``{level}{short}`` (``2t``, ``10u``) but not all (``tcwv``, ``tp``), so
# an explicit table keeps the convention honest.
_FLAT_PARAMS = {
    "2t":        ("heightAboveGround",  2, "°C"),
    "2d":        ("heightAboveGround",  2, "°C"),
    "2r":        ("heightAboveGround",  2, "%"),
    "skt":       ("surface",            0, "°C"),
    "10u":       ("heightAboveGround", 10, "m/s"),
    "10v":       ("heightAboveGround", 10, "m/s"),
    "10si":      ("heightAboveGround", 10, "m/s"),
    "max_10efg": ("heightAboveGround", 10, "m/s"),
    "max_10nfg": ("heightAboveGround", 10, "m/s"),
    "sp":        ("surface",            0, "hPa"),
    "tp":        ("surface",            0, "mm"),
    "tirf":      ("surface",            0, "mm"),
    "tsnowp":    ("surface",            0, "mm"),
    "tgrp":      ("surface",            0, "mm"),
    "crr":       ("surface",            0, "mm"),
    "lsrr":      ("surface",            0, "mm"),
    "csfwe":     ("surface",            0, "mm"),
    "lsfwe":     ("surface",            0, "mm"),
    "tcc":       ("entireAtmosphere",   0, "%"),
    "lcc":       ("entireAtmosphere",   0, "%"),
    "mcc":       ("entireAtmosphere",   0, "%"),
    "hcc":       ("entireAtmosphere",   0, "%"),
    "tcwv":      ("entireAtmosphere",   0, "mm"),
    "tcw":       ("entireAtmosphere",   0, "mm"),
    "cape":      ("entireAtmosphere",   0, "J/kg"),
}

# Provider-specific GRIB shortNames mapped to canonical WMO names.
# eccodes reports DWD's CLCT as-is rather than translating to tcc; the
# MeteoFrance local-table CAPE entry uses CAPE_INS rather than the WMO
# cape. Applied at GRIB-read time inside ``Param.from_grib``.
_SHORTNAME_ALIASES = {
    "CLCT":     "tcc",
    "CAPE_INS": "cape",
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
    (0, 1, 8): ("tp", "kg m**-2"),
    (0, 6, 1): ("tcc", "%"),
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


@dataclass(frozen=True)
class Param:
    wmo_short: str           # WMO shortName, post provider-alias normalization
    leveltype: str           # canonical GRIB typeOfLevel
    level: int               # canonical level value
    display_unit: str        # our display unit (°C, mm, m/s, %, hPa, J/kg, m)

    @property
    def code(self) -> str:
        """Canonical string identifier. Flat WMO IDs return ``wmo_short``
        unchanged (``2t``, ``tcwv``); pressure-level params build the
        ``{wmo_short}@{level}hPa`` form."""
        if self.leveltype == "isobaricInhPa":
            return f"{self.wmo_short}@{self.level}hPa"
        return self.wmo_short

    @classmethod
    def from_grib(cls, short: str, leveltype: str, level: int) -> "Param":
        """Construct from raw GRIB metadata. Applies provider-specific
        shortName aliasing; for flat WMO IDs the GRIB-reported leveltype
        and level are ignored in favour of the canonical table values
        (the WMO shortName already determines them). Raises ValueError
        if the resulting short isn't one we recognize."""
        short = _SHORTNAME_ALIASES.get(short, short)
        if short in _FLAT_PARAMS:
            lt, lvl, unit = _FLAT_PARAMS[short]
            return cls(wmo_short=short, leveltype=lt, level=lvl, display_unit=unit)
        if short in _PRESSURE_PARAMS and leveltype == "isobaricInhPa":
            return cls(
                wmo_short=short, leveltype=leveltype, level=level,
                display_unit=_PRESSURE_PARAMS[short],
            )
        raise ValueError(
            f"unrecognized param: short={short!r} leveltype={leveltype!r} level={level}"
        )

    @classmethod
    def from_code(cls, code: str) -> "Param":
        """Parse a canonical string identifier back to a Param. Handles
        flat WMO IDs (``2t``, ``tcwv``, ...) and pressure-level ``@``-codes
        (``t@850hPa``, ``r@850hPa``, ...). Raises ValueError on any code
        that doesn't match a known param — exception type matches
        ``from_grib`` so callers see one shape for invalid input."""
        if "@" in code:
            short, levelpart = code.split("@", 1)
            if short not in _PRESSURE_PARAMS:
                raise ValueError(f"unknown pressure-level short: {short!r}")
            m = _LEVELPART_RE.match(levelpart)
            if m is None or m.group(2) not in _UNIT_TO_LEVELTYPE:
                raise ValueError(f"malformed level suffix: {levelpart!r}")
            return cls(
                wmo_short=short,
                leveltype=_UNIT_TO_LEVELTYPE[m.group(2)],
                level=int(m.group(1)),
                display_unit=_PRESSURE_PARAMS[short],
            )
        if code not in _FLAT_PARAMS:
            raise ValueError(f"unknown param code: {code!r}")
        leveltype, level, unit = _FLAT_PARAMS[code]
        return cls(wmo_short=code, leveltype=leveltype, level=level, display_unit=unit)
