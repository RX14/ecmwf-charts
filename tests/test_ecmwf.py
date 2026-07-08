"""ECMWF opendata download: the .index byte-range selection.

``_parse_index_lines`` turns requested canonical codes into (offset, length)
byte ranges by matching each param's ``grib_param`` against the index's
shortName. The accumulated radiation codes (``ssrd_acc`` …) must match the
index's *bare* short (``ssrd``) so the deaccumulated-flux chain's inputs can be
byte-range-selected from the ENS file, while pressure levels still match on
(short, levelist)."""
import json

import pytest

from ecmwf_charts.ecmwf import _parse_index_lines


def _index(*entries):
    """Render dicts as an ECMWF .index document (one JSON object per line)."""
    return "\n".join(json.dumps(e) for e in entries)


class TestParseIndexLines:
    def test_accumulated_code_matches_bare_grib_short(self):
        # ssrd_acc is requested but the index publishes it under the bare
        # 'ssrd' -- grib_param bridges the two so the range is selected.
        text = _index(
            {"param": "ssrd", "levtype": "sfc", "_offset": 100, "_length": 50},
            {"param": "2t", "levtype": "sfc", "_offset": 200, "_length": 60},
        )
        assert _parse_index_lines(text, ["ssrd_acc"]) == [(100, 50)]

    def test_selects_only_requested_across_the_radiation_set(self):
        text = _index(
            {"param": "ssrd", "levtype": "sfc", "_offset": 0, "_length": 10},
            {"param": "str", "levtype": "sfc", "_offset": 10, "_length": 11},
            {"param": "strd", "levtype": "sfc", "_offset": 21, "_length": 12},
        )
        # str_acc -> 'str', strd_acc -> 'strd'; ssrd not requested here.
        assert _parse_index_lines(text, ["str_acc", "strd_acc"]) == [(10, 11), (21, 12)]

    def test_flat_code_matches_its_short(self):
        text = _index({"param": "2t", "levtype": "sfc", "_offset": 0, "_length": 10})
        assert _parse_index_lines(text, ["2t"]) == [(0, 10)]

    def test_pressure_level_matches_short_and_level(self):
        text = _index(
            {"param": "t", "levtype": "pl", "levelist": "850", "_offset": 5, "_length": 7},
            {"param": "t", "levtype": "pl", "levelist": "500", "_offset": 12, "_length": 7},
        )
        assert _parse_index_lines(text, ["t@850hPa"]) == [(5, 7)]

    def test_no_match_raises(self):
        text = _index({"param": "2t", "levtype": "sfc", "_offset": 0, "_length": 10})
        with pytest.raises(ValueError):
            _parse_index_lines(text, ["ssrd_acc"])
