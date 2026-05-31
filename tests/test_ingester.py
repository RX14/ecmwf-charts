"""Integration tests for the ingester.

Uses a real Store (SQLite on tmp_path) with a mocked Source.
Tests the full chain: submit job → worker calls source.download → scan → register.
"""

import shutil
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest

from ecmwf_charts.ingester import DownloadJob, Ingester
from ecmwf_charts.source import RemoteFile
from ecmwf_charts.store import MemberType, Run, Store

FIXTURES = Path(__file__).parent / "fixtures"

# Default expected_params sets covering what each fixture provides.
_AIFS_FIXTURE_PARAMS = {"2t", "2d"}
_AROME_FIXTURE_PARAMS = {"sp", "cape"}  # CAPE_INS in the GRIB → cape via alias


def _outputs(stored_mts, params, steps=(0,)):
    """Build an ``expected_outputs`` manifest (the frozenset of
    (target_mt, param, step) slots) for ``_convert_to_om``, the way the
    source + product layer would. Inline so each test states its stored
    member-types, params, and steps explicitly -- mirrors
    ``forecast_outputs`` in source.py."""
    return frozenset((mt, p, s) for mt in stored_mts for p in params for s in steps)


def make_run(store, model="aifs", hour=12):
    return store.create_run(model, datetime(2026, 4, 10, hour))


def make_file(step=24, member_type="cf", expected_params=None, analysis=False):
    url = f"http://fake/{member_type}_{step:03d}.grib2"
    params = (frozenset(expected_params) if expected_params is not None
              else _AIFS_FIXTURE_PARAMS)
    # Forecast slots are stored under the file's own mt (these helpers
    # never use "ef" — the cf/pf split is exercised in TestConvertToOm).
    eo = frozenset((member_type, p, step) for p in params)
    if analysis:
        eo |= frozenset(("an", p, step) for p in params)
    return RemoteFile(
        url=url,
        relative_path=f"{member_type}_{step:03d}.grib2",
        member_type=member_type,
        dedup_key=url,
        expected_params=params,  # default matches the AIFS fixtures
        expected_outputs=eo,
    )


def fake_source(side_effect=None, params=None):
    """Return a MagicMock source whose download copies the fixture named
    after the file's ``relative_path``. Tests using ``make_job(step=N)``
    get the matching ``{mt}_{N:03d}.grib2`` fixture for free — the
    ingester then reads step from those messages, so the step the test
    claims and the step the data carries always agree. If a test
    references a step with no fixture, this raises FileNotFoundError —
    a signal to add the fixture rather than fall back to a wrong one.

    params declares what shortNames the converted OM should retain; defaults
    to the AIFS fixture's contents so the filter passes them through.
    """
    def default_download(file, target):
        shutil.copy(FIXTURES / file.relative_path, target)

    source = MagicMock()
    source.download.side_effect = side_effect or default_download
    source.params = params if params is not None else list(_AIFS_FIXTURE_PARAMS)
    # Default storage policy matches make_job's default member_type ("cf").
    # Tests that pass a different member_type (or exercise the ef-split)
    # should override source.stored_member_types accordingly.
    source.stored_member_types = ["cf"]
    return source


def make_job(run, step=24, member_type="cf", source=None, analysis=False):
    """Build a DownloadJob. ``step`` selects the fixture
    ``{member_type}_{step:03d}.grib2`` whose messages carry that step,
    so the ingester's per-message-step routing lands the OM at the
    expected step. When ``analysis=True``, the file's expected_outputs
    gains ("an", param, step) slots so the ingester copies the converted
    OMs into the analysis dir."""
    if source is None:
        source = fake_source()
    return DownloadJob(
        run=run,
        file=make_file(step, member_type, analysis=analysis),
        source=source,
    )


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "test.db", tmp_path / "gribs")
    yield s
    s.close()


@pytest.fixture
def ingester(store):
    ing = Ingester(store, max_workers=2)
    ing.start()
    yield ing
    ing.stop()


def _drain(ingester):
    """Wait for all queued jobs to finish."""
    ingester._queue.join()


class TestConvertToOm:
    """Unit tests for _convert_to_om: GRIB → OM file conversion."""

    def test_produces_one_om_per_param(self, tmp_path):
        from ecmwf_charts.ingester import _convert_to_om
        result = _convert_to_om(FIXTURES / "cf_000.grib2", tmp_path, "cf", expected_outputs=_outputs(["cf"], _AIFS_FIXTURE_PARAMS))["cf"]
        params = sorted(p for p, _, _ in result)
        assert params == ["2d", "2t"]
        assert all(path.exists() for _, _, path in result)

    def test_om_file_naming(self, tmp_path):
        from ecmwf_charts.ingester import _convert_to_om
        result = _convert_to_om(FIXTURES / "pf_006.grib2", tmp_path, "pf", expected_outputs=_outputs(["pf"], _AIFS_FIXTURE_PARAMS, [6]))["pf"]
        paths = {p: path.name for p, _, path in result}
        assert paths["2t"] == "2t_006_pf.om"
        assert paths["2d"] == "2d_006_pf.om"

    def test_regular_grid_produces_3d_array(self, tmp_path):
        """Regular-grid OM files should be [ny, nx, n_members]."""
        from ecmwf_charts.ingester import _convert_to_om
        from omfiles import OmFileReader
        result = _convert_to_om(FIXTURES / "pf_000.grib2", tmp_path, "pf", expected_outputs=_outputs(["pf"], _AIFS_FIXTURE_PARAMS))["pf"]
        om_path = next(path for p, _, path in result if p == "2t")
        reader = OmFileReader(str(om_path))
        data = reader.get_child_by_name("data")
        # PF fixture: 3 members → n_members = 3 (0-indexed)
        assert data.shape == (721, 1440, 3)
        reader.close()

    def test_om_metadata_written(self, tmp_path):
        """OM files should contain grid ID and display unit as scalars."""
        from ecmwf_charts.ingester import _convert_to_om
        from omfiles import OmFileReader
        result = _convert_to_om(FIXTURES / "cf_000.grib2", tmp_path, "cf", expected_outputs=_outputs(["cf"], _AIFS_FIXTURE_PARAMS))["cf"]
        om_path = next(path for p, _, path in result if p == "2t")
        reader = OmFileReader(str(om_path))
        assert reader.get_child_by_name("grid").read_scalar() == "ecmwf_0.25_180"
        assert reader.get_child_by_name("unit").read_scalar() == "°C"
        reader.close()

    def test_unit_conversion_applied(self, tmp_path):
        """2t values should be in °C (converted from K), not raw Kelvin."""
        from ecmwf_charts.ingester import _convert_to_om
        from omfiles import OmFileReader
        import numpy as np
        result = _convert_to_om(FIXTURES / "cf_000.grib2", tmp_path, "cf", expected_outputs=_outputs(["cf"], _AIFS_FIXTURE_PARAMS))["cf"]
        om_path = next(path for p, _, path in result if p == "2t")
        reader = OmFileReader(str(om_path))
        data = reader.get_child_by_name("data")
        val = float(np.array(data[0:1, 0:1, 0:1]).flatten()[0])
        reader.close()
        assert -50 < val < 60  # °C range, not 200-300 K range

    def test_ingests_all_params_with_known_units(self, tmp_path):
        """All params whose GRIB unit is known get ingested."""
        from ecmwf_charts.ingester import _convert_to_om
        result = _convert_to_om(FIXTURES / "cf_000.grib2", tmp_path, "cf", expected_outputs=_outputs(["cf"], _AIFS_FIXTURE_PARAMS))["cf"]
        params = sorted(p for p, _, _ in result)
        assert params == ["2d", "2t"]

    def test_arome_grid_written_to_om(self, tmp_path):
        """OM files from AROME GRIBs carry the meteofrance_eurw1s100 grid id."""
        from ecmwf_charts.ingester import _convert_to_om
        from omfiles import OmFileReader
        result = _convert_to_om(FIXTURES / "arome_units.grib2", tmp_path, "fc", expected_outputs=_outputs(["fc"], _AROME_FIXTURE_PARAMS))["fc"]
        om_path = next(path for p, _, path in result if p == "sp")
        reader = OmFileReader(str(om_path))
        assert reader.get_child_by_name("grid").read_scalar() == "meteofrance_eurw1s100"
        reader.close()

    def test_skips_unknown_shortname(self, tmp_path):
        """Local-table products (Météo-France SP1/SP2 packages contain many
        params with shortNames eccodes doesn't recognize, reported as
        'unknown') are dropped via the expected_params filter rather than
        failing the whole conversion."""
        from ecmwf_charts.ingester import _convert_to_om
        result = _convert_to_om(FIXTURES / "arome_units.grib2", tmp_path, "fc", expected_outputs=_outputs(["fc"], _AROME_FIXTURE_PARAMS))["fc"]
        params = sorted(p for p, _, _ in result)
        assert params == ["cape", "sp"]

    def test_resolves_wmo_triplet_when_shortname_unknown(self, tmp_path):
        """CMC publishes total precipitation as the WMO triplet (0,1,8)
        which eccodes' bundled tables don't map to a shortName -- it
        comes back as 'unknown'. The ingester's triplet fallback in
        ``_convert_to_om`` recovers the canonical ``tp`` short and uses
        the table's GRIB-units override (kg m**-2) for conversion. The
        third message in the fixture carries a triplet that's NOT in
        the fallback table -- it must be silently skipped, like any
        other unknown."""
        from ecmwf_charts.ingester import _convert_to_om
        from omfiles import OmFileReader
        result = _convert_to_om(
            FIXTURES / "cmc_wmo_triplet.grib2", tmp_path, "fc",
            expected_outputs=_outputs(["fc"], {"tp", "tcc"}, [3]),
        )["fc"]
        params = sorted(p for p, _, _ in result)
        assert params == ["tcc", "tp"]
        # tp's mm conversion (×1 from kg m**-2) preserves the base value
        # range. The fixture wrote base=2.5 with per-cell variation up to
        # a few mm -- well within the OM scale precision (0.1mm).
        tp_path = next(path for p, _, path in result if p == "tp")
        reader = OmFileReader(str(tp_path))
        assert reader.get_child_by_name("unit").read_scalar() == "mm"
        reader.close()
        # tcc keeps its 0-100 range (% identity), no scaling artefact.
        tcc_path = next(path for p, _, path in result if p == "tcc")
        reader = OmFileReader(str(tcc_path))
        assert reader.get_child_by_name("unit").read_scalar() == "%"
        reader.close()

    def test_pa_converted_to_hpa(self, tmp_path):
        """sp (Pa) values should be in hPa (×0.01), not raw Pa."""
        from ecmwf_charts.ingester import _convert_to_om
        from omfiles import OmFileReader
        import numpy as np
        result = _convert_to_om(FIXTURES / "arome_units.grib2", tmp_path, "fc", expected_outputs=_outputs(["fc"], _AROME_FIXTURE_PARAMS))["fc"]
        om_path = next(path for p, _, path in result if p == "sp")
        reader = OmFileReader(str(om_path))
        assert reader.get_child_by_name("unit").read_scalar() == "hPa"
        val = float(np.array(reader.get_child_by_name("data")[0:1, 0:1, 0:1]).flatten()[0])
        reader.close()
        assert 1010 < val < 1015  # hPa range, not ~101325 Pa

    def test_cape_passthrough_jkg(self, tmp_path):
        """MF CAPE (m**2 s**-2) values pass through as J/kg with no conversion;
        the GRIB shortName ``CAPE_INS`` is aliased to the canonical ``cape``
        before storage."""
        from ecmwf_charts.ingester import _convert_to_om
        from omfiles import OmFileReader
        import numpy as np
        result = _convert_to_om(FIXTURES / "arome_units.grib2", tmp_path, "fc", expected_outputs=_outputs(["fc"], _AROME_FIXTURE_PARAMS))["fc"]
        om_path = next(path for p, _, path in result if p == "cape")
        reader = OmFileReader(str(om_path))
        assert reader.get_child_by_name("unit").read_scalar() == "J/kg"
        val = float(np.array(reader.get_child_by_name("data")[0:1, 0:1, 0:1]).flatten()[0])
        reader.close()
        assert 1499 < val < 1501  # passthrough, ~1500 J/kg

    def test_pressure_level_messages_stored_under_at_codes(self, tmp_path):
        """Pressure-level GRIB messages — shortName=t at typeOfLevel=isobaricInhPa,
        various levels — get stored under our canonical ``@``-code form
        (``t@850hPa``, ``r@850hPa``). The ingester reads typeOfLevel and
        level from each message and hands them to Param.from_grib, which
        constructs the canonical code."""
        from ecmwf_charts.ingester import _convert_to_om
        result = _convert_to_om(
            FIXTURES / "cf_pl_t_r_q_850_t_500.grib2", tmp_path, "fc",
            # t@500hPa is in the file but not requested
            expected_outputs=_outputs(["fc"], {"t@850hPa", "r@850hPa"}),
        )["fc"]
        params = sorted(p for p, _, _ in result)
        assert params == ["r@850hPa", "t@850hPa"]

    def test_specific_humidity_kg_per_kg_converted_to_g_per_kg(self, tmp_path):
        """``q`` arrives from GRIB in kg/kg; the ingester converts to the
        display unit g/kg via ×1000. Both the unit scalar and the stored
        cell value must reflect the conversion — predict the expected
        g/kg value from the deterministic fixture base."""
        from ecmwf_charts.ingester import _convert_to_om
        from omfiles import OmFileReader
        from make_fixtures import make_values
        import numpy as np
        result = _convert_to_om(
            FIXTURES / "cf_pl_t_r_q_850_t_500.grib2", tmp_path, "fc",
            expected_outputs=_outputs(["fc"], {"q@850hPa"}),
        )["fc"]
        om_path = next(path for p, _, path in result if p == "q@850hPa")
        reader = OmFileReader(str(om_path))
        assert reader.get_child_by_name("unit").read_scalar() == "g/kg"
        val = float(np.array(reader.get_child_by_name("data")[0:1, 0:1, 0:1]).flatten()[0])
        reader.close()
        expected = make_values(0.008, 0, 0)[0] * 1000.0  # ×1000 conversion
        assert abs(val - expected) < 0.5

    def test_pressure_level_expected_but_missing_returns_what_was_found(self, tmp_path):
        """If expected_params declares an @-code the GRIB file doesn't
        carry, _convert_to_om returns just the params it actually found —
        no error from the ingester itself. The downstream _download
        compares set sizes and warns; that mismatch handling is shared
        with surface params and tested separately."""
        from ecmwf_charts.ingester import _convert_to_om
        result = _convert_to_om(
            FIXTURES / "cf_pl_t_r_q_850_t_500.grib2", tmp_path, "fc",
            # v@850hPa is requested but not in the fixture
            expected_outputs=_outputs(["fc"], {"t@850hPa", "v@850hPa"}),
        )["fc"]
        params = sorted(p for p, _, _ in result)
        assert params == ["t@850hPa"]

    def test_filters_to_expected_params(self, tmp_path):
        """Only GRIB messages whose shortName is in expected_params are
        ingested; the rest are silently dropped. This is the defense that
        lets us safely ingest bulk grib files containing many params we
        don't want (and may use units we don't have conversions for)."""
        from ecmwf_charts.ingester import _convert_to_om
        # cf_000.grib2 contains both 2t and 2d. Restrict to just 2t.
        result = _convert_to_om(
            FIXTURES / "cf_000.grib2", tmp_path, "cf",
            expected_outputs=_outputs(["cf"], {"2t"}),
        )["cf"]
        params = sorted(p for p, _, _ in result)
        assert params == ["2t"]

    def test_multistep_file_emits_one_om_per_param_per_step(self, tmp_path):
        """A bundled GRIB containing the same params at multiple steps
        emits one OM per (param, step) bucket. Step is read from each
        message, not from a function argument — so calling code never
        has to know the step layout of a file ahead of time. Matches the
        shape Météo-France's deterministic ARPEGE step-range packages
        produce.
        """
        from ecmwf_charts.ingester import _convert_to_om
        result = _convert_to_om(
            FIXTURES / "cf_multistep_000H012H.grib2", tmp_path, "cf",
            expected_outputs=_outputs(["cf"], _AIFS_FIXTURE_PARAMS, [0, 6, 12]),
        )["cf"]
        keys = sorted((p, s) for p, s, _ in result)
        assert keys == [
            ("2d", 0), ("2d", 6), ("2d", 12),
            ("2t", 0), ("2t", 6), ("2t", 12),
        ]
        assert all(path.exists() for _, _, path in result)
        # Each OM filename encodes its own step, not a shared step from
        # the caller — so a step-12 message's values land in the step-12
        # OM, not in step-0's slot.
        paths = {(p, s): path.name for p, s, path in result}
        assert paths[("2t", 0)] == "2t_000_cf.om"
        assert paths[("2t", 6)] == "2t_006_cf.om"
        assert paths[("2t", 12)] == "2t_012_cf.om"

    def test_ef_with_pf_only_strips_control_member(self, tmp_path):
        """IFS-style: ``stored_member_types=["pf"]`` keeps only perturbed
        members. Member 0 (the throwaway single-precision control in
        IFS's enfo file) gets routed to the cf bucket internally, then
        dropped by the filter -- the canonical control comes from the
        separate oper/fc stream so keeping the enfo copy would shadow
        the real one."""
        from ecmwf_charts.ingester import _convert_to_om
        from omfiles import OmFileReader
        result = _convert_to_om(
            FIXTURES / "ef_000.grib2", tmp_path, "ef",
            expected_outputs=_outputs(["pf"], _AIFS_FIXTURE_PARAMS),
        )
        assert list(result.keys()) == ["pf"]
        om_path = next(path for p, _, path in result["pf"] if p == "2t")
        assert "_pf.om" in om_path.name
        reader = OmFileReader(str(om_path))
        data = reader.get_child_by_name("data")
        assert data.shape == (721, 1440, 3)  # 4 members - 1 control = 3
        reader.close()

    def test_ef_with_cf_in_stored_writes_both_cf_and_pf(self, tmp_path):
        """CMC GEPS-style: stored_member_types=["cf","pf"] keeps member 0
        as its own cf OM file alongside the pf stack. GEPS's _allmbrs
        file carries the canonical control in member 0, so splitting it
        out lets the chart show the control trace alongside the
        perturbed ensemble."""
        from ecmwf_charts.ingester import _convert_to_om
        from omfiles import OmFileReader
        result = _convert_to_om(
            FIXTURES / "ef_000.grib2", tmp_path, "ef",
            expected_outputs=_outputs(["cf", "pf"], _AIFS_FIXTURE_PARAMS),
        )
        assert sorted(result.keys()) == ["cf", "pf"]
        cf_path = next(path for p, _, path in result["cf"] if p == "2t")
        pf_path = next(path for p, _, path in result["pf"] if p == "2t")
        assert "_cf.om" in cf_path.name
        assert "_pf.om" in pf_path.name
        cf_reader = OmFileReader(str(cf_path))
        cf_data = cf_reader.get_child_by_name("data")
        assert cf_data.shape == (721, 1440, 1)  # single control member
        cf_reader.close()
        pf_reader = OmFileReader(str(pf_path))
        pf_data = pf_reader.get_child_by_name("data")
        assert pf_data.shape == (721, 1440, 3)  # 4 - 1 control = 3
        pf_reader.close()

    def test_ef_with_only_cf_in_stored_writes_just_cf(self, tmp_path):
        """Symmetric: ``stored_member_types=["cf"]`` would persist the
        control alone (synthetic test of the filter -- no real source
        configures this, but it exercises the filter end of the API)."""
        from ecmwf_charts.ingester import _convert_to_om
        result = _convert_to_om(
            FIXTURES / "ef_000.grib2", tmp_path, "ef",
            expected_outputs=_outputs(["cf"], _AIFS_FIXTURE_PARAMS),
        )
        assert list(result.keys()) == ["cf"]


class TestReadGribFields:
    """Unit tests for ``read_grib_fields``: the raw GRIB reader that yields
    one ``Field`` per message. Exercises the same code paths as the
    inner while-loop of ``_convert_to_om`` in isolation so they can
    be tested without the surrounding bucket/write logic."""

    def test_yields_one_field_per_message(self, tmp_path):
        """cf_000.grib2 has 2 params × 1 member = 2 messages → 2 Fields."""
        from ecmwf_charts.ingester import read_grib_fields
        fields = list(read_grib_fields(FIXTURES / "cf_000.grib2", "cf", _AIFS_FIXTURE_PARAMS))
        assert len(fields) == 2

    def test_pressure_level_shortname_rewritten_to_at_code(self, tmp_path):
        """The GRIB shortName for temperature at 850 hPa is plain ``t``, but
        our canonical code is ``t@850hPa``. The reader must route through
        Param.from_grib (which combines shortName + typeOfLevel + level) to
        build the canonical code -- using the shortName directly would yield
        the wrong param identity."""
        from ecmwf_charts.ingester import read_grib_fields
        params = {f.param for f in read_grib_fields(
            FIXTURES / "cf_pl_t_r_q_850_t_500.grib2", "fc",
            {"t@850hPa", "r@850hPa", "q@850hPa", "t@500hPa"},
        )}
        assert "t@850hPa" in params
        assert "t" not in params  # shortName must not leak through

    def test_member_type_set_from_arg(self, tmp_path):
        from ecmwf_charts.ingester import read_grib_fields
        fields = list(read_grib_fields(FIXTURES / "cf_000.grib2", "cf", _AIFS_FIXTURE_PARAMS))
        assert all(f.member_type == "cf" for f in fields)

    def test_member_number_extracted_from_ensemble_file(self, tmp_path):
        """PF fixture has members 1, 2, 3. Each message carries its member
        number in ``number``; read_grib_fields must forward it onto Field."""
        from ecmwf_charts.ingester import read_grib_fields
        members = {f.member for f in read_grib_fields(FIXTURES / "pf_000.grib2", "pf", _AIFS_FIXTURE_PARAMS)}
        assert members == {1, 2, 3}

    def test_non_ensemble_file_defaults_to_member_zero(self, tmp_path):
        """cf_000.grib2 has no ``number`` key; the reader defaults member=0."""
        from ecmwf_charts.ingester import read_grib_fields
        members = {f.member for f in read_grib_fields(FIXTURES / "cf_000.grib2", "cf", _AIFS_FIXTURE_PARAMS)}
        assert members == {0}

    def test_expected_params_filter_applied(self, tmp_path):
        """Messages for params outside expected_params are silently dropped."""
        from ecmwf_charts.ingester import read_grib_fields
        fields = list(read_grib_fields(FIXTURES / "cf_000.grib2", "cf", {"2t"}))
        assert all(f.param == "2t" for f in fields)
        assert len(fields) == 1

    def test_unit_conversion_applied(self, tmp_path):
        """2t values are in °C (offset by -273.15 from Kelvin), not raw K."""
        from ecmwf_charts.ingester import read_grib_fields
        import numpy as np
        fields = list(read_grib_fields(FIXTURES / "cf_000.grib2", "cf", {"2t"}))
        val = float(fields[0].vals.flatten()[0])
        assert -50 < val < 60

    def test_display_unit_and_scale_factor_set(self, tmp_path):
        from ecmwf_charts.ingester import read_grib_fields
        fields = list(read_grib_fields(FIXTURES / "cf_000.grib2", "cf", {"2t"}))
        assert fields[0].display_unit == "°C"
        assert fields[0].scale_factor == 20.0  # 0.05°C quantisation

    def test_grid_id_identifies_ecmwf_quarter_degree(self, tmp_path):
        from ecmwf_charts.ingester import read_grib_fields, GRID_REGISTRY
        fields = list(read_grib_fields(FIXTURES / "cf_000.grib2", "cf", {"2t"}))
        assert fields[0].grid_id in GRID_REGISTRY

    def test_step_read_from_end_step(self, tmp_path):
        """step comes from the GRIB endStep, not from a caller argument."""
        from ecmwf_charts.ingester import read_grib_fields
        fields = list(read_grib_fields(FIXTURES / "cf_024.grib2", "cf", {"2t"}))
        assert fields[0].step == 24

    def test_wmo_triplet_fallback_resolves_unknown_shortname(self, tmp_path):
        """cmc_wmo_triplet.grib2 encodes tp and tcc with WMO triplets that
        eccodes reports as shortName='unknown'. The reader must resolve
        them via resolve_unknown_triplet and yield them as canonical Fields."""
        from ecmwf_charts.ingester import read_grib_fields
        params = {f.param for f in read_grib_fields(FIXTURES / "cmc_wmo_triplet.grib2", "fc", {"tp", "tcc"})}
        assert params == {"tp", "tcc"}

    def test_unknown_wmo_triplet_skipped_silently(self, tmp_path):
        """The third message in cmc_wmo_triplet.grib2 has an unknown triplet
        with no fallback entry. It must be silently dropped."""
        from ecmwf_charts.ingester import read_grib_fields
        # The fixture contains 3 messages: tp, tcc, and one unknown.
        # Requesting all three by declaring a param we don't know how to
        # canonicalise is the nearest we can get to "what does it skip".
        fields = list(read_grib_fields(FIXTURES / "cmc_wmo_triplet.grib2", "fc", {"tp", "tcc"}))
        assert len(fields) == 2  # unknown third message was dropped


class TestConvertNetcdfToOm:
    """``_convert_to_om`` dispatches on the ``.nc`` suffix to the NetCDF
    reader, then runs the identical route → write pipeline as GRIB. A Met
    Office ensemble file (all realizations in one .nc) drives the ef →
    cf/pf split through ``route_fields`` -- no per-member concat path."""

    def test_nc_suffix_dispatches_to_netcdf_reader(self, tmp_path):
        from ecmwf_charts.ingester import _convert_to_om
        from omfiles import OmFileReader
        import numpy as np
        result = _convert_to_om(
            FIXTURES / "mo_det_2t.nc", tmp_path, "fc",
            expected_outputs=_outputs(["fc"], {"2t"}),
        )["fc"]
        assert sorted(p for p, _, _ in result) == ["2t"]
        om_path = next(path for p, _, path in result if p == "2t")
        reader = OmFileReader(str(om_path))
        assert reader.get_child_by_name("grid").read_scalar() == "metoffice_global_10km"
        assert reader.get_child_by_name("unit").read_scalar() == "°C"
        val = float(np.array(reader.get_child_by_name("data")[0:1, 0:1, 0:1]).flatten()[0])
        reader.close()
        assert val == pytest.approx(10.0, abs=0.1)

    def test_nc_ensemble_splits_to_cf_and_pf(self, tmp_path):
        """The MOGREPS-G file carries realizations 0,1,2 in one .nc; member 0
        (control) routes to cf, 1+2 to pf -- the same split as a GRIB ef
        file, but from a single NetCDF with a realization dimension."""
        from ecmwf_charts.ingester import _convert_to_om
        from omfiles import OmFileReader
        result = _convert_to_om(
            FIXTURES / "mo_ens_2t.nc", tmp_path, "ef",
            expected_outputs=_outputs(["cf", "pf"], {"2t"}, [1]),
        )
        assert sorted(result.keys()) == ["cf", "pf"]
        cf_path = next(path for p, _, path in result["cf"] if p == "2t")
        pf_path = next(path for p, _, path in result["pf"] if p == "2t")
        cf_reader = OmFileReader(str(cf_path))
        assert cf_reader.get_child_by_name("data").shape == (960, 1280, 1)
        cf_reader.close()
        pf_reader = OmFileReader(str(pf_path))
        assert pf_reader.get_child_by_name("data").shape == (960, 1280, 2)
        pf_reader.close()


class TestReadNetcdfFields:
    """Unit tests for ``read_netcdf_fields``: the Met Office NetCDF reader.
    Self-describing like ``read_grib_fields`` -- the param identity is
    derived from the file's CF metadata (the data variable's standard_name
    + its height coordinate, and forecast_period_bnds for an accumulation
    window) via ``Param.from_netcdf``, not supplied by the caller. Same
    signature as the GRIB reader: (path, member_type, expected_params).
    A Met Office file holds one diagnostic at one step as a single variable
    over (latitude, longitude) or (realization, latitude, longitude)."""

    def test_deterministic_file_yields_single_field_at_member_zero(self):
        """A file with no realization dimension is one field, member 0."""
        from ecmwf_charts.ingester import read_netcdf_fields
        fields = list(read_netcdf_fields(FIXTURES / "mo_det_2t.nc", "fc", {"2t"}))
        assert len(fields) == 1
        assert fields[0].member == 0

    def test_param_resolved_from_file_metadata(self):
        """air_temperature + height=1.5 self-resolves to 2t -- the caller
        passes only the expected_params filter, never the param identity."""
        from ecmwf_charts.ingester import read_netcdf_fields
        fields = list(read_netcdf_fields(FIXTURES / "mo_det_2t.nc", "fc", {"2t"}))
        assert all(f.param == "2t" for f in fields)

    def test_ensemble_file_yields_one_field_per_realization(self):
        """mo_ens_2t.nc has realizations [0, 1, 2]; the reader yields one
        Field per realization, carrying the realization index as member."""
        from ecmwf_charts.ingester import read_netcdf_fields
        fields = list(read_netcdf_fields(FIXTURES / "mo_ens_2t.nc", "ef", {"2t"}))
        assert {f.member for f in fields} == {0, 1, 2}

    def test_member_type_set_from_arg(self):
        from ecmwf_charts.ingester import read_netcdf_fields
        fields = list(read_netcdf_fields(FIXTURES / "mo_ens_2t.nc", "ef", {"2t"}))
        assert all(f.member_type == "ef" for f in fields)

    def test_step_read_from_forecast_period_seconds(self):
        """step is forecast_period (seconds) // 3600: fp=0 → 0, fp=3600 → 1.
        The caller does not pass the step; it comes from the file."""
        from ecmwf_charts.ingester import read_netcdf_fields
        det = list(read_netcdf_fields(FIXTURES / "mo_det_2t.nc", "fc", {"2t"}))
        ens = list(read_netcdf_fields(FIXTURES / "mo_ens_2t.nc", "ef", {"2t"}))
        assert det[0].step == 0
        assert all(f.step == 1 for f in ens)

    def test_kelvin_converted_to_celsius(self):
        """283.15 K → 10°C via the shared _UNIT_CONVERSIONS table."""
        from ecmwf_charts.ingester import read_netcdf_fields
        fields = list(read_netcdf_fields(FIXTURES / "mo_det_2t.nc", "fc", {"2t"}))
        assert float(fields[0].vals.flatten()[0]) == pytest.approx(10.0, abs=1e-3)

    def test_precip_window_resolves_to_period_code_and_converts_to_mm(self):
        """The accumulation window comes from forecast_period_bnds, not the
        filename: a 1 h window self-resolves to tp~1h, and the lwe thickness
        in metres converts to mm (×1000): 0.0005 m → 0.5 mm, stored raw."""
        from ecmwf_charts.ingester import read_netcdf_fields
        fields = list(read_netcdf_fields(FIXTURES / "mo_det_tp1h.nc", "fc", {"tp~1h"}))
        assert fields[0].param == "tp~1h"
        assert float(fields[0].vals.flatten()[0]) == pytest.approx(0.5, abs=1e-3)

    def test_realization_values_are_distinct(self):
        """Each realization fills value+r, so the per-member arrays must not
        be collapsed: members 0/1/2 read back as 10/11/12 °C."""
        from ecmwf_charts.ingester import read_netcdf_fields
        by_member = {
            f.member: float(f.vals.flatten()[0])
            for f in read_netcdf_fields(FIXTURES / "mo_ens_2t.nc", "ef", {"2t"})
        }
        assert by_member[0] == pytest.approx(10.0, abs=1e-3)
        assert by_member[1] == pytest.approx(11.0, abs=1e-3)
        assert by_member[2] == pytest.approx(12.0, abs=1e-3)

    def test_grid_id_resolves_to_metoffice_10km(self):
        from ecmwf_charts.ingester import read_netcdf_fields
        fields = list(read_netcdf_fields(FIXTURES / "mo_det_2t.nc", "fc", {"2t"}))
        assert fields[0].grid_id == "metoffice_global_10km"

    def test_grid_id_resolves_to_metoffice_20km(self):
        from ecmwf_charts.ingester import read_netcdf_fields
        fields = list(read_netcdf_fields(FIXTURES / "mo_ens_2t.nc", "ef", {"2t"}))
        assert all(f.grid_id == "metoffice_global_20km" for f in fields)

    def test_display_unit_and_scale_factor_set(self):
        from ecmwf_charts.ingester import read_netcdf_fields
        fields = list(read_netcdf_fields(FIXTURES / "mo_det_2t.nc", "fc", {"2t"}))
        assert fields[0].display_unit == "°C"
        assert fields[0].scale_factor == 20.0

    def test_param_outside_expected_is_filtered(self):
        """A file that self-resolves to a param not in expected_params
        yields nothing -- the same expected-params defense as GRIB."""
        from ecmwf_charts.ingester import read_netcdf_fields
        assert list(read_netcdf_fields(FIXTURES / "mo_det_2t.nc", "fc", {"2d"})) == []

    def test_unrecognised_field_is_skipped_not_raised(self, tmp_path):
        """A field whose (standard_name, height) isn't one we ingest -- e.g.
        a pressure-level temperature with no height coordinate -- is skipped
        silently, not raised. This is how Met Office PL files self-skip."""
        from make_fixtures import write_netcdf, _MO_10KM
        from ecmwf_charts.ingester import read_netcdf_fields
        p = tmp_path / "pl_like.nc"
        # air_temperature with no height coord is PL-shaped → unrecognised.
        write_netcdf(p, "air_temperature", "K", 263.15, _MO_10KM, forecast_period=0)
        assert list(read_netcdf_fields(p, "fc", {"2t", "t@850hPa"})) == []

    @pytest.mark.parametrize(
        "var_name,units,height,expect_param,expect_unit,value,expect_val", [
            ("cloud_area_fraction", "1", None, "tcc", "%", 0.75, 75.0),
            ("wind_speed", "m s-1", 10.0, "10si", "m/s", 7.5, 7.5),
            ("wind_from_direction", "degrees", 10.0, "10wdir", "degrees", 240.0, 240.0),
        ])
    def test_self_describes_param_and_converts_cf_units(
        self, tmp_path, var_name, units, height, expect_param, expect_unit,
        value, expect_val,
    ):
        """End-to-end self-describe: the (standard_name, height) pair resolves
        the canonical param and the CF unit spelling (``1``, ``m s-1``,
        ``degrees``) converts through the shared table -- distinct from the
        eccodes ``**`` spellings the GRIB path reports."""
        from make_fixtures import write_netcdf, _MO_10KM
        from ecmwf_charts.ingester import read_netcdf_fields
        p = tmp_path / "x.nc"
        write_netcdf(p, var_name, units, value, _MO_10KM,
                     forecast_period=0, height=height)
        f = next(read_netcdf_fields(p, "fc", {expect_param}))
        assert f.param == expect_param
        assert f.display_unit == expect_unit
        assert float(f.vals.flatten()[0]) == pytest.approx(expect_val, abs=1e-3)

    def test_unknown_unit_raises(self, tmp_path):
        """A recognised param carrying a unit absent from _UNIT_CONVERSIONS
        raises rather than guessing -- new units demand an explicit entry."""
        from make_fixtures import write_netcdf, _MO_10KM
        from ecmwf_charts.ingester import read_netcdf_fields
        p = tmp_path / "bad.nc"
        write_netcdf(p, "air_temperature", "furlongs", 1.0, _MO_10KM,
                     forecast_period=0, height=1.5)
        with pytest.raises(ValueError):
            list(read_netcdf_fields(p, "fc", {"2t"}))


def _make_field(param="2t", step=0, member=0, member_type="fc",
                grid_id="ecmwf_0.25_180", display_unit="°C",
                scale_factor=20.0, shape=(4, 4)):
    import numpy as np
    from ecmwf_charts.ingester import Field
    return Field(
        param=param, step=step, member=member, member_type=member_type,
        vals=np.zeros(shape, dtype=np.float32),
        grid_id=grid_id, display_unit=display_unit, scale_factor=scale_factor,
    )


class TestRouteFields:
    """``route_fields`` preallocates one TargetFile per slot in
    ``expected_outputs``, routes each Field into its slot, and warns on
    unexpected Fields or empty slots."""

    def test_preallocates_from_expected_outputs(self):
        from ecmwf_charts.ingester import Field, TargetFile, route_fields
        expected = frozenset({("fc", "2t", 0), ("fc", "2d", 0)})
        result = route_fields([], "fc", expected)
        assert set(result) == {("fc", "2t", 0), ("fc", "2d", 0)}

    def test_routes_fc_field_into_slot(self):
        from ecmwf_charts.ingester import TargetFile, route_fields
        expected = frozenset({("fc", "2t", 0)})
        fields = [_make_field(param="2t", step=0, member_type="fc")]
        result = route_fields(fields, "fc", expected)
        assert 0 in result[("fc", "2t", 0)].members

    def test_ef_member_0_routes_to_cf_slot(self):
        from ecmwf_charts.ingester import route_fields
        expected = frozenset({("cf", "2t", 0), ("pf", "2t", 0)})
        fields = [
            _make_field(param="2t", step=0, member=0, member_type="ef"),
            _make_field(param="2t", step=0, member=1, member_type="ef"),
            _make_field(param="2t", step=0, member=2, member_type="ef"),
        ]
        result = route_fields(fields, "ef", expected)
        assert 0 in result[("cf", "2t", 0)].members
        assert 1 in result[("pf", "2t", 0)].members
        assert 2 in result[("pf", "2t", 0)].members

    def test_field_routing_to_unstored_mt_is_dropped_silently(self, caplog):
        """A Field whose slot isn't in expected_outputs is dropped without
        a warning — it's a deliberate member-type drop (IFS ef control
        routes to a cf slot we don't keep). Genuinely-unexpected params
        never reach route_fields (read_grib_fields filters upstream), so
        there's nothing to warn about here."""
        import logging
        from ecmwf_charts.ingester import route_fields
        expected = frozenset({("pf", "2t", 0)})  # ef control → cf slot, not kept
        fields = [
            _make_field(param="2t", step=0, member=0, member_type="ef"),
            _make_field(param="2t", step=0, member=1, member_type="ef"),
        ]
        with caplog.at_level(logging.WARNING, logger="ecmwf_charts.ingester"):
            result = route_fields(fields, "ef", expected)
        assert ("cf", "2t", 0) not in result  # control dropped
        assert set(result[("pf", "2t", 0)].members) == {1}  # only perturbed kept
        assert not any("unexpected" in r.getMessage().lower() for r in caplog.records)

    def test_empty_slot_warns_after_routing(self, caplog):
        """A preallocated slot that receives no Fields must warn at the
        end of routing -- this surfaces missing data (e.g. a GEPS file
        missing its control member)."""
        import logging
        from ecmwf_charts.ingester import route_fields
        expected = frozenset({("cf", "2t", 0), ("pf", "2t", 0)})
        # Only pf members arrive; cf slot stays empty
        fields = [_make_field(param="2t", step=0, member=1, member_type="ef")]
        with caplog.at_level(logging.WARNING, logger="ecmwf_charts.ingester"):
            result = route_fields(fields, "ef", expected)
        assert result[("cf", "2t", 0)].members == {}
        assert any("empty" in r.getMessage().lower() or "missing" in r.getMessage().lower()
                   for r in caplog.records)

    def test_grid_id_set_from_first_field_in_slot(self):
        """TargetFile.grid_id is populated from the first Field routed
        into that slot."""
        from ecmwf_charts.ingester import route_fields
        expected = frozenset({("fc", "2t", 0)})
        fields = [_make_field(param="2t", step=0, member_type="fc",
                              grid_id="ecmwf_0.25_180")]
        result = route_fields(fields, "fc", expected)
        assert result[("fc", "2t", 0)].grid_id == "ecmwf_0.25_180"


class TestGribVerification:
    """End-to-end (read + route) check that ``_convert_to_om`` warns when an
    expected output slot ends up empty. Every (target_mt, param, step) in
    ``expected_outputs`` should be filled by the file's messages; a slot
    with no data surfaces a "Missing data" warning so the operator notices
    (e.g. a GEPS file missing its control, a package short of a param)."""

    def test_no_warning_when_all_slots_filled(self, tmp_path, caplog):
        from ecmwf_charts.ingester import _convert_to_om
        _convert_to_om(
            FIXTURES / "cf_000.grib2", tmp_path, "fc",
            expected_outputs=_outputs(["fc"], _AIFS_FIXTURE_PARAMS),
        )
        assert not any("Missing data" in m for m in caplog.messages)

    def test_no_warning_when_ef_splits_to_cf_and_pf(self, tmp_path, caplog):
        """The ef fixture has members {0,1,2,3}; with cf+pf slots the
        convert fills both (member 0 → cf, rest → pf), so it's silent."""
        from ecmwf_charts.ingester import _convert_to_om
        _convert_to_om(
            FIXTURES / "ef_000.grib2", tmp_path, "ef",
            expected_outputs=_outputs(["cf", "pf"], _AIFS_FIXTURE_PARAMS),
        )
        assert not any("Missing data" in m for m in caplog.messages)

    def test_warns_when_a_slot_is_missing(self, tmp_path, caplog):
        """cf+pf slots expected but the file (pf_000) has only perturbed
        members — no member 0 — so the cf slot stays empty and warns,
        flagging the missing control to the operator."""
        from ecmwf_charts.ingester import _convert_to_om
        _convert_to_om(
            FIXTURES / "pf_000.grib2", tmp_path, "ef",
            expected_outputs=_outputs(["cf", "pf"], _AIFS_FIXTURE_PARAMS),
        )
        assert any("Missing data" in m and "cf" in m for m in caplog.messages)


class TestAccumulatedRateUnit:
    """ARPEGE-family precip components (e.g. ``crr``) carry the WMO
    base-unit label ``kg m**-2 s**-1`` (a rate), but their actual GRIB
    value is the time-integral over the accumulation window in kg/m².
    The ingester must read typeOfStatisticalProcessing=1 and override
    the unit to ``kg m**-2`` so the values land in the OM as mm of
    accumulated precipitation. Otherwise the ingester would fail with
    an "Unknown GRIB unit" error and the precip components would never
    reach the store."""

    def _build_accumulated_crr(self, tmp_path):
        """Synthesise a single GRIB message: shortName=crr, accumulation
        template (PDT 8), typeOfStatProc=1, value 5.0 kg/m² over the
        0..12h window. shortName is set BEFORE switching templates so
        eccodes preserves the discipline/category/number triplet."""
        import eccodes
        import numpy as np
        path = tmp_path / "accum_crr.grib2"
        msgid = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
        eccodes.codes_set(msgid, "shortName", "crr")
        # AROME 0.01° EURW1S100 grid so it's recognised by GRID_REGISTRY.
        eccodes.codes_set(msgid, "Ni", 2801)
        eccodes.codes_set(msgid, "Nj", 1791)
        eccodes.codes_set(msgid, "latitudeOfFirstGridPointInDegrees", 55.4)
        eccodes.codes_set(msgid, "longitudeOfFirstGridPointInDegrees", 348.0)
        eccodes.codes_set(msgid, "latitudeOfLastGridPointInDegrees", 37.5)
        eccodes.codes_set(msgid, "longitudeOfLastGridPointInDegrees", 16.0)
        eccodes.codes_set(msgid, "iDirectionIncrementInDegrees", 0.01)
        eccodes.codes_set(msgid, "jDirectionIncrementInDegrees", 0.01)
        # Accumulation template after shortName so the triplet survives.
        eccodes.codes_set(msgid, "productDefinitionTemplateNumber", 8)
        eccodes.codes_set(msgid, "typeOfStatisticalProcessing", 1)
        eccodes.codes_set(msgid, "indicatorOfUnitForTimeRange", 1)
        eccodes.codes_set(msgid, "lengthOfTimeRange", 12)
        eccodes.codes_set_values(msgid, np.full(2801 * 1791, 5.0, dtype=np.float64))
        with open(path, "wb") as f:
            eccodes.codes_write(msgid, f)
        eccodes.codes_release(msgid)
        return path

    def test_accumulated_kg_per_m2_s_treated_as_mm(self, tmp_path):
        """A value of 5.0 (kg/m² over the accumulation window) should
        land in the OM as 5.0 mm, not be rejected as an unknown unit
        and not be scaled as if it were a rate."""
        from ecmwf_charts.ingester import _convert_to_om
        from omfiles import OmFileReader
        import numpy as np
        grib = self._build_accumulated_crr(tmp_path)
        # 0..12h accumulation window → endStep 12.
        result = _convert_to_om(grib, tmp_path, "fc", expected_outputs=_outputs(["fc"], {"crr"}, [12]))["fc"]
        om_path = next(path for p, _, path in result if p == "crr")
        reader = OmFileReader(str(om_path))
        assert reader.get_child_by_name("unit").read_scalar() == "mm"
        val = float(np.array(reader.get_child_by_name("data")[0:1, 0:1, 0:1]).flatten()[0])
        reader.close()
        assert abs(val - 5.0) < 0.5  # OM scale_factor 10 for mm gives ~0.1 precision


class TestParamVerification:
    """Param mismatch detection in _download."""

    def test_warns_on_param_mismatch(self, store, ingester, caplog):
        """If GRIB doesn't contain what the RemoteFile declared, warn."""
        import shutil
        run = make_run(store)
        # File declares 3 expected params, but cf_000 only has 2t + 2d.
        source = MagicMock()
        source.params = ["2t", "2d", "nonexistent"]
        source.stored_member_types = ["cf"]
        source.download.side_effect = lambda file, target: shutil.copy(FIXTURES / "cf_000.grib2", target)
        file = make_file(step=0, expected_params={"2t", "2d", "nonexistent"})
        ingester.submit(DownloadJob(run=run, file=file, source=source))
        _drain(ingester)
        assert any("Param mismatch" in m for m in caplog.messages)

    def test_no_warning_on_matching_params(self, store, ingester, caplog):
        """No warning when GRIB params match source expectation."""
        run = make_run(store)
        # Default fake_source copies cf_000.grib2 which has 2t, 2d
        source = MagicMock()
        source.params = ["2t", "2d"]
        source.stored_member_types = ["cf"]
        source.download.side_effect = lambda file, target: __import__('shutil').copy(FIXTURES / "cf_000.grib2", target)
        ingester.submit(make_job(run, step=0, source=source))
        _drain(ingester)
        assert not any("Param mismatch" in m for m in caplog.messages)

    def test_per_file_expected_params_overrides_source_params(self, store, ingester, caplog):
        """When RemoteFile.expected_params is set, the warning compares
        got_params against the file's per-file expectation, not the source's
        full param list. Fixes the false-positive that fired for per-param-
        file sources (DWD), which carry only one param per file even though
        the Source declares the full set."""
        run = make_run(store)
        source = MagicMock()
        # Source-level params is the full set (what the source ultimately produces)
        source.params = ["2t", "2d"]
        source.download.side_effect = lambda file, target: shutil.copy(FIXTURES / "cf_000.grib2", target)
        # The file declares only {"2t"} — got_params will also be {"2t"} because
        # the conversion-time filter uses expected_params too.
        file = RemoteFile(
            url="http://fake/cf_000.grib2", relative_path="cf_000.grib2",
            member_type="cf",
            dedup_key="http://fake/cf_000.grib2",
            expected_params=frozenset({"2t"}),
        )
        ingester.submit(DownloadJob(run=run, file=file, source=source))
        _drain(ingester)
        assert not any("Param mismatch" in m for m in caplog.messages)


class TestIdentifyGrid:
    """_identify_grid returns a grid ID for known grids, raises on unknown."""

    def test_known_regular_grid_returns_id(self):
        """The test fixtures use the 0.25° lon0=180 grid."""
        import eccodes
        from ecmwf_charts.ingester import _identify_grid
        with open(FIXTURES / "cf_000.grib2", "rb") as f:
            msgid = eccodes.codes_grib_new_from_file(f)
            try:
                assert _identify_grid(msgid) == "ecmwf_0.25_180"
            finally:
                eccodes.codes_release(msgid)

    def test_south_first_scan_resolves_to_icon_eu_grid(self, tmp_path):
        """ICON-EU's GRIB has scanningMode bit 0x40 (south-first scan) with
        lat0 at the southern edge. _identify_grid must negate dlat before
        comparing against the registry so that the south-first ICON-EU
        layout matches the stored RegularGrid (lat0=29.5, dlat=-0.0625)."""
        import eccodes
        from ecmwf_charts.ingester import _identify_grid
        path = tmp_path / "icon-eu-shaped.grib2"
        msgid = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
        eccodes.codes_set(msgid, "Ni", 1377)
        eccodes.codes_set(msgid, "Nj", 657)
        eccodes.codes_set(msgid, "latitudeOfFirstGridPointInDegrees", 29.5)
        eccodes.codes_set(msgid, "longitudeOfFirstGridPointInDegrees", 336.5)
        eccodes.codes_set(msgid, "latitudeOfLastGridPointInDegrees", 70.5)
        eccodes.codes_set(msgid, "longitudeOfLastGridPointInDegrees", 62.5)
        eccodes.codes_set(msgid, "iDirectionIncrementInDegrees", 0.0625)
        eccodes.codes_set(msgid, "jDirectionIncrementInDegrees", 0.0625)
        eccodes.codes_set(msgid, "scanningMode", 64)
        eccodes.codes_set_values(msgid, [0.0] * (1377 * 657))
        with open(path, "wb") as f:
            eccodes.codes_write(msgid, f)
        eccodes.codes_release(msgid)

        with open(path, "rb") as f:
            msgid = eccodes.codes_grib_new_from_file(f)
            try:
                assert _identify_grid(msgid) == "dwd_icon_eu"
            finally:
                eccodes.codes_release(msgid)

    def test_arpege_eurat01_grid_resolves(self, tmp_path):
        """ARPEGE 0.1° EURAT01: 741x521 north-first regular lat-lon with
        lon0 in 0-360 convention (328.0 = -32.0). _identify_grid must
        recognise this layout as ``arpege_eurat01``."""
        import eccodes
        from ecmwf_charts.ingester import _identify_grid
        path = tmp_path / "arpege-shaped.grib2"
        msgid = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
        eccodes.codes_set(msgid, "Ni", 741)
        eccodes.codes_set(msgid, "Nj", 521)
        eccodes.codes_set(msgid, "latitudeOfFirstGridPointInDegrees", 72.0)
        eccodes.codes_set(msgid, "longitudeOfFirstGridPointInDegrees", 328.0)
        eccodes.codes_set(msgid, "latitudeOfLastGridPointInDegrees", 20.0)
        eccodes.codes_set(msgid, "longitudeOfLastGridPointInDegrees", 42.0)
        eccodes.codes_set(msgid, "iDirectionIncrementInDegrees", 0.1)
        eccodes.codes_set(msgid, "jDirectionIncrementInDegrees", 0.1)
        eccodes.codes_set(msgid, "scanningMode", 0)  # north-first
        eccodes.codes_set_values(msgid, [0.0] * (741 * 521))
        with open(path, "wb") as f:
            eccodes.codes_write(msgid, f)
        eccodes.codes_release(msgid)

        with open(path, "rb") as f:
            msgid = eccodes.codes_grib_new_from_file(f)
            try:
                assert _identify_grid(msgid) == "arpege_eurat01"
            finally:
                eccodes.codes_release(msgid)

    def test_unknown_grid_raises(self, tmp_path):
        """A GRIB with unexpected grid dimensions should raise."""
        import eccodes
        from ecmwf_charts.ingester import _identify_grid
        path = tmp_path / "weird.grib2"
        msgid = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
        eccodes.codes_set(msgid, "Ni", 10)
        eccodes.codes_set(msgid, "Nj", 10)
        eccodes.codes_set_values(msgid, [0.0] * 100)
        with open(path, "wb") as f:
            eccodes.codes_write(msgid, f)
        eccodes.codes_release(msgid)

        with open(path, "rb") as f:
            msgid = eccodes.codes_grib_new_from_file(f)
            try:
                with pytest.raises(ValueError, match="Unknown grid"):
                    _identify_grid(msgid)
            finally:
                eccodes.codes_release(msgid)


class TestConvertEnsembleMember:
    """_convert_ensemble_member: accumulate per-member GRIBs → multi-member OM."""

    def _setup_member_gribs(self, tmp_path, members, param="2t"):
        """Create fake per-member GRIBs by extracting individual members from pf_000.

        Each member GRIB contains one member's messages for all params.
        Returns ``(last_path, file, source)`` -- the source carries the
        ``stored_member_types`` policy that drives the cf/pf split in
        ``_convert_to_om``; tests use ``["pf"]`` because the AIFS-style
        per-member GRIBs already arrive with separate cf/pf at the URL
        layer (the split-on-ingest path lives in CMC, not here).
        """
        import eccodes
        from ecmwf_charts.source import RemoteFile
        src = FIXTURES / "pf_000.grib2"
        paths = []
        for m in members:
            dst = tmp_path / f"pf_{param}_{0:03d}_m{m:02d}.grib2"
            # Extract just this member's messages from the PF fixture
            with open(src, "rb") as fin, open(dst, "wb") as fout:
                while (msgid := eccodes.codes_grib_new_from_file(fin)) is not None:
                    try:
                        msg_member = eccodes.codes_get(msgid, "number")
                        if msg_member == m:
                            eccodes.codes_write(msgid, fout)
                    finally:
                        eccodes.codes_release(msgid)
            paths.append(dst)
        # Return the last member's path and a matching RemoteFile whose
        # expected_outputs names the pf slot for this param at step 0.
        bucket_key = "https://example.com/e/*/s/PT000H00M.grib2"
        file = RemoteFile(
            url=f"https://example.com/e/{members[-1]:02d}/s/PT000H00M.grib2",
            relative_path=f"pf_{param}_{0:03d}_m{members[-1]:02d}.grib2",
            member_type="pf",
            dedup_key=bucket_key,
            member=members[-1],
            n_members=3,
            expected_params=frozenset({param}),
            expected_outputs=frozenset({("pf", param, 0)}),
        )
        return paths[-1], file

    def test_builds_om_from_available_members(self, tmp_path):
        from ecmwf_charts.ingester import _convert_ensemble_member
        from omfiles import OmFileReader
        last_grib, file = self._setup_member_gribs(tmp_path, [1, 2, 3])
        result = _convert_ensemble_member(last_grib, file)["pf"]
        assert len(result) > 0
        om_path = next(p for param, _, p in result if param == "2t")
        reader = OmFileReader(str(om_path))
        data = reader.get_child_by_name("data")
        # 3 member GRIBs → each has 1 member → 3 total
        assert data.shape[-1] == 3
        reader.close()

    def test_partial_set_skips_conversion(self, tmp_path):
        """Only 2 of 3 expected members → no OM written, GRIBs kept."""
        from ecmwf_charts.ingester import _convert_ensemble_member
        last_grib, file = self._setup_member_gribs(tmp_path, [1, 2])
        result = _convert_ensemble_member(last_grib, file)
        assert result == {}
        # No OM file written
        assert list(tmp_path.glob("*.om")) == []
        # Member GRIBs kept for future arrivals
        assert (tmp_path / "pf_2t_000_m01.grib2").exists()
        assert (tmp_path / "pf_2t_000_m02.grib2").exists()

    def test_complete_set_cleans_up_gribs(self, tmp_path):
        """All 3 members present → OM written AND member GRIBs deleted."""
        from ecmwf_charts.ingester import _convert_ensemble_member
        last_grib, file = self._setup_member_gribs(tmp_path, [1, 2, 3])
        _convert_ensemble_member(last_grib, file)
        for m in [1, 2, 3]:
            assert not (tmp_path / f"pf_2t_000_m{m:02d}.grib2").exists()

    def test_glob_only_matches_same_param(self, tmp_path):
        """pf_2t_000_m* must NOT match pf_2d_000_m* files."""
        from ecmwf_charts.ingester import _convert_ensemble_member
        from omfiles import OmFileReader
        # Create members for both 2t and 2d (all 3 members each)
        self._setup_member_gribs(tmp_path, [1, 2, 3], param="2d")
        last_grib, file = self._setup_member_gribs(tmp_path, [1, 2, 3], param="2t")
        result = _convert_ensemble_member(last_grib, file)["pf"]
        om_path = next(p for param, _, p in result if param == "2t")
        reader = OmFileReader(str(om_path))
        data = reader.get_child_by_name("data")
        # Only 2t members (3), not 2d members mixed in
        assert data.shape[-1] == 3
        reader.close()

    def test_om_written_atomically(self, tmp_path):
        """The OM file should exist at the final path, no stale .tmp files."""
        from ecmwf_charts.ingester import _convert_ensemble_member
        last_grib, file = self._setup_member_gribs(tmp_path, [1, 2, 3])
        result = _convert_ensemble_member(last_grib, file)["pf"]
        om_path = next(p for _, _, p in result)
        assert om_path.exists()
        # No tmp files left behind
        tmps = list(tmp_path.glob("*.tmp"))
        assert tmps == []


class TestIngester:
    def test_downloads_and_registers(self, store, ingester):
        run = make_run(store)

        ingester.submit(make_job(run, step=24))
        _drain(ingester)

        # Both params from the fixture should be registered as OM forecasts
        forecasts_2t = store.get_forecasts(run, "2t")
        forecasts_2d = store.get_forecasts(run, "2d")
        assert len(forecasts_2t) == 1
        assert len(forecasts_2d) == 1
        assert forecasts_2t[0].valid_time == "2026-04-11T12:00:00"  # init 12z + 24h
        assert forecasts_2t[0].member_type == MemberType.CF
        assert forecasts_2t[0].file_path.exists()

        # Source GRIB should be deleted after conversion
        grib_target = store.data_dir / "aifs" / "2026-04-10-12z" / "cf_024.grib2"
        assert not grib_target.exists()

    def test_file_path_convention(self, store, ingester):
        run = make_run(store)

        ingester.submit(make_job(run, step=6, member_type="pf"))
        _drain(ingester)

        forecasts = store.get_forecasts(run, "2t")
        run_dir = store.data_dir / "aifs" / "2026-04-10-12z"
        assert forecasts[0].file_path == run_dir / "2t_006_pf.om"

    def test_skips_already_registered_url(self, store, ingester):
        """If the source URL is already registered, the ingester must NOT
        call source.download. Dedup is by URL, not file path."""
        run = make_run(store)

        # Pre-register with the same URL the job will use
        url = "http://fake/cf_024.grib2"
        store.register_forecasts(
            run, "2026-04-11T12:00:00", MemberType.CF, url,
            [("2t", Path("2t_024_cf.om"))],
        )

        source = fake_source()
        ingester.submit(make_job(run, step=24, source=source))
        _drain(ingester)

        source.download.assert_not_called()

    def test_unregistered_url_proceeds_normally(self, store, ingester):
        """Sanity: when the URL isn't registered, the ingester proceeds."""
        run = make_run(store)

        source = fake_source()
        ingester.submit(make_job(run, step=24, source=source))
        _drain(ingester)

        source.download.assert_called_once()
        assert len(store.get_forecasts(run, "2t")) == 1

    def test_source_called_with_correct_target(self, store, ingester):
        run = make_run(store)

        source = fake_source()
        ingester.submit(make_job(run, step=24, source=source))
        _drain(ingester)

        call_args = source.download.call_args
        file_arg, target_arg = call_args.args
        assert file_arg.relative_path == "cf_024.grib2"
        assert file_arg.member_type == "cf"
        expected = store.data_dir / "aifs" / "2026-04-10-12z" / "cf_024.grib2"
        assert target_arg == expected

    def test_multiple_jobs_processed(self, store, ingester):
        run = make_run(store)

        for step in [0, 6, 12]:
            for mt in ["cf", "pf"]:
                ingester.submit(make_job(run, step=step, member_type=mt))
        _drain(ingester)

        # 3 steps × 2 member types = 6 forecast entries per param
        assert len(store.get_forecasts(run, "2t")) == 6

    def test_failure_does_not_crash_worker(self, store, ingester):
        run = make_run(store)

        fail_source = MagicMock()
        fail_source.params = ["2t", "2d"]
        fail_source.download.side_effect = ConnectionError("down")

        with patch("time.sleep"):
            ingester.submit(make_job(run, step=0, source=fail_source))
            _drain(ingester)

        # Nothing registered, but worker survives for next job
        assert store.get_forecasts(run, "2t") == []

        ingester.submit(make_job(run, step=6))
        _drain(ingester)

        assert len(store.get_forecasts(run, "2t")) == 1

    def test_retries_mid_stream_failure(self, store, ingester):
        """Mid-stream errors (ReadError) are retried, not passed to httpx-retries."""
        run = make_run(store)

        call_count = 0
        def fail_then_succeed(file, target):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise httpx.ReadError("peer closed connection")
            shutil.copy(FIXTURES / "cf_024.grib2", target)  # step matches make_job

        source = MagicMock()
        source.params = ["2t", "2d"]
        source.stored_member_types = ["cf"]
        source.download.side_effect = fail_then_succeed

        with patch("time.sleep") as mock_sleep:
            ingester.submit(make_job(run, step=24, source=source))
            _drain(ingester)

        assert call_count == 2
        mock_sleep.assert_called_once_with(60)
        assert len(store.get_forecasts(run, "2t")) == 1

    def test_no_retry_on_connect_error(self, store, ingester):
        """ConnectError (already retried by httpx-retries) is not retried again."""
        run = make_run(store)

        call_count = 0
        def always_fail(file, target):
            nonlocal call_count
            call_count += 1
            raise httpx.ConnectError("connection refused")

        source = MagicMock()
        source.params = ["2t", "2d"]
        source.download.side_effect = always_fail

        ingester.submit(make_job(run, step=0, source=source))
        _drain(ingester)

        assert call_count == 1
        assert store.get_forecasts(run, "2t") == []

    def test_no_retry_on_http_status_error(self, store, ingester):
        """HTTPStatusError in forcelist (already retried by httpx-retries) is not retried again."""
        run = make_run(store)

        call_count = 0
        def always_fail(file, target):
            nonlocal call_count
            call_count += 1
            raise httpx.HTTPStatusError(
                "503", request=httpx.Request("GET", "http://x"), response=httpx.Response(503),
            )

        source = MagicMock()
        source.params = ["2t", "2d"]
        source.download.side_effect = always_fail

        ingester.submit(make_job(run, step=0, source=source))
        _drain(ingester)

        assert call_count == 1
        assert store.get_forecasts(run, "2t") == []

    def test_retries_non_forcelist_http_error(self, store, ingester):
        """404 is not in the transport forcelist, so ingester retries it."""
        run = make_run(store)

        call_count = 0
        def fail_then_succeed(file, target):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise httpx.HTTPStatusError(
                    "404", request=httpx.Request("GET", "http://x"), response=httpx.Response(404),
                )
            shutil.copy(FIXTURES / "cf_024.grib2", target)  # step matches make_job

        source = MagicMock()
        source.params = ["2t", "2d"]
        source.stored_member_types = ["cf"]
        source.download.side_effect = fail_then_succeed

        with patch("time.sleep"):
            ingester.submit(make_job(run, step=24, source=source))
            _drain(ingester)

        assert call_count == 2
        assert len(store.get_forecasts(run, "2t")) == 1

    def test_retry_exhaustion_raises(self, store, ingester):
        """After MAX_RETRIES mid-stream failures, the error propagates."""
        run = make_run(store)

        call_count = 0
        def always_fail(file, target):
            nonlocal call_count
            call_count += 1
            raise httpx.ReadError("peer closed connection")

        source = MagicMock()
        source.params = ["2t", "2d"]
        source.download.side_effect = always_fail

        with patch("time.sleep"):
            ingester.submit(make_job(run, step=0, source=source))
            _drain(ingester)

        assert call_count == ingester.MAX_RETRIES
        assert store.get_forecasts(run, "2t") == []

    def test_overwrites_partial_file_from_crashed_run(self, store, ingester):
        """Simulate a crash: partial .grib2 on disk, no store record.
        Re-submitting the job should overwrite, convert, and register."""
        run = make_run(store)

        target = store.data_dir / "aifs" / "2026-04-10-12z" / "cf_000.grib2"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"partial garbage from a crash")
        assert target.exists()
        assert store.get_forecasts(run, "2t") == []

        ingester.submit(make_job(run, step=0))
        _drain(ingester)

        # GRIB deleted after conversion, OM files exist
        assert not target.exists()
        forecasts = store.get_forecasts(run, "2t")
        assert len(forecasts) == 1
        assert forecasts[0].file_path.exists()

    def test_analysis_flag_copies_to_analysis_dir(self, store, ingester):
        """When analysis=True, OM files are copied to the analysis dir
        and registered under the analysis run."""
        run = make_run(store)

        ingester.submit(make_job(run, step=0, analysis=True))
        _drain(ingester)

        # Forecast row registered as normal
        forecasts = store.get_forecasts(run, "2t")
        assert len(forecasts) == 1

        # Analysis row also registered
        analysis_run = store.analysis_run("aifs")
        analysis_forecasts = store.get_forecasts(analysis_run, "2t")
        assert len(analysis_forecasts) == 1
        assert analysis_forecasts[0].valid_time == "2026-04-10T12:00:00"
        assert analysis_forecasts[0].member_type == MemberType.AN
        assert analysis_forecasts[0].file_path.exists()
        assert "analysis" in str(analysis_forecasts[0].file_path)

    @pytest.mark.asyncio
    async def test_reader_serves_analysis_data_ingested_normally(self, store, ingester):
        """End-to-end: data ingested via the normal analysis path must
        be readable back through ``reader.read``. The model is ``ifs``
        because IFS_SINGLE declares ``analysis=True`` so the reader's
        expected-set covers the step-0 analysis the ingester wrote."""
        from ecmwf_charts.reader import Reader

        run = store.create_run("ifs", datetime(2026, 4, 10, 12))
        ingester.submit(make_job(run, step=0, member_type="fc", analysis=True))
        _drain(ingester)

        analysis_run = store.analysis_run("ifs")
        reader = Reader(store)
        since = datetime(2026, 4, 10, 12)
        result = await reader.read("2t", 52.5, 13.5, [analysis_run], since=since)
        assert len(result.traces) == 1
        assert result.traces[0].valid_times == ["2026-04-10T12:00:00"]

    @pytest.mark.asyncio
    async def test_reader_streams_analysis_data_ingested_normally(self, store, ingester):
        """Same setup as the read test but exercises ``reader.stream``:
        the SSE init must advertise the requested param and the inner
        loop must emit a StepResult for the analysis row."""
        from ecmwf_charts.reader import Reader, StepResult

        run = store.create_run("ifs", datetime(2026, 4, 10, 12))
        ingester.submit(make_job(run, step=0, member_type="fc", analysis=True))
        _drain(ingester)

        analysis_run = store.analysis_run("ifs")
        reader = Reader(store)
        since = datetime(2026, 4, 10, 12)
        stream = await reader.stream(
            ["2t"], 52.5, 13.5, [analysis_run], since=since,
        )
        try:
            assert stream.expected[analysis_run.id].params == ["2t"]
            stream.stop()
            results: list[StepResult] = [sr async for sr in stream.points]
            assert any(sr.param == "2t" for sr in results)
        finally:
            stream.stop()

    def test_ingests_with_real_meteofrance_source(self, store, ingester, mock_office):
        """Ingester must handle a real MeteoFranceAromeSource through the
        full convert pipeline — exercises the source protocol contract that
        `.params` exists for downstream filtering."""
        from ecmwf_charts.meteofrance import MeteoFranceAromeSource

        real_source = MeteoFranceAromeSource(
            office=mock_office(),
            endpoint="arome", subgroup="001", member_type="fc",
            packages={"SP1": ["sp", "cape"]},
        )
        # Stub the network: copy the AROME bulk-grib fixture as the download.
        real_source.download = lambda f, t: shutil.copy(FIXTURES / "arome_units.grib2", t)

        run = store.create_run("arome-france", datetime(2026, 4, 10, 0))
        # Use the real source's files_for_run so the RemoteFile carries the
        # AROME expected_params (not the AIFS default in make_file).
        files = real_source.files_for_run(datetime(2026, 4, 10, 0), [0])
        ingester.submit(DownloadJob(run=run, file=files[0], source=real_source))
        _drain(ingester)

        # Fixture's two known shortNames should land; CAPE_INS is aliased
        # to cape before storage. Everything else gets filtered out by
        # the expected_params defense.
        assert len(store.get_forecasts(run, "sp")) == 1
        assert len(store.get_forecasts(run, "cape")) == 1

    def test_analysis_false_does_not_copy(self, store, ingester):
        """When analysis=False (default), no analysis row is created."""
        run = make_run(store)

        ingester.submit(make_job(run, step=0, analysis=False))
        _drain(ingester)

        analysis_run = store.analysis_run("aifs")
        assert store.get_forecasts(analysis_run, "2t") == []

    def test_analysis_copy_routes_per_an_slot(self, store, ingester):
        """The ingester's analysis copy is driven purely by the file's
        ``"an"`` expected_outputs slots, step by step -- it's agnostic to
        which steps the product layer chose to mark. A step with an "an"
        slot is copied into the analysis dir, one without isn't. Here the
        file declares forecast slots for steps 0/6/12 but "an" slots only
        for 0 and 6, and the ingester copies exactly those two."""
        run = make_run(store)

        def deliver_multistep(file, target):
            shutil.copy(FIXTURES / "cf_multistep_000H012H.grib2", target)

        source = MagicMock()
        source.params = list(_AIFS_FIXTURE_PARAMS)
        source.stored_member_types = ["cf"]
        source.download.side_effect = deliver_multistep

        url = "http://fake/cf_multistep.grib2"
        eo = (_outputs(["cf"], _AIFS_FIXTURE_PARAMS, [0, 6, 12])
              | _outputs(["an"], _AIFS_FIXTURE_PARAMS, [0, 6]))  # step 12 has no "an" slot
        file = RemoteFile(
            url=url, relative_path="cf_multistep_000H012H.grib2",
            member_type="cf", dedup_key=url,
            expected_params=_AIFS_FIXTURE_PARAMS, expected_outputs=eo,
        )
        ingester.submit(DownloadJob(run=run, file=file, source=source))
        _drain(ingester)

        # All three steps register as forecasts.
        forecast_valid_times = sorted(f.valid_time for f in store.get_forecasts(run, "2t"))
        assert forecast_valid_times == [
            "2026-04-10T12:00:00",  # step 0
            "2026-04-10T18:00:00",  # step 6
            "2026-04-11T00:00:00",  # step 12
        ]

        # Only steps 0 and 6 land under analysis; step 12 is excluded.
        analysis_run = store.analysis_run("aifs")
        analysis_valid_times = sorted(
            f.valid_time for f in store.get_forecasts(analysis_run, "2t")
        )
        assert analysis_valid_times == [
            "2026-04-10T12:00:00",
            "2026-04-10T18:00:00",
        ]
