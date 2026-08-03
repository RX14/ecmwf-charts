"""Tests for the Met Office source — MetOfficeSource.files_for_run key/URL
generation (the valid-time-stamped NetCDF keys, the flat-vs-hierarchical run
prefixes, and the gap-derived precip windows) and download delegation.

End-to-end NetCDF read → OM conversion is covered in test_ingester.py
(TestReadNetcdfFields / TestConvertNetcdfToOm); here we only exercise the
source's file enumeration."""

from datetime import datetime

import boto3
import pytest
from moto import mock_aws

from ecmwf_charts.metoffice import (
    MetOfficeSource,
    _DET_BUCKET,
    _ENS_BUCKET,
    _UK_ENS_BUCKET,
    _det_prefix,
    _ens_prefix,
    _uk_det_prefix,
    _uk_ens_prefix,
    _UM_DET_PARAMS,
    _MOGREPS_G_PARAMS,
    _METOFFICE_PRESSURE_PARAMS,
    UKV,
    MOGREPS_UK,
)


def det_source(mock_office, params=None):
    return MetOfficeSource(
        mock_office(), _DET_BUCKET, _det_prefix, "fc",
        params if params is not None else _UM_DET_PARAMS,
    )


def ens_source(mock_office, params=None, param_steps=None):
    return MetOfficeSource(
        mock_office(), _ENS_BUCKET, _ens_prefix, "ef",
        params if params is not None else _MOGREPS_G_PARAMS,
        param_steps=param_steps,
    )


def files_by_relpath(files):
    return {f.relative_path: f for f in files}


class TestStoredMemberTypes:
    def test_fc_passes_through(self, mock_office):
        assert det_source(mock_office).stored_member_types == ["fc"]

    def test_ef_splits_to_cf_and_pf(self, mock_office):
        # MOGREPS-G's 18 realizations split control (0) → cf, rest → pf,
        # so the source advertises both buckets, like CMC GEPS.
        assert ens_source(mock_office).stored_member_types == ["cf", "pf"]


class TestInstantaneousFiles:
    def test_key_uses_valid_time_stamp_and_padded_step(self, mock_office):
        """Filename stamp is the valid time (init+step), step zero-padded to
        4 digits: 2t at step 24 of a 00Z run is stamped the next day 0000Z."""
        src = det_source(mock_office, params=["2t"])
        files = src.files_for_run(datetime(2026, 5, 28, 0), [24])
        assert files[0].url == (
            "https://met-office-atmospheric-model-data.s3.eu-west-2.amazonaws.com/"
            "global-deterministic-10km/20260528T0000Z/"
            "20260529T0000Z-PT0024H00M-temperature_at_screen_level.nc"
        )

    def test_step_zero_stamp_equals_init(self, mock_office):
        src = det_source(mock_office, params=["2t"])
        files = src.files_for_run(datetime(2026, 5, 28, 0), [0])
        assert files[0].url.endswith(
            "20260528T0000Z/20260528T0000Z-PT0000H00M-temperature_at_screen_level.nc"
        )

    def test_param_to_mo_name_mapping(self, mock_office):
        src = det_source(mock_office, params=["2t", "2d", "tcc", "10si", "10wdir"])
        files = src.files_for_run(datetime(2026, 5, 28, 0), [0])
        names = sorted(f.url.rsplit("-", 1)[-1] for f in files)
        assert names == sorted([
            "temperature_at_screen_level.nc",
            "temperature_of_dew_point_at_screen_level.nc",
            "cloud_amount_of_total_cloud.nc",
            "wind_speed_at_10m.nc",
            "wind_direction_at_10m.nc",
        ])

    def test_ensemble_prefix_is_date_hierarchical(self, mock_office):
        src = ens_source(mock_office, params=["10si"])
        files = src.files_for_run(datetime(2026, 5, 28, 0), [1])
        assert files[0].url == (
            "https://met-office-global-ensemble-model-data.s3.eu-west-2.amazonaws.com/"
            "global-ensemble/2026/05/28/T0000Z/"
            "20260528T0100Z-PT0001H00M-wind_speed_at_10m.nc"
        )

    def test_relative_path_and_suffix(self, mock_office):
        src = det_source(mock_office, params=["2t"])
        files = src.files_for_run(datetime(2026, 5, 28, 0), [24])
        assert files[0].relative_path == "fc_temperature_at_screen_level_024.nc"
        assert files[0].relative_path.endswith(".nc")  # drives the netcdf reader

    def test_fc_expected_outputs(self, mock_office):
        src = det_source(mock_office, params=["2t"])
        f = src.files_for_run(datetime(2026, 5, 28, 0), [24])[0]
        assert f.expected_params == frozenset({"2t"})
        assert f.expected_outputs == frozenset({("fc", "2t", 24)})

    def test_ef_expected_outputs_split_cf_pf(self, mock_office):
        src = ens_source(mock_office, params=["2t"])
        f = src.files_for_run(datetime(2026, 5, 28, 0), [24])[0]
        assert f.expected_outputs == frozenset({("cf", "2t", 24), ("pf", "2t", 24)})

    def test_pressure_params_skip_unpublished_steps(self, mock_office):
        src = ens_source(
            mock_office,
            params=["cc@500hPa"],
            param_steps={"cc@500hPa": frozenset({54, 57})},
        )
        files = src.files_for_run(datetime(2026, 5, 28, 0), [54, 55, 56, 57])
        assert [f.relative_path for f in files] == [
            "ef_cloud_amount_on_pressure_levels_054.nc",
            "ef_cloud_amount_on_pressure_levels_057.nc",
        ]

    def test_pressure_params_share_two_physical_files(self, mock_office):
        params = ["cc@500hPa", "z@500hPa", "cc@850hPa", "z@850hPa"]
        src = ens_source(mock_office, params=params)
        files = src.files_for_run(datetime(2026, 5, 28, 0), [24])
        by_name = {f.url.rsplit("-", 1)[-1]: f for f in files}
        assert set(by_name) == {
            "cloud_amount_on_pressure_levels.nc",
            "geopotential_height_on_pressure_levels.nc",
        }
        assert by_name["cloud_amount_on_pressure_levels.nc"].expected_params == frozenset({
            "cc@500hPa", "cc@850hPa",
        })
        assert by_name["geopotential_height_on_pressure_levels.nc"].expected_params == frozenset({
            "z@500hPa", "z@850hPa",
        })


    def test_pressure_params_are_advertised_by_both_global_products(self):
        assert set(_METOFFICE_PRESSURE_PARAMS) <= set(_UM_DET_PARAMS)
        assert set(_METOFFICE_PRESSURE_PARAMS) <= set(_MOGREPS_G_PARAMS)

    def test_height_cloud_params_are_not_advertised(self):
        assert not any(param.startswith("cc@") and param.endswith("m") for param in _UM_DET_PARAMS)
        assert not any(param.startswith("cc@") and param.endswith("m") for param in _MOGREPS_G_PARAMS)

    def test_pressure_params_are_all_33_levels_for_both_variables(self):
        assert len(_METOFFICE_PRESSURE_PARAMS) == 66



class TestPrecipWindows:
    """Precip files are gap-derived: at each step S≥1 the window equals the
    gap to the previous step, so hourly steps → tp~1h (PT01H), 3-hourly →
    tp~3h, 6-hourly → tp~6h. No precip at step 0 (nothing accumulated yet)."""

    def test_no_precip_at_step_zero(self, mock_office):
        src = det_source(mock_office, params=["tp~1h", "tp~3h", "tp~6h"])
        files = src.files_for_run(datetime(2026, 5, 28, 0), [0])
        assert files == []

    def test_hourly_gap_gives_1h_window(self, mock_office):
        src = det_source(mock_office, params=["tp~1h", "tp~3h", "tp~6h"])
        files = files_by_relpath(src.files_for_run(datetime(2026, 5, 28, 0), [0, 1, 2]))
        assert set(files) == {
            "fc_precipitation_accumulation-PT01H_001.nc",
            "fc_precipitation_accumulation-PT01H_002.nc",
        }
        f = files["fc_precipitation_accumulation-PT01H_001.nc"]
        assert f.url.endswith("20260528T0100Z-PT0001H00M-precipitation_accumulation-PT01H.nc")
        assert f.expected_outputs == frozenset({("fc", "tp~1h", 1)})

    def test_three_hour_gap_gives_3h_window(self, mock_office):
        src = det_source(mock_office, params=["tp~1h", "tp~3h", "tp~6h"])
        files = files_by_relpath(src.files_for_run(datetime(2026, 5, 28, 0), [54, 57]))
        assert "fc_precipitation_accumulation-PT03H_057.nc" in files
        f = files["fc_precipitation_accumulation-PT03H_057.nc"]
        assert f.url.endswith("-PT0057H00M-precipitation_accumulation-PT03H.nc")
        assert f.expected_outputs == frozenset({("fc", "tp~3h", 57)})

    def test_six_hour_gap_gives_6h_window(self, mock_office):
        src = det_source(mock_office, params=["tp~1h", "tp~3h", "tp~6h"])
        files = files_by_relpath(src.files_for_run(datetime(2026, 5, 28, 0), [144, 150]))
        assert "fc_precipitation_accumulation-PT06H_150.nc" in files
        f = files["fc_precipitation_accumulation-PT06H_150.nc"]
        assert f.url.endswith("-PT0150H00M-precipitation_accumulation-PT06H.nc")

    def test_ensemble_precip_splits_cf_pf(self, mock_office):
        src = ens_source(mock_office, params=["tp~1h"])
        f = files_by_relpath(src.files_for_run(datetime(2026, 5, 28, 0), [0, 1]))["ef_precipitation_accumulation-PT01H_001.nc"]
        assert f.expected_outputs == frozenset({("cf", "tp~1h", 1), ("pf", "tp~1h", 1)})


class TestUKPrefixes:
    """The UK products reuse MetOfficeSource with new run-dir prefixes: UKV is
    a flat run dir in the shared atmospheric bucket, MOGREPS-UK is
    date-hierarchical in the UK ensemble bucket. These exercise the prefix
    formatting code via the keys it composes."""

    def test_ukv_key_is_flat_run_dir_in_atmospheric_bucket(self, mock_office):
        src = MetOfficeSource(mock_office(), _DET_BUCKET, _uk_det_prefix, "fc", ["2t"])
        f = src.files_for_run(datetime(2026, 7, 7, 3), [0])[0]
        assert f.url == (
            "https://met-office-atmospheric-model-data.s3.eu-west-2.amazonaws.com/"
            "uk-deterministic-2km/20260707T0300Z/"
            "20260707T0300Z-PT0000H00M-temperature_at_screen_level.nc"
        )

    def test_mogreps_uk_key_is_date_hierarchical_in_uk_ensemble_bucket(self, mock_office):
        src = MetOfficeSource(mock_office(), _UK_ENS_BUCKET, _uk_ens_prefix, "ef", ["2t"])
        f = src.files_for_run(datetime(2026, 7, 7, 0), [1])[0]
        assert f.url == (
            "https://met-office-uk-ensemble-model-data.s3.eu-west-2.amazonaws.com/"
            "uk-ensemble/2026/07/07/T0000Z/"
            "20260707T0100Z-PT0001H00M-temperature_at_screen_level.nc"
        )


class TestUKRadiationAsymmetry:
    """Verified against the live buckets: MOGREPS-UK publishes net shortwave so
    it can feed the MRT/UTCI recipe; UKV does not, so — like the global
    deterministic — it must never enumerate a radiation file (which would
    404). Asserted behaviourally through what files_for_run emits, not by
    re-stating the param lists."""

    def test_mogreps_uk_enumerates_surface_radiation(self):
        urls = [f.url for f in MOGREPS_UK.source.files_for_run(datetime(2026, 7, 7, 0), [1])]
        assert any("radiation_flux_in_shortwave_net_at_surface" in u for u in urls)

    def test_mogreps_uk_omits_radiation_at_step0(self):
        # MOGREPS-UK publishes no step-0 radiation snapshot -- the fluxes and
        # skin temperature start at step 1 (verified against the bucket), so
        # enumerating them at step 0 just 404s. The screen fields, which do
        # exist at step 0, must still be enumerated.
        urls = [f.url for f in MOGREPS_UK.source.files_for_run(datetime(2026, 7, 7, 0), [0])]
        assert not any("radiation_flux" in u for u in urls)
        assert not any("temperature_at_surface" in u for u in urls)   # skt
        assert any("temperature_at_screen_level" in u for u in urls)  # 2t still present

    def test_ukv_never_enumerates_radiation(self):
        urls = [f.url for f in UKV.source.files_for_run(datetime(2026, 7, 7, 3), list(range(6)))]
        assert not any("radiation_flux" in u for u in urls)

    def test_ukv_still_enumerates_surface_and_precip(self):
        # The exclusion is radiation-specific: UKV must still fetch the screen
        # fields and the gap-derived hourly precip.
        urls = [f.url for f in UKV.source.files_for_run(datetime(2026, 7, 7, 3), [0, 1])]
        assert any("temperature_at_screen_level" in u for u in urls)
        assert any("precipitation_accumulation-PT01H" in u for u in urls)


class TestControlCycleMembership:
    """MOGREPS-UK is time-lagged: only the 05/11/17/23 UTC cycles carry a
    control member (realization 0 → cf); every other cycle is three perturbed
    members (pf only). The source must expect cf only on the control cycles, so
    the 20/24 non-control runs don't perpetually chase a cf file that never
    publishes. UKV (fc) has no control cycle and is unaffected."""

    def test_control_cycle_expects_cf_and_pf(self):
        for hour in (5, 11, 17, 23):
            assert MOGREPS_UK.source.member_types_for(datetime(2026, 7, 7, hour)) == ["cf", "pf"]

    def test_non_control_cycle_expects_pf_only(self):
        for hour in (0, 6, 12, 18):
            assert MOGREPS_UK.source.member_types_for(datetime(2026, 7, 7, hour)) == ["pf"]

    def test_fc_source_is_cycle_independent(self):
        # UKV has no control_hours, so every cycle expects the same fc bucket.
        assert UKV.source.member_types_for(datetime(2026, 7, 7, 5)) == ["fc"]
        assert UKV.source.member_types_for(datetime(2026, 7, 7, 0)) == ["fc"]

    def test_expected_outputs_include_cf_on_control_cycle(self):
        f = MOGREPS_UK.source.files_for_run(datetime(2026, 7, 7, 5), [1])[0]
        assert ("cf", "2t", 1) in f.expected_outputs
        assert ("pf", "2t", 1) in f.expected_outputs

    def test_expected_outputs_omit_cf_on_non_control_cycle(self):
        f = MOGREPS_UK.source.files_for_run(datetime(2026, 7, 7, 0), [1])[0]
        assert ("cf", "2t", 1) not in f.expected_outputs
        assert ("pf", "2t", 1) in f.expected_outputs


class TestUKCycleHorizons:
    """UKV runs three lengths of cycle (nowcast/short/medium); steps_for must
    dispatch on the run hour so a nowcast cycle forecasts a shorter horizon
    than a medium one. MOGREPS-UK runs one length every cycle."""

    def test_ukv_horizon_grows_nowcast_short_medium(self):
        nowcast = UKV.steps_for(datetime(2026, 7, 7, 1))   # 01Z
        short = UKV.steps_for(datetime(2026, 7, 7, 0))     # 00Z
        medium = UKV.steps_for(datetime(2026, 7, 7, 3))    # 03Z
        assert max(nowcast) < max(short) < max(medium)

    def test_mogreps_uk_horizon_is_cycle_independent(self):
        assert MOGREPS_UK.steps_for(datetime(2026, 7, 7, 1)) == \
            MOGREPS_UK.steps_for(datetime(2026, 7, 7, 3))


class TestDownload:
    def test_download_streams_s3_object_to_target(self, mock_office, tmp_path):
        """download streams the whole S3 object (anonymous, via the shared
        _s3_full_file) to the target. Exercised against moto with the object
        put at the exact key files_for_run computes."""
        import json
        with mock_aws():
            c = boto3.client("s3", region_name="eu-west-2")
            c.create_bucket(
                Bucket=_DET_BUCKET,
                CreateBucketConfiguration={"LocationConstraint": "eu-west-2"},
            )
            c.put_bucket_policy(Bucket=_DET_BUCKET, Policy=json.dumps({
                "Version": "2012-10-17",
                "Statement": [{
                    "Effect": "Allow", "Principal": "*",
                    "Action": "s3:GetObject",
                    "Resource": f"arn:aws:s3:::{_DET_BUCKET}/*",
                }],
            }))
            src = MetOfficeSource(mock_office(), _DET_BUCKET, _det_prefix, "fc", ["2t"])
            f = src.files_for_run(datetime(2026, 5, 28, 0), [0])[0]
            key = f.url.split(".amazonaws.com/", 1)[1]
            c.put_object(Bucket=_DET_BUCKET, Key=key, Body=b"netcdf-bytes")
            target = tmp_path / "out.nc"
            src.download(f, target)
            assert target.read_bytes() == b"netcdf-bytes"
