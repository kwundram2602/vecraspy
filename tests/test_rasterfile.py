"""Tests for vecraspy.rasterfile."""

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.enums import ColorInterp
from rasterio.transform import from_origin

from vecraspy.rasterfile import (
    _codec_options,
    _default_overview_factors,
    add_overviews,
    batch_process,
    compress_raster,
    convert_dtype,
    is_cog,
    raster_info,
    to_cog,
)


def _write_tif(
    path: Path,
    data: np.ndarray,
    *,
    nodata: float | None = None,
    **options,
) -> Path:
    if data.ndim == 2:
        data = data[np.newaxis]
    count, height, width = data.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=count,
        dtype=data.dtype,
        crs=CRS.from_epsg(32632),
        transform=from_origin(0.0, float(height), 1.0, 1.0),
        nodata=nodata,
        **options,
    ) as dst:
        dst.write(data)
    return path


def _read(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read()


@pytest.fixture
def big_float(tmp_path) -> Path:
    rng = np.random.default_rng(0)
    data = rng.uniform(100.0, 500.0, (1024, 1024)).astype(np.float32)
    return _write_tif(tmp_path / "big.tif", data)


# --- _codec_options ---------------------------------------------------------


def test_codec_options_predictor_by_dtype():
    assert _codec_options("deflate", "uint16", 1)["predictor"] == 2
    assert _codec_options("zstd", "float32", 1)["predictor"] == 3
    assert _codec_options("lzw", "float32", 1, cog=True)["predictor"] == "YES"
    assert "predictor" not in _codec_options("lerc", "float32", 1)


def test_codec_options_level_keys():
    assert _codec_options("deflate", "uint8", 1, level=9)["zlevel"] == 9
    assert _codec_options("zstd", "uint8", 1, level=15)["zstd_level"] == 15
    assert _codec_options("zstd", "uint8", 1, level=15, cog=True)["level"] == 15
    assert _codec_options("jpeg", "uint8", 3, quality=80)["jpeg_quality"] == 80
    assert _codec_options("webp", "uint8", 3, quality=80)["webp_level"] == 80
    assert _codec_options("webp", "uint8", 3, quality=80, cog=True)["quality"] == 80


def test_codec_options_invalid_codec():
    with pytest.raises(ValueError, match="invalid compress"):
        _codec_options("rar", "uint8", 1)


def test_codec_options_lossy_requires_uint8():
    with pytest.raises(ValueError, match="uint8"):
        _codec_options("jpeg", "float32", 1)
    with pytest.raises(ValueError, match="bands"):
        _codec_options("webp", "uint8", 1)


def test_codec_options_level_out_of_range():
    with pytest.raises(ValueError, match="level"):
        _codec_options("deflate", "uint8", 1, level=30)
    with pytest.raises(ValueError, match="not supported"):
        _codec_options("lzw", "uint8", 1, level=5)
    with pytest.raises(ValueError, match="quality"):
        _codec_options("deflate", "uint8", 1, quality=50)
    with pytest.raises(ValueError, match="max_z_error"):
        _codec_options("zstd", "float32", 1, max_z_error=0.1)


# --- to_cog / is_cog / raster_info ------------------------------------------


def test_to_cog_creates_valid_cog(tmp_path, big_float):
    out = to_cog(big_float, tmp_path / "cog.tif", compress="zstd")
    assert out == tmp_path / "cog.tif"
    assert is_cog(out)
    info = raster_info(out)
    assert info["compress"] == "zstd"
    assert info["tiled"] is True
    assert info["blocksize"] == (512, 512)
    assert info["overviews"] == [[2]]
    np.testing.assert_array_equal(_read(out), _read(big_float))


def test_to_cog_without_overviews(tmp_path, big_float):
    out = to_cog(big_float, tmp_path / "cog.tif", overviews=False)
    assert is_cog(out)
    assert raster_info(out)["overviews"] == [[]]


def test_to_cog_rejects_bad_options(tmp_path, big_float):
    with pytest.raises(ValueError, match="uint8"):
        to_cog(big_float, tmp_path / "x.tif", compress="jpeg")
    with pytest.raises(ValueError, match="overview_resampling"):
        to_cog(big_float, tmp_path / "x.tif", overview_resampling="max")
    with pytest.raises(ValueError, match="blocksize"):
        to_cog(big_float, tmp_path / "x.tif", blocksize=100)


def test_to_cog_missing_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        to_cog(tmp_path / "ghost.tif", tmp_path / "x.tif")


def test_is_cog_false_for_plain_geotiff(big_float):
    assert is_cog(big_float) is False


def test_raster_info_fields(tmp_path):
    path = _write_tif(
        tmp_path / "a.tif",
        np.ones((2, 32, 64), dtype=np.int16),
        nodata=-1,
        compress="deflate",
        predictor=2,
    )
    info = raster_info(path)
    assert info["driver"] == "GTiff"
    assert (info["width"], info["height"], info["count"]) == (64, 32, 2)
    assert info["dtypes"] == ["int16", "int16"]
    assert info["crs"] == "EPSG:32632"
    assert info["res"] == (1.0, 1.0)
    assert info["nodata"] == -1
    assert info["compress"] == "deflate"
    assert info["predictor"] == 2
    assert info["tiled"] is False
    assert info["scales"] == [1.0, 1.0]
    assert info["offsets"] == [0.0, 0.0]
    assert info["size_bytes"] == path.stat().st_size
    assert info["is_cog"] is False


# --- compress_raster ---------------------------------------------------------


def test_compress_raster_lossless(tmp_path):
    data = np.arange(100 * 120, dtype=np.uint16).reshape(100, 120)
    src = _write_tif(tmp_path / "a.tif", data, nodata=0)
    out = compress_raster(src, tmp_path / "b.tif", "deflate", level=9)
    info = raster_info(out)
    assert info["compress"] == "deflate"
    assert info["tiled"] is True
    assert info["nodata"] == 0
    np.testing.assert_array_equal(_read(out), _read(src))


def test_compress_raster_untiled(tmp_path):
    src = _write_tif(tmp_path / "a.tif", np.ones((64, 64), dtype=np.uint8))
    out = compress_raster(src, tmp_path / "b.tif", "lzw", tiled=False)
    assert raster_info(out)["tiled"] is False


def test_compress_raster_lerc_respects_max_z_error(tmp_path):
    rng = np.random.default_rng(1)
    data = rng.uniform(0.0, 100.0, (64, 64)).astype(np.float32)
    src = _write_tif(tmp_path / "a.tif", data)
    out = compress_raster(src, tmp_path / "b.tif", "lerc_zstd", max_z_error=0.01)
    assert raster_info(out)["compress"] == "lerc_zstd"
    assert np.abs(_read(out) - _read(src)).max() <= 0.01 + 1e-6


def test_compress_raster_keeps_overviews(tmp_path, big_float):
    add_overviews(big_float, factors=[2, 4])
    out = compress_raster(big_float, tmp_path / "b.tif", "zstd")
    assert raster_info(out)["overviews"] == [[2, 4]]


# --- add_overviews -----------------------------------------------------------


def test_default_overview_factors():
    assert _default_overview_factors(1024, 1024) == [2, 4]
    assert _default_overview_factors(5000, 300) == [2, 4, 8, 16, 32]
    assert _default_overview_factors(200, 200) == []


def test_add_overviews_default_factors(big_float):
    out = add_overviews(big_float)
    assert out == big_float
    assert raster_info(big_float)["overviews"] == [[2, 4]]


def test_add_overviews_small_raster_is_noop(tmp_path):
    path = _write_tif(tmp_path / "a.tif", np.ones((16, 16), dtype=np.uint8))
    add_overviews(path)
    assert raster_info(path)["overviews"] == [[]]


def test_add_overviews_warns_on_cog(tmp_path, big_float):
    cog = to_cog(big_float, tmp_path / "cog.tif", overviews=False)
    with pytest.warns(UserWarning, match="COG"):
        add_overviews(cog, factors=[2])


def test_add_overviews_invalid_args(big_float):
    with pytest.raises(ValueError, match="resampling"):
        add_overviews(big_float, resampling="max")
    with pytest.raises(ValueError, match="factors"):
        add_overviews(big_float, factors=[1])


# --- convert_dtype -----------------------------------------------------------


def test_convert_dtype_clip(tmp_path):
    data = np.array([[-10.0, 0.4, 100.6, 300.0]], dtype=np.float32)
    src = _write_tif(tmp_path / "a.tif", data)
    out = convert_dtype(src, tmp_path / "b.tif", "uint8")
    with rasterio.open(out) as ds:
        assert ds.dtypes[0] == "uint8"
        assert ds.nodata is None
        assert ds.scales == (1.0,)
        np.testing.assert_array_equal(ds.read(1), [[0, 0, 101, 255]])


def test_convert_dtype_minmax_writes_scale_offset(tmp_path):
    rng = np.random.default_rng(2)
    data = rng.uniform(100.0, 500.0, (50, 60)).astype(np.float32)
    src = _write_tif(tmp_path / "a.tif", data)
    out = convert_dtype(src, tmp_path / "b.tif", "uint16", scaling="minmax")
    with rasterio.open(out) as ds:
        stored = ds.read(1)
        scale, offset = ds.scales[0], ds.offsets[0]
    assert stored.min() == 0
    assert stored.max() == 65535
    physical = stored * scale + offset
    np.testing.assert_allclose(physical, data, atol=scale)


def test_convert_dtype_minmax_without_scale_offset(tmp_path):
    data = np.linspace(0, 1, 100, dtype=np.float32).reshape(10, 10)
    src = _write_tif(tmp_path / "a.tif", data)
    out = convert_dtype(
        src, tmp_path / "b.tif", "uint8", scaling="minmax", write_scale_offset=False
    )
    with rasterio.open(out) as ds:
        assert ds.scales == (1.0,)
        assert ds.offsets == (0.0,)


def test_convert_dtype_in_range_and_out_range(tmp_path):
    data = np.array([[0.0, 50.0, 100.0, 200.0]], dtype=np.float32)
    src = _write_tif(tmp_path / "a.tif", data)
    out = convert_dtype(
        src,
        tmp_path / "b.tif",
        "uint8",
        scaling="minmax",
        in_range=(0.0, 100.0),
        out_range=(0, 100),
    )
    np.testing.assert_array_equal(_read(out)[0], [[0, 50, 100, 100]])


def test_convert_dtype_accepts_string_ranges(tmp_path):
    # e.g. from a comma-separated text field
    data = np.array([[0.0, 50.0, 100.0]], dtype=np.float32)
    src = _write_tif(tmp_path / "a.tif", data)
    out = convert_dtype(
        src,
        tmp_path / "b.tif",
        "uint8",
        scaling="minmax",
        in_range=["0", "100"],
        out_range=["0", "10"],
    )
    np.testing.assert_array_equal(_read(out)[0], [[0, 5, 10]])
    with pytest.raises(ValueError, match="two numbers"):
        convert_dtype(src, out, "uint8", scaling="minmax", in_range=["0"])


def test_convert_dtype_percentile_clips_outliers(tmp_path):
    data = np.arange(1000, dtype=np.float32).reshape(10, 100)
    data[0, 0] = -1e6
    data[-1, -1] = 1e6
    src = _write_tif(tmp_path / "a.tif", data)
    out = convert_dtype(
        src, tmp_path / "b.tif", "uint8", scaling="percentile", percentiles=(2, 98)
    )
    stored = _read(out)[0]
    assert stored[0, 0] == 0
    assert stored[-1, -1] == 255
    # without outlier clipping the bulk would collapse onto a few values
    assert len(np.unique(stored)) > 200


def test_convert_dtype_reserves_nodata_when_not_representable(tmp_path):
    data = np.array([[-9999.0, 10.0, 20.0]], dtype=np.float32)
    src = _write_tif(tmp_path / "a.tif", data, nodata=-9999.0)
    out = convert_dtype(src, tmp_path / "b.tif", "uint8", scaling="minmax")
    with rasterio.open(out) as ds:
        assert ds.nodata == 0
        np.testing.assert_array_equal(ds.read(1), [[0, 1, 255]])


def test_convert_dtype_keeps_representable_nodata_in_clip_mode(tmp_path):
    data = np.array([[-9999.0, 10.0, 20.0]], dtype=np.float32)
    src = _write_tif(tmp_path / "a.tif", data, nodata=-9999.0)
    out = convert_dtype(src, tmp_path / "b.tif", "int16")
    with rasterio.open(out) as ds:
        assert ds.nodata == -9999
        np.testing.assert_array_equal(ds.read(1), [[-9999, 10, 20]])


def test_convert_dtype_linear_signed_reserves_minimum(tmp_path):
    data = np.array([[-9999.0, 10.0, 20.0]], dtype=np.float32)
    src = _write_tif(tmp_path / "a.tif", data, nodata=-9999.0)
    out = convert_dtype(src, tmp_path / "b.tif", "int16", scaling="minmax")
    with rasterio.open(out) as ds:
        assert ds.nodata == -32768
        np.testing.assert_array_equal(ds.read(1), [[-32768, -32767, 32767]])


def test_convert_dtype_explicit_nodata(tmp_path):
    data = np.array([[-1.0, 10.0, 20.0]], dtype=np.float32)
    src = _write_tif(tmp_path / "a.tif", data, nodata=-1.0)
    out = convert_dtype(src, tmp_path / "b.tif", "uint8", scaling="minmax", nodata=255)
    with rasterio.open(out) as ds:
        assert ds.nodata == 255
        np.testing.assert_array_equal(ds.read(1), [[255, 0, 254]])


def test_convert_dtype_nan_without_nodata_warns(tmp_path):
    data = np.array([[np.nan, 10.0, 20.0]], dtype=np.float32)
    src = _write_tif(tmp_path / "a.tif", data)
    with pytest.warns(UserWarning, match="nodata"):
        out = convert_dtype(src, tmp_path / "b.tif", "uint8", scaling="minmax")
    np.testing.assert_array_equal(_read(out)[0], [[0, 0, 255]])


def test_convert_dtype_float_target_normalises(tmp_path):
    data = np.array([[10.0, 15.0, 20.0]], dtype=np.float64)
    src = _write_tif(tmp_path / "a.tif", data)
    out = convert_dtype(src, tmp_path / "b.tif", "float32", scaling="minmax")
    np.testing.assert_allclose(_read(out)[0], [[0.0, 0.5, 1.0]])


def test_convert_dtype_shared_vs_per_band_range(tmp_path):
    data = np.stack(
        [
            np.array([[0.0, 40.0]], dtype=np.float32),
            np.array([[0.0, 200.0]], dtype=np.float32),
        ]
    )
    src = _write_tif(tmp_path / "a.tif", data)
    shared = convert_dtype(src, tmp_path / "s.tif", "uint8", scaling="minmax")
    per_band = convert_dtype(
        src, tmp_path / "p.tif", "uint8", scaling="minmax", per_band=True
    )
    np.testing.assert_array_equal(_read(shared)[:, 0, 1], [51, 255])
    np.testing.assert_array_equal(_read(per_band)[:, 0, 1], [255, 255])


def test_convert_dtype_keeps_colorinterp(tmp_path):
    data = np.ones((3, 16, 16), dtype=np.uint16)
    src = _write_tif(tmp_path / "a.tif", data, photometric="RGB")
    out = convert_dtype(src, tmp_path / "b.tif", "uint8")
    with rasterio.open(out) as ds:
        assert ds.colorinterp == (ColorInterp.red, ColorInterp.green, ColorInterp.blue)


def test_convert_dtype_to_cog(tmp_path, big_float):
    out = convert_dtype(
        big_float, tmp_path / "b.tif", "uint16", scaling="minmax", cog=True
    )
    assert is_cog(out)
    info = raster_info(out)
    assert info["dtypes"] == ["uint16"]
    assert info["scales"][0] != 1.0
    assert info["overviews"] == [[2]]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["b.tif", "big.tif"]


def test_convert_dtype_invalid_args(tmp_path):
    src = _write_tif(tmp_path / "a.tif", np.ones((4, 4), dtype=np.float32))
    out = tmp_path / "b.tif"
    with pytest.raises(ValueError, match="dtype"):
        convert_dtype(src, out, "int8")
    with pytest.raises(ValueError, match="scaling"):
        convert_dtype(src, out, "uint8", scaling="log")
    with pytest.raises(ValueError, match="percentiles"):
        convert_dtype(src, out, "uint8", scaling="percentile", percentiles=(90, 10))
    with pytest.raises(ValueError, match="in_range"):
        convert_dtype(src, out, "uint8", scaling="minmax", in_range=(5, 5))
    with pytest.raises(ValueError, match="out_range"):
        convert_dtype(src, out, "uint8", scaling="minmax", out_range=(0, 300))
    with pytest.raises(ValueError, match="nodata"):
        convert_dtype(src, out, "uint8", nodata=-1)


def test_convert_dtype_out_range_overlapping_nodata(tmp_path):
    src = _write_tif(
        tmp_path / "a.tif", np.ones((4, 4), dtype=np.float32), nodata=-9999.0
    )
    with pytest.raises(ValueError, match="overlaps"):
        convert_dtype(
            src, tmp_path / "b.tif", "uint8", scaling="minmax", out_range=(0, 255)
        )


# --- batch_process -----------------------------------------------------------


def test_batch_process_directory(tmp_path):
    tiles = tmp_path / "tiles"
    tiles.mkdir()
    for name in ("a", "b"):
        _write_tif(tiles / f"{name}.tif", np.full((8, 8), 300.0, dtype=np.float32))
    out_dir = tmp_path / "out"
    outputs = batch_process(convert_dtype, tiles, out_dir, suffix="_u8", dtype="uint8")
    assert outputs == [out_dir / "a_u8.tif", out_dir / "b_u8.tif"]
    for out in outputs:
        assert raster_info(out)["dtypes"] == ["uint8"]
        assert _read(out).max() == 255


def test_batch_process_skips_existing(tmp_path):
    src = _write_tif(tmp_path / "a.tif", np.ones((8, 8), dtype=np.float32))
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    existing = out_dir / "a.tif"
    existing.write_bytes(b"placeholder")
    outputs = batch_process(to_cog, [src], out_dir)
    assert outputs == [existing]
    assert existing.read_bytes() == b"placeholder"
    batch_process(to_cog, [src], out_dir, overwrite=True)
    assert is_cog(existing)


def test_batch_process_refuses_to_overwrite_input(tmp_path):
    src = _write_tif(tmp_path / "a.tif", np.ones((8, 8), dtype=np.float32))
    with pytest.raises(ValueError, match="input"):
        batch_process(to_cog, [src], tmp_path, overwrite=True)
