"""File-level raster tools: COG, data type, compression, overviews.

Every writer takes an input path and an output path and returns the output
path, so the functions chain and plug into :func:`batch_process`. Compression
codecs are given by name (``"deflate"``, ``"zstd"``, ``"lerc"``, ``"jpeg"`` …);
the matching TIFF predictor is chosen from the data type automatically.
"""

import math
import os
import tempfile
import warnings
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.shutil import copy as _rasterio_copy
from rasterio.windows import Window

from vecraspy.raster import _collect_tif_paths

_PREDICTOR_CODECS: frozenset[str] = frozenset({"deflate", "lzw", "zstd"})
_LERC_CODECS: frozenset[str] = frozenset({"lerc", "lerc_deflate", "lerc_zstd"})
# lossy image codecs: allowed band counts (uint8 only)
_IMAGE_CODECS: dict[str, tuple[int, ...]] = {"jpeg": (1, 3), "webp": (3, 4)}
_VALID_CODECS: frozenset[str] = frozenset(
    {"none", *_PREDICTOR_CODECS, *_LERC_CODECS, *_IMAGE_CODECS}
)
# codec -> (GTiff creation option, valid level range)
_LEVEL_OPTIONS: dict[str, tuple[str, tuple[int, int]]] = {
    "deflate": ("zlevel", (1, 12)),
    "lerc_deflate": ("zlevel", (1, 12)),
    "zstd": ("zstd_level", (1, 22)),
    "lerc_zstd": ("zstd_level", (1, 22)),
}
_QUALITY_OPTIONS: dict[str, str] = {"jpeg": "jpeg_quality", "webp": "webp_level"}

_OVERVIEW_RESAMPLING_NAMES: frozenset[str] = frozenset(
    {
        "nearest",
        "average",
        "bilinear",
        "cubic",
        "cubic_spline",
        "lanczos",
        "mode",
        "rms",
        "gauss",
    }
)

_VALID_DTYPES: tuple[str, ...] = (
    "uint8",
    "uint16",
    "int16",
    "uint32",
    "int32",
    "float32",
    "float64",
)
_VALID_SCALINGS: tuple[str, ...] = ("clip", "minmax", "percentile")

# pixels per band read at once; bounds memory for large rasters
_CHUNK_PIXELS = 2**21
# pixels per band sampled for percentile statistics
_STATS_PIXELS = 4_000_000


def _check_input(path: Path | str) -> Path:
    src_path = Path(path)
    if not src_path.exists():
        raise FileNotFoundError(f"file not found: {src_path}")
    return src_path


def _check_overview_resampling(name: str, param: str) -> None:
    if name not in _OVERVIEW_RESAMPLING_NAMES:
        raise ValueError(
            f"invalid {param} {name!r}; "
            f"valid names: {sorted(_OVERVIEW_RESAMPLING_NAMES)}"
        )


def _check_blocksize(blocksize: int) -> None:
    if blocksize <= 0 or blocksize % 16:
        raise ValueError(
            f"blocksize must be a positive multiple of 16, got {blocksize}"
        )


def _codec_options(
    compress: str,
    dtype: str,
    count: int,
    *,
    level: int | None = None,
    quality: int | None = None,
    max_z_error: float | None = None,
    cog: bool = False,
) -> dict[str, Any]:
    """Build GTiff (or COG) creation options for a compression codec."""
    codec = compress.lower()
    if codec not in _VALID_CODECS:
        raise ValueError(
            f"invalid compress {compress!r}; valid names: {sorted(_VALID_CODECS)}"
        )

    options: dict[str, Any] = {"compress": codec.upper()}

    if codec in _IMAGE_CODECS:
        if dtype != "uint8":
            raise ValueError(f"{codec} compression requires uint8 data, got {dtype}")
        if count not in _IMAGE_CODECS[codec]:
            raise ValueError(
                f"{codec} compression requires {_IMAGE_CODECS[codec]} bands, "
                f"got {count}"
            )

    if codec in _PREDICTOR_CODECS:
        if cog:
            options["predictor"] = "YES"
        else:
            options["predictor"] = 3 if np.issubdtype(dtype, np.floating) else 2

    if level is not None:
        if codec not in _LEVEL_OPTIONS:
            raise ValueError(f"level is not supported for {codec!r} compression")
        key, (lo, hi) = _LEVEL_OPTIONS[codec]
        if not lo <= level <= hi:
            raise ValueError(f"level for {codec} must be in [{lo}, {hi}], got {level}")
        options["level" if cog else key] = level

    if quality is not None:
        if codec not in _QUALITY_OPTIONS:
            raise ValueError(f"quality is only supported for jpeg/webp, got {codec!r}")
        if not 1 <= quality <= 100:
            raise ValueError(f"quality must be in [1, 100], got {quality}")
        options["quality" if cog else _QUALITY_OPTIONS[codec]] = quality

    if max_z_error is not None:
        if codec not in _LERC_CODECS:
            raise ValueError(f"max_z_error is only supported for lerc, got {codec!r}")
        if max_z_error < 0:
            raise ValueError(f"max_z_error must be >= 0, got {max_z_error}")
        options["max_z_error"] = max_z_error

    return options


def to_cog(
    input_path: Path | str,
    output_path: Path | str,
    *,
    compress: str = "deflate",
    level: int | None = None,
    quality: int | None = None,
    max_z_error: float | None = None,
    blocksize: int = 512,
    overview_resampling: str = "average",
    overviews: bool = True,
    bigtiff: str = "IF_SAFER",
) -> Path:
    """Convert any GDAL-readable raster to a Cloud Optimized GeoTIFF.

    Uses GDAL's COG driver: the output is tiled, internal overviews are built
    down to a single tile, and the file layout lets clients fetch tiles and
    overviews with HTTP range requests. Values, nodata, scale/offset and
    metadata are copied unchanged; use :func:`convert_dtype` with ``cog=True``
    to change the data type on the way.

    Args:
        input_path: Path to the source raster.
        output_path: Path for the output COG.
        compress: Codec name: "deflate", "lzw", "zstd", "lerc", "lerc_deflate",
            "lerc_zstd", "jpeg", "webp" or "none". jpeg (1 or 3 bands) and
            webp (3 or 4 bands) are lossy and need uint8 data.
        level: Compression level for deflate (1–12) and zstd (1–22).
        quality: Quality for jpeg/webp (1–100).
        max_z_error: Maximum absolute error per pixel for the lerc codecs;
            0 is lossless.
        blocksize: Tile size in pixels, a multiple of 16.
        overview_resampling: Resampling for the overviews. "average" suits
            continuous data; use "nearest" or "mode" for classes.
        overviews: Build internal overviews when True.
        bigtiff: GDAL BIGTIFF option ("IF_SAFER", "IF_NEEDED", "YES", "NO").

    Returns:
        The resolved output_path as a Path.

    Raises:
        FileNotFoundError: If input_path does not exist.
        ValueError: If a codec option does not fit the codec or data type, or
            if blocksize or overview_resampling are invalid.
    """
    _check_overview_resampling(overview_resampling, "overview_resampling")
    _check_blocksize(blocksize)

    src_path = _check_input(input_path)
    out_path = Path(output_path)

    with rasterio.open(src_path) as src:
        options = _codec_options(
            compress,
            src.dtypes[0],
            src.count,
            level=level,
            quality=quality,
            max_z_error=max_z_error,
            cog=True,
        )

    _rasterio_copy(
        src_path,
        out_path,
        driver="COG",
        blocksize=blocksize,
        overview_resampling=overview_resampling.upper().replace("_", ""),
        overviews="AUTO" if overviews else "NONE",
        bigtiff=bigtiff,
        **options,
    )
    return out_path


def is_cog(path: Path | str) -> bool:
    """Return True if the file has a Cloud Optimized GeoTIFF layout.

    Relies on GDAL's own layout detection (``LAYOUT=COG`` in the
    ``IMAGE_STRUCTURE`` metadata), which checks the COG header written by the
    COG driver and the order of IFDs and tile data.
    """
    with rasterio.open(_check_input(path)) as src:
        return src.tags(ns="IMAGE_STRUCTURE").get("LAYOUT") == "COG"


def raster_info(path: Path | str) -> dict[str, Any]:
    """Summarise a raster file's structure as a plain dict.

    Keys: path, driver, width, height, count, dtypes, crs (EPSG string or WKT),
    res, bounds, nodata, compress, predictor, tiled, blocksize (rows, cols),
    interleave, overviews (factors per band), scales, offsets, size_bytes and
    is_cog.
    """
    src_path = _check_input(path)
    with rasterio.open(src_path) as src:
        structure = src.tags(ns="IMAGE_STRUCTURE")
        predictor = structure.get("PREDICTOR")
        return {
            "path": str(src_path),
            "driver": src.driver,
            "width": src.width,
            "height": src.height,
            "count": src.count,
            "dtypes": list(src.dtypes),
            "crs": src.crs.to_string() if src.crs else None,
            "res": src.res,
            "bounds": tuple(src.bounds),
            "nodata": src.nodata,
            "compress": src.profile.get("compress"),
            "predictor": int(predictor) if predictor else None,
            "tiled": bool(src.profile.get("tiled", False)),
            "blocksize": tuple(src.block_shapes[0]),
            "interleave": src.interleaving.value.lower() if src.interleaving else None,
            "overviews": [src.overviews(i) for i in src.indexes],
            "scales": list(src.scales),
            "offsets": list(src.offsets),
            "size_bytes": src_path.stat().st_size,
            "is_cog": structure.get("LAYOUT") == "COG",
        }


def compress_raster(
    input_path: Path | str,
    output_path: Path | str,
    compress: str = "zstd",
    *,
    level: int | None = None,
    quality: int | None = None,
    max_z_error: float | None = None,
    tiled: bool = True,
    blocksize: int = 512,
) -> Path:
    """Re-compress a raster into a GeoTIFF with another codec.

    Values, nodata, scale/offset, metadata and existing overviews are copied;
    only the encoding changes. The predictor is set from the data type
    (horizontal differencing for integers, floating point for floats).

    Args:
        input_path: Path to the source raster.
        output_path: Path for the output GeoTIFF.
        compress: Codec name, see :func:`to_cog`.
        level: Compression level for deflate (1–12) and zstd (1–22).
        quality: Quality for jpeg/webp (1–100).
        max_z_error: Maximum absolute error per pixel for the lerc codecs.
        tiled: Write tiles instead of strips.
        blocksize: Tile size in pixels when tiled, a multiple of 16.

    Returns:
        The resolved output_path as a Path.

    Raises:
        FileNotFoundError: If input_path does not exist.
        ValueError: If a codec option does not fit the codec or data type, or
            if blocksize is invalid.
    """
    if tiled:
        _check_blocksize(blocksize)

    src_path = _check_input(input_path)
    out_path = Path(output_path)

    with rasterio.open(src_path) as src:
        options = _codec_options(
            compress,
            src.dtypes[0],
            src.count,
            level=level,
            quality=quality,
            max_z_error=max_z_error,
        )
        has_overviews = bool(src.overviews(1))

    if tiled:
        options.update(tiled=True, blockxsize=blocksize, blockysize=blocksize)

    _rasterio_copy(
        src_path,
        out_path,
        driver="GTiff",
        bigtiff="IF_SAFER",
        copy_src_overviews=has_overviews,
        **options,
    )
    return out_path


def _default_overview_factors(width: int, height: int) -> list[int]:
    """Powers of two until the longest side of the coarsest overview is <= 256 px."""
    longest = max(width, height)
    factors = []
    factor = 2
    while longest / (factor // 2) > 256:
        factors.append(factor)
        factor *= 2
    return factors


def add_overviews(
    path: Path | str,
    *,
    factors: list[int] | None = None,
    resampling: str = "average",
) -> Path:
    """Build internal overviews (pyramids) in place.

    Adding overviews to a COG breaks its layout; run :func:`to_cog` again
    instead, which builds the overviews itself.

    Args:
        path: Raster to update.
        factors: Decimation factors, e.g. [2, 4, 8]. Defaults to powers of two
            until the longest side of the coarsest overview is 256 px or less;
            rasters that small already get no overviews.
        resampling: Resampling for the overviews. "average" suits continuous
            data; use "nearest" or "mode" for classes.

    Returns:
        path as a Path.

    Raises:
        FileNotFoundError: If path does not exist.
        ValueError: If resampling is invalid or a factor is below 2.
    """
    _check_overview_resampling(resampling, "resampling")
    if factors is not None and any(f < 2 for f in factors):
        raise ValueError(f"overview factors must be >= 2, got {factors}")

    raster_path = _check_input(path)
    open_options = {}
    if is_cog(raster_path):
        warnings.warn(
            f"adding overviews in place breaks the COG layout of {raster_path}; "
            "run to_cog on the source instead",
            UserWarning,
            stacklevel=2,
        )
        open_options["IGNORE_COG_LAYOUT_BREAK"] = "YES"

    with rasterio.open(raster_path, "r+", **open_options) as dst:
        if factors is None:
            factors = _default_overview_factors(dst.width, dst.height)
        if factors:
            dst.build_overviews(factors, Resampling[resampling])
            dst.update_tags(ns="rio_overview", resampling=resampling)

    return raster_path


def _chunk_windows(width: int, height: int) -> Iterator[Window]:
    """Full-width row windows of about _CHUNK_PIXELS, aligned to 512-px tiles."""
    rows = max(1, _CHUNK_PIXELS // width)
    if rows >= 512:
        rows -= rows % 512
    for row in range(0, height, rows):
        yield Window.from_slices((row, min(row + rows, height)), (0, width))


def _read_valid(src: Any, window: Window | None = None, **kwargs: Any):
    """Read data as float64 plus a validity mask (not nodata, finite)."""
    data = src.read(window=window, **kwargs).astype(np.float64)
    valid = src.read_masks(window=window, **kwargs) > 0
    valid &= np.isfinite(data)
    return data, valid


def _float_pair(value: Any, name: str) -> tuple[float, float]:
    """(lo, hi) as floats; accepts any two-item sequence, e.g. ["0", "100"]."""
    try:
        lo, hi = value
        return float(lo), float(hi)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be two numbers (lo, hi), got {value!r}") from exc


def _representable(value: float, dtype: str) -> bool:
    if math.isnan(value):
        return np.issubdtype(dtype, np.floating)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return value == int(value) and info.min <= value <= info.max
    info = np.finfo(dtype)
    return bool(info.min <= value <= info.max)


def _input_range(
    src: Any, scaling: str, percentiles: tuple[float, float], per_band: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Per-band (lo, hi) of the valid source values."""
    count = src.count
    if scaling == "minmax":
        lo = np.full(count, np.inf)
        hi = np.full(count, -np.inf)
        for window in _chunk_windows(src.width, src.height):
            data, valid = _read_valid(src, window)
            for b in range(count):
                values = data[b][valid[b]]
                if values.size:
                    lo[b] = min(lo[b], values.min())
                    hi[b] = max(hi[b], values.max())
        if not per_band:
            lo[:] = lo.min()
            hi[:] = hi.max()
    else:
        factor = max(1, math.ceil(math.sqrt(src.width * src.height / _STATS_PIXELS)))
        out_shape = (
            count,
            math.ceil(src.height / factor),
            math.ceil(src.width / factor),
        )
        data, valid = _read_valid(src, out_shape=out_shape)
        if per_band:
            bounds = [
                np.percentile(data[b][valid[b]], percentiles)
                if valid[b].any()
                else (np.inf, -np.inf)
                for b in range(count)
            ]
        else:
            all_valid = data[valid]
            pair = (
                np.percentile(all_valid, percentiles)
                if all_valid.size
                else (np.inf, -np.inf)
            )
            bounds = [pair] * count
        lo = np.array([b[0] for b in bounds], dtype=np.float64)
        hi = np.array([b[1] for b in bounds], dtype=np.float64)

    if not np.all(np.isfinite(lo)):
        raise ValueError("raster has no valid pixels to derive a value range from")
    # constant bands: avoid a zero-width input range
    hi = np.where(hi > lo, hi, lo + 1.0)
    return lo, hi


def convert_dtype(
    input_path: Path | str,
    output_path: Path | str,
    dtype: str,
    *,
    scaling: str = "clip",
    in_range: Sequence[float | str] | None = None,
    percentiles: Sequence[float | str] = (2.0, 98.0),
    out_range: Sequence[float | str] | None = None,
    per_band: bool = False,
    nodata: float | None = None,
    write_scale_offset: bool = True,
    compress: str = "deflate",
    level: int | None = None,
    cog: bool = False,
) -> Path:
    """Convert a raster to another data type, optionally rescaling values.

    Scaling modes:

    - ``"clip"``: values are clipped to the target type's range (rounded for
      integer types) and cast. Physical values stay as they are.
    - ``"minmax"``: values are mapped linearly from the exact source
      ``[min, max]`` — or ``in_range`` — onto ``out_range``.
    - ``"percentile"``: like minmax with the bounds taken from
      ``percentiles``; values outside are clipped. Statistics come from a
      decimated read of at most ~4 million pixels per band.

    For the linear modes the inverse mapping is stored as GDAL scale/offset
    (``physical = stored * scale + offset``), which GDAL and QGIS apply when
    reading, so e.g. a float DSM can be kept as uint16 without losing its
    units. Statistics and conversion use the raw stored source values; a
    source scale/offset is ignored.

    Nodata: source nodata (and NaN/inf) pixels are written as the output
    nodata, which is ``nodata`` if given, else the source nodata. With linear
    scaling a source nodata is only kept if it is the lowest or highest value
    of an integer target type; otherwise — and whenever the source nodata
    does not fit the target type — the lowest value of an integer type (0 for
    unsigned) or NaN for float types is reserved as nodata, and valid pixels
    use the rest of the range.

    Args:
        input_path: Path to the source raster.
        output_path: Path for the output GeoTIFF.
        dtype: Target type: "uint8", "uint16", "int16", "uint32", "int32",
            "float32" or "float64".
        scaling: "clip", "minmax" or "percentile".
        in_range: Explicit (lo, hi) source range for the linear modes; skips
            the statistics pass.
        percentiles: (lo, hi) percentiles for scaling="percentile".
        out_range: (lo, hi) target range for the linear modes. Defaults to the
            full range of an integer type (minus a reserved nodata value) and
            to (0, 1) for float types.
        per_band: Derive the source range per band. The default uses one range
            for all bands, which keeps the colour balance of RGB images.
        nodata: Output nodata value; must fit the target type.
        write_scale_offset: Store scale/offset for the linear modes.
        compress: Codec name, see :func:`to_cog`.
        level: Compression level for deflate (1–12) and zstd (1–22).
        cog: Write a Cloud Optimized GeoTIFF with internal overviews.

    Returns:
        The resolved output_path as a Path.

    Raises:
        FileNotFoundError: If input_path does not exist.
        ValueError: If dtype, scaling, a range, percentiles or nodata are
            invalid, if out_range overlaps the output nodata, or if the raster
            has no valid pixels to derive a range from.
    """
    if dtype not in _VALID_DTYPES:
        raise ValueError(f"invalid dtype {dtype!r}; valid types: {list(_VALID_DTYPES)}")
    if scaling not in _VALID_SCALINGS:
        raise ValueError(
            f"invalid scaling {scaling!r}; valid modes: {list(_VALID_SCALINGS)}"
        )
    pcts = _float_pair(percentiles, "percentiles")
    if not 0 <= pcts[0] < pcts[1] <= 100:
        raise ValueError(f"percentiles must satisfy 0 <= lo < hi <= 100, got {pcts}")
    in_pair = None if in_range is None else _float_pair(in_range, "in_range")
    if in_pair is not None and not in_pair[0] < in_pair[1]:
        raise ValueError(f"in_range must satisfy lo < hi, got {in_pair}")
    out_pair = None if out_range is None else _float_pair(out_range, "out_range")
    if nodata is not None and not _representable(nodata, dtype):
        raise ValueError(f"nodata {nodata} does not fit dtype {dtype}")

    src_path = _check_input(input_path)
    out_path = Path(output_path)
    linear = scaling != "clip"
    is_int = bool(np.issubdtype(dtype, np.integer))
    type_info = np.iinfo(dtype) if is_int else np.finfo(dtype)
    type_lo, type_hi = float(type_info.min), float(type_info.max)

    with rasterio.open(src_path) as src:
        options = _codec_options(compress, dtype, src.count, level=level, cog=False)

        out_nodata = _resolve_nodata(nodata, src.nodata, dtype, linear)

        valid_lo, valid_hi = type_lo, type_hi
        if is_int and out_nodata == type_lo:
            valid_lo += 1
        elif is_int and out_nodata == type_hi:
            valid_hi -= 1

        if linear:
            if out_pair is None:
                out_lo, out_hi = (valid_lo, valid_hi) if is_int else (0.0, 1.0)
            else:
                out_lo, out_hi = out_pair
                if not (type_lo <= out_lo < out_hi <= type_hi):
                    raise ValueError(
                        f"out_range must satisfy {type_lo} <= lo < hi <= {type_hi}, "
                        f"got {out_pair}"
                    )
                if out_nodata is not None and out_lo <= out_nodata <= out_hi:
                    raise ValueError(
                        f"out_range {out_pair} overlaps the output nodata {out_nodata}"
                    )
            if in_pair is not None:
                in_lo = np.full(src.count, in_pair[0])
                in_hi = np.full(src.count, in_pair[1])
            else:
                in_lo, in_hi = _input_range(src, scaling, pcts, per_band)
            gain = (out_hi - out_lo) / (in_hi - in_lo)
        else:
            out_lo, out_hi = valid_lo, valid_hi

        profile = {
            "driver": "GTiff",
            "width": src.width,
            "height": src.height,
            "count": src.count,
            "dtype": dtype,
            "crs": src.crs,
            "transform": src.transform,
            "nodata": out_nodata,
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
            "bigtiff": "IF_SAFER",
            **options,
        }
        if cog:
            # COG is a copy-only driver: write a fast lossless temp file first
            fd, tmp_name = tempfile.mkstemp(suffix=".tif", dir=out_path.parent)
            os.close(fd)
            write_path = Path(tmp_name)
            profile.update(_codec_options("zstd", dtype, src.count, level=1))
        else:
            write_path = out_path

        filled_invalid = False
        try:
            with rasterio.open(write_path, "w", **profile) as dst:
                for window in _chunk_windows(src.width, src.height):
                    data, valid = _read_valid(src, window)
                    if linear:
                        data = (data - in_lo[:, None, None]) * gain[
                            :, None, None
                        ] + out_lo
                    np.clip(data, out_lo, out_hi, out=data)
                    if is_int:
                        np.rint(data, out=data)
                    invalid = ~valid
                    if invalid.any():
                        if out_nodata is None:
                            filled_invalid = True
                            data[invalid] = out_lo
                        else:
                            data[invalid] = out_nodata
                    dst.write(data.astype(dtype), window=window)

                dst.update_tags(**src.tags())
                dst.descriptions = src.descriptions
                dst.colorinterp = src.colorinterp
                if linear and write_scale_offset:
                    scale = (in_hi - in_lo) / (out_hi - out_lo)
                    dst.scales = tuple(float(s) for s in scale)
                    dst.offsets = tuple(float(o) for o in in_lo - out_lo * scale)
                elif not linear:
                    dst.scales = src.scales
                    dst.offsets = src.offsets

            if cog:
                to_cog(write_path, out_path, compress=compress, level=level)
        finally:
            if cog:
                write_path.unlink(missing_ok=True)

    if filled_invalid:
        warnings.warn(
            f"{src_path} has NaN/inf pixels but no nodata value; they were written "
            f"as {out_lo:g}. Pass nodata= to mark them.",
            UserWarning,
            stacklevel=2,
        )
    return out_path


def _resolve_nodata(
    nodata: float | None, src_nodata: float | None, dtype: str, linear: bool
) -> float | None:
    """Pick the output nodata value, see convert_dtype."""
    if nodata is not None:
        return nodata
    if src_nodata is None:
        return None

    is_int = np.issubdtype(dtype, np.integer)
    if _representable(src_nodata, dtype):
        if not linear:
            return src_nodata
        if is_int and src_nodata in (np.iinfo(dtype).min, np.iinfo(dtype).max):
            return src_nodata
    return float(np.iinfo(dtype).min) if is_int else float("nan")


def batch_process(
    func: Callable[..., Path],
    source: list[Path | str] | Path | str,
    output_dir: Path | str,
    *,
    suffix: str = "",
    overwrite: bool = False,
    **kwargs: Any,
) -> list[Path]:
    """Apply a file-to-file raster function to many GeoTIFFs.

    Each input ``<stem>.tif`` is written to ``<output_dir>/<stem><suffix>.tif``
    by calling ``func(input_path, output_path, **kwargs)``, e.g.
    ``batch_process(convert_dtype, "tiles/", "out/", dtype="uint8")``.

    Args:
        func: Function taking (input_path, output_path, ...), such as
            :func:`to_cog`, :func:`convert_dtype` or :func:`compress_raster`.
        source: A list of TIF paths or a directory (non-recursive, .tif/.tiff).
        output_dir: Output directory, created if missing.
        suffix: Appended to each output file stem.
        overwrite: Re-create outputs that already exist; they are skipped
            otherwise.
        **kwargs: Passed on to func.

    Returns:
        The output paths in input order, including skipped existing ones.

    Raises:
        FileNotFoundError: If a listed file or the directory does not exist.
        ValueError: If no TIFs are found, or an output path would be an input.
    """
    inputs = _collect_tif_paths(source)
    out_dir = Path(output_dir)
    outputs = [out_dir / f"{p.stem}{suffix}.tif" for p in inputs]

    resolved_inputs = {p.resolve() for p in inputs}
    for out in outputs:
        if out.resolve() in resolved_inputs:
            raise ValueError(
                f"output {out} would overwrite an input; set suffix or output_dir"
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    for in_path, out_path in zip(inputs, outputs, strict=True):
        if out_path.exists() and not overwrite:
            continue
        func(in_path, out_path, **kwargs)
    return outputs
