"""Point handling and trajectory building."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import geopandas as gpd
import numpy as np
import shapely
from shapely import concave_hull
from shapely.geometry import MultiPoint, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import split

from vecraspy.convert import aoi_to_bbox


@dataclass
class Trajectory:
    """An ordered sequence of points representing a single track."""

    id: Any  # groupby key — intentionally unbounded
    points: gpd.GeoDataFrame

    def __post_init__(self) -> None:
        if not isinstance(self.points, gpd.GeoDataFrame):
            raise TypeError(f"points must be a GeoDataFrame, got {type(self.points)}")


def read_points(
    path: Path | str,
    layer: str | None = None,
) -> gpd.GeoDataFrame:
    """Read a point layer from any OGR-supported vector file.

    Args:
        path: Path to the vector file (GeoPackage, Shapefile, etc.).
        layer: Layer name or index. If None, reads the first/default layer.
    """
    kwargs: dict[str, Any] = {}
    if layer is not None:
        kwargs["layer"] = layer
    return gpd.read_file(path, **kwargs)


def group_by_id(
    gdf: gpd.GeoDataFrame,
    id_col: str,
) -> dict[Any, gpd.GeoDataFrame]:
    """Split a GeoDataFrame into groups by the values in id_col."""
    return {val: group.copy() for val, group in gdf.groupby(id_col)}


def build_trajectory(
    gdf: gpd.GeoDataFrame,
    sort_col: str | None = None,
    id: Any = None,
) -> Trajectory:
    """Build a Trajectory from an ordered (or sortable) GeoDataFrame of points."""
    pts = gdf.sort_values(sort_col) if sort_col is not None else gdf
    return Trajectory(id=id, points=pts.copy())


def build_trajectories(
    path: Path | str,
    id_col: str | None = None,
    sort_col: str | None = None,
    layer: str | None = None,
) -> list[Trajectory]:
    """Read a GeoPackage and return one Trajectory per unique id_col value.

    If id_col is None, the entire dataset is returned as a single Trajectory.
    """
    gdf = read_points(path, layer=layer)
    if id_col is None:
        return [build_trajectory(gdf, sort_col=sort_col)]
    groups = group_by_id(gdf, id_col)
    return [
        build_trajectory(pts, sort_col=sort_col, id=id_val)
        for id_val, pts in groups.items()
    ]


def get_bounds_as_gdf(
    gdf: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Return a GeoDataFrame with a single row containing the bounding box of gdf."""
    bounds = gdf.total_bounds  # (minx, miny, maxx, maxy)
    bounds_gdf = gpd.GeoDataFrame(geometry=[box(*bounds)], crs=gdf.crs)
    return bounds_gdf


def enlarge_aoi(
    aoi: Path | str | gpd.GeoDataFrame,
    factor: float,
) -> gpd.GeoDataFrame:
    """Enlarge an AOI rectangle by a uniform scale factor around its centre.

    The bounding box of the input is scaled by ``factor`` in both directions
    while keeping the centre fixed. A factor of 1.5 makes each side 1.5×
    longer; 1.0 returns the original bounding box unchanged.

    Args:
        aoi: Source AOI as a GeoDataFrame or a path to any OGR-readable file.
            The geometry is assumed to be a rectangle (or near-rectangle);
            only the bounding box is used.
        factor: Multiplicative scale factor applied to each side. Must be > 0.

    Returns:
        Single-row GeoDataFrame containing the enlarged rectangle, in the
        same CRS as the input.

    Raises:
        ValueError: If factor is <= 0.
    """
    if factor <= 0:
        raise ValueError(f"factor must be > 0, got {factor!r}")

    gdf = gpd.read_file(aoi) if isinstance(aoi, (Path, str)) else aoi

    minx, miny, maxx, maxy = gdf.total_bounds
    cx = (minx + maxx) / 2
    cy = (miny + maxy) / 2
    half_w = (maxx - minx) / 2 * factor
    half_h = (maxy - miny) / 2 * factor

    enlarged = box(cx - half_w, cy - half_h, cx + half_w, cy + half_h)
    return gpd.GeoDataFrame(geometry=[enlarged], crs=gdf.crs)


def filter_by_aoi(
    gdf: gpd.GeoDataFrame,
    aoi: gpd.GeoDataFrame,
    *,
    predicate: Literal["intersects", "within"] = "intersects",
) -> gpd.GeoDataFrame:
    """Filter a GeoDataFrame to features that spatially relate to an AOI.

    Args:
        gdf: GeoDataFrame to filter.
        aoi: Area of interest. Multiple rows are unioned into a single geometry.
        predicate: Spatial relationship to test. ``"intersects"`` keeps features
            that share any area or boundary with the AOI. ``"within"`` keeps only
            features that lie fully inside it.

    Returns:
        Subset of gdf whose geometries satisfy *predicate* against the AOI.
        The original index is preserved.
    """
    if aoi.crs != gdf.crs:
        warnings.warn(
            f"AOI CRS ({aoi.crs}) differs from GeoDataFrame CRS ({gdf.crs}). "
            "Reprojecting AOI to match.",
            stacklevel=2,
        )
        aoi = aoi.to_crs(gdf.crs)

    aoi_geom = aoi.geometry.union_all()

    if predicate == "intersects":
        mask = gdf.geometry.intersects(aoi_geom)
    else:
        mask = gdf.geometry.within(aoi_geom)

    return gdf[mask]


def compute_aoi(
    gdf: gpd.GeoDataFrame,
    coverage: float,
    *,
    method: Literal["convex", "concave"] = "convex",
    concave_ratio: float = 0.0,
) -> BaseGeometry:
    """Return a polygon enclosing `coverage` fraction of the points.

    Sorts points by distance from the centroid, retains the closest
    ``coverage`` fraction, then builds the polygon using the chosen method.

    Args:
        gdf: GeoDataFrame of point geometries.
        coverage: Fraction of points to include, in (0, 1].
            E.g. 0.95 keeps the 95 % of points closest to the centroid.
        method: Hull algorithm. ``"convex"`` returns the Minimum Convex
            Polygon (MCP). ``"concave"`` follows the point cloud more
            tightly and is better for elongated or irregular distributions.
        concave_ratio: Only used when ``method="concave"``. Controls how
            closely the hull follows the points: 0.0 (default) = tightest
            fit, 1.0 = convex hull. Passed to ``shapely.concave_hull``.

    Returns:
        Hull geometry enclosing the retained points (typically a Polygon).

    Raises:
        ValueError: If coverage is not in (0, 1].
        ValueError: If gdf contains fewer than 3 points.
    """
    if not 0 < coverage <= 1:
        raise ValueError(f"coverage must be in (0, 1], got {coverage!r}")
    if len(gdf) < 3:
        raise ValueError(f"at least 3 points required, got {len(gdf)}")

    coords = np.column_stack([gdf.geometry.x, gdf.geometry.y])
    centroid = coords.mean(axis=0)
    distances = np.linalg.norm(coords - centroid, axis=1)

    n_keep = math.ceil(len(gdf) * coverage)
    retained = MultiPoint(coords[np.argsort(distances)[:n_keep]])

    if method == "concave":
        return concave_hull(retained, ratio=concave_ratio)
    return retained.convex_hull


_POLYGON_TYPES = ("Polygon", "MultiPolygon")
_LINE_TYPES = ("LineString", "MultiLineString", "LinearRing")


def cut_polygon_by_line(polygon: BaseGeometry, line: BaseGeometry) -> list[Polygon]:
    """Cut a polygon into pieces along a line.

    A line only cuts where it crosses the polygon completely; a line that ends
    inside the polygon leaves that part untouched. For a MultiPolygon each part
    is cut on its own; if at least one part is cut, the untouched parts are
    returned as pieces as well, so the pieces always cover the whole input.

    Args:
        polygon: Polygon or MultiPolygon to cut.
        line: Cutting LineString or MultiLineString, in the polygon's CRS.

    Returns:
        The pieces as Polygons, or an empty list if the line does not cut the
        polygon.

    Raises:
        ValueError: If polygon is not a (Multi)Polygon or line not a
            (Multi)LineString.
    """
    if polygon.geom_type not in _POLYGON_TYPES:
        raise ValueError(f"expected a polygon, got {polygon.geom_type}")
    if line.geom_type not in _LINE_TYPES:
        raise ValueError(f"expected a line, got {line.geom_type}")

    parts = list(polygon.geoms) if polygon.geom_type == "MultiPolygon" else [polygon]
    pieces: list[Polygon] = []
    cut = False
    for part in parts:
        split_parts = list(split(part, line).geoms)
        cut = cut or len(split_parts) > 1
        pieces.extend(split_parts)
    return pieces if cut else []


def cut_polygons_by_line(
    gdf: gpd.GeoDataFrame,
    lines: gpd.GeoDataFrame | gpd.GeoSeries | BaseGeometry,
) -> gpd.GeoDataFrame:
    """Cut every polygon of a GeoDataFrame along one or more lines.

    See :func:`cut_polygon_by_line` for how a single polygon is cut.

    Args:
        gdf: Polygon GeoDataFrame to cut.
        lines: Cutting line(s). Several rows are unioned into one geometry and
            reprojected to ``gdf.crs`` (with a warning) if their CRS differs. A
            bare geometry is assumed to be in ``gdf.crs``.

    Returns:
        One row per piece, only for the polygons that were cut. Each row keeps
        the attributes of its source polygon and gets a ``source_index`` column
        with the source row's index label. Empty if nothing was cut.
    """
    if isinstance(lines, gpd.GeoDataFrame | gpd.GeoSeries):
        if lines.crs != gdf.crs:
            warnings.warn(
                f"Line CRS ({lines.crs}) differs from GeoDataFrame CRS ({gdf.crs}). "
                "Reprojecting lines to match.",
                stacklevel=2,
            )
            lines = lines.to_crs(gdf.crs)
        line = (
            lines.geometry.union_all()
            if isinstance(lines, gpd.GeoDataFrame)
            else lines.union_all()
        )
    else:
        line = lines

    positions: list[int] = []
    pieces: list[Polygon] = []
    for pos, geom in enumerate(gdf.geometry):
        if geom is None or geom.is_empty:
            continue
        for piece in cut_polygon_by_line(geom, line):
            positions.append(pos)
            pieces.append(piece)

    result = gdf.iloc[positions].copy()
    result["source_index"] = gdf.index[positions]
    result = result.reset_index(drop=True)
    result[gdf.geometry.name] = gpd.GeoSeries(pieces, crs=gdf.crs)
    return result


def cut_wkb_by_line(polygons: list[str], line: str) -> list[list[str]]:
    """Cut polygons along a line, with geometries as hex WKB strings.

    JSON-friendly variant of :func:`cut_polygon_by_line` (e.g. for the QGIS
    plugin); WKB keeps the coordinates exact.

    Args:
        polygons: Polygons as hex-encoded WKB.
        line: Cutting line as hex-encoded WKB, in the polygons' CRS.

    Returns:
        For each input polygon the hex WKB of its pieces; an empty list for
        polygons the line does not cut.
    """
    cutter = shapely.from_wkb(line)
    return [
        [
            shapely.to_wkb(p, hex=True)
            for p in cut_polygon_by_line(shapely.from_wkb(h), cutter)
        ]
        for h in polygons
    ]


def _safe_stem(value: Any, fallback: str) -> str:
    name = str(value) if value is not None else fallback
    name = name.strip()
    if not name:
        return fallback
    cleaned: list[str] = []
    for char in name:
        if char.isascii() and (char.isalnum() or char in {"-", "_", "."}):
            cleaned.append(char)
        else:
            cleaned.append("_")
    stem = "".join(cleaned).strip("._-")
    return stem or fallback


def write_trajectories(
    trajectories: list[Trajectory],
    output_dir: Path | str,
    *,
    driver: str = "GPKG",
    layer: str | None = None,
    overwrite: bool = True,
) -> list[Path]:
    """Write each trajectory to its own GeoPackage.

    Filenames are derived from trajectory ids, with unsafe characters replaced
    by underscores.

    Args:
        trajectories: Trajectories to write; each becomes its own file.
        output_dir: Directory where files are written.
        driver: Fiona driver name; defaults to "GPKG".
        layer: Optional layer name to write; uses the default if None.
        overwrite: Whether to overwrite existing files.

    Returns:
        Paths to the written files.

    Raises:
        FileExistsError: If overwrite is False and a target file exists.
        NotADirectoryError: If output_dir exists and is not a directory.
        ValueError: If two trajectories produce the same filename.
    """
    out_dir = Path(output_dir)
    if out_dir.exists() and not out_dir.is_dir():
        raise NotADirectoryError(f"output_dir must be a directory, got {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs: list[Path] = []
    used: set[str] = set()
    for index, traj in enumerate(trajectories, start=1):
        stem = _safe_stem(traj.id, fallback=f"trajectory_{index}")
        if stem in used:
            raise ValueError(f"duplicate trajectory id produces filename '{stem}.gpkg'")
        used.add(stem)
        path = out_dir / f"{stem}.gpkg"
        if path.exists():
            if not overwrite:
                raise FileExistsError(f"output file already exists: {path}")
            path.unlink()
        kwargs: dict[str, Any] = {"driver": driver}
        if layer is not None:
            kwargs["layer"] = layer
        traj.points.to_file(path, **kwargs)
        outputs.append(path)
    return outputs


def get_aoi_center(aoi: gpd.GeoDataFrame) -> tuple[float, float]:
    """Return the centre point of an AOI as (lat, lon) in EPSG:4326.

    Args:
        aoi: Area of interest. Multiple rows are unioned before computing
            the bounding box centre.

    Returns:
        (lat, lon) tuple for the centre of the AOI's bounding box.

    Raises:
        ValueError: If aoi has no CRS defined.
    """
    if aoi.crs is None:
        raise ValueError(
            "AOI has no CRS defined; cannot compute centre point in EPSG:4326."
        )

    if aoi.crs.to_epsg() != 4326:
        aoi = aoi.to_crs(epsg=4326)

    west, south, east, north = aoi.total_bounds
    lon = (west + east) / 2
    lat = (south + north) / 2
    return lat, lon


def get_stac_spatial_extent(aoi: gpd.GeoDataFrame) -> list[float]:
    """Return the AOI's bbox in EPSG:4326 as ``[west, south, east, north]``.

    Raises:
        ValueError: If aoi has no CRS defined.
    """
    return list(aoi_to_bbox(aoi, crs="EPSG:4326"))
