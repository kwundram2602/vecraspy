"""Tests for vecraspy.vector."""

from pathlib import Path

import geopandas as gpd
import pytest
import shapely
from shapely.geometry import (
    LineString,
    MultiLineString,
    MultiPolygon,
    Point,
    Polygon,
    box,
)

from vecraspy.vector import (
    Trajectory,
    build_trajectories,
    build_trajectory,
    cut_polygon_by_line,
    cut_polygons_by_line,
    cut_wkb_by_line,
    group_by_id,
    read_points,
    write_trajectories,
)


def _write_gpkg(tmp_path: Path, rows: list[dict]) -> Path:
    """Write a point GeoPackage from row dicts (each must include 'geometry')."""
    gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    path = tmp_path / "test.gpkg"
    gdf.to_file(path, driver="GPKG")
    return path


def test_read_points_returns_geodataframe(tmp_path):
    path = _write_gpkg(
        tmp_path,
        [
            {"geometry": Point(1.0, 2.0)},
            {"geometry": Point(3.0, 4.0)},
        ],
    )
    gdf = read_points(path)
    assert isinstance(gdf, gpd.GeoDataFrame)
    assert len(gdf) == 2


def test_read_points_preserves_crs(tmp_path):
    path = _write_gpkg(tmp_path, [{"geometry": Point(1.0, 2.0)}])
    gdf = read_points(path)
    assert gdf.crs is not None
    assert gdf.crs.to_epsg() == 4326


def test_trajectory_dataclass():
    geom = Point(0.0, 0.0)
    gdf = gpd.GeoDataFrame({"geometry": [geom]}, crs="EPSG:4326")
    traj = Trajectory(id="track_1", points=gdf)
    assert traj.id == "track_1"
    assert isinstance(traj.points, gpd.GeoDataFrame)
    assert traj.points.geometry.iloc[0] == geom


def test_trajectory_rejects_non_geodataframe():
    import pandas as pd

    with pytest.raises(TypeError, match="GeoDataFrame"):
        Trajectory(id="x", points=pd.DataFrame({"a": [1]}))


def test_read_points_layer_kwarg(tmp_path):
    gdf_a = gpd.GeoDataFrame({"geometry": [Point(1.0, 1.0)]}, crs="EPSG:4326")
    gdf_b = gpd.GeoDataFrame({"geometry": [Point(9.0, 9.0)]}, crs="EPSG:4326")
    path = tmp_path / "multi.gpkg"
    gdf_a.to_file(path, driver="GPKG", layer="layer_a")
    gdf_b.to_file(path, driver="GPKG", layer="layer_b")

    result = read_points(path, layer="layer_b")
    assert len(result) == 1
    assert result.geometry.iloc[0].x == pytest.approx(9.0)


def test_group_by_id_splits_into_correct_groups(tmp_path):
    path = _write_gpkg(
        tmp_path,
        [
            {"geometry": Point(1.0, 1.0), "track_id": "a"},
            {"geometry": Point(2.0, 2.0), "track_id": "b"},
            {"geometry": Point(3.0, 3.0), "track_id": "a"},
        ],
    )
    gdf = read_points(path)
    groups = group_by_id(gdf, "track_id")
    assert set(groups.keys()) == {"a", "b"}
    assert len(groups["a"]) == 2
    assert len(groups["b"]) == 1


def test_group_by_id_returns_geodataframes(tmp_path):
    path = _write_gpkg(
        tmp_path,
        [
            {"geometry": Point(0.0, 0.0), "id": 1},
            {"geometry": Point(1.0, 1.0), "id": 2},
        ],
    )
    gdf = read_points(path)
    groups = group_by_id(gdf, "id")
    for val in groups.values():
        assert isinstance(val, gpd.GeoDataFrame)


def test_build_trajectory_preserves_points():
    gdf = gpd.GeoDataFrame(
        {"geometry": [Point(1.0, 1.0), Point(2.0, 2.0)]},
        crs="EPSG:4326",
    )
    traj = build_trajectory(gdf, id="x")
    assert isinstance(traj, Trajectory)
    assert len(traj.points) == 2
    assert traj.id == "x"


def test_build_trajectory_sorts_by_sort_col():
    gdf = gpd.GeoDataFrame(
        {
            "geometry": [Point(3.0, 3.0), Point(1.0, 1.0), Point(2.0, 2.0)],
            "t": [3, 1, 2],
        },
        crs="EPSG:4326",
    )
    traj = build_trajectory(gdf, sort_col="t")
    xs = [geom.x for geom in traj.points.geometry]
    assert xs == [1.0, 2.0, 3.0]


def test_build_trajectories_no_id_col(tmp_path):
    path = _write_gpkg(
        tmp_path,
        [
            {"geometry": Point(0.0, 0.0)},
            {"geometry": Point(1.0, 1.0)},
        ],
    )
    result = build_trajectories(path)
    assert len(result) == 1
    assert result[0].id is None
    assert len(result[0].points) == 2


def test_build_trajectories_with_id_col(tmp_path):
    path = _write_gpkg(
        tmp_path,
        [
            {"geometry": Point(0.0, 0.0), "tid": "a"},
            {"geometry": Point(1.0, 0.0), "tid": "b"},
            {"geometry": Point(2.0, 0.0), "tid": "a"},
        ],
    )
    result = build_trajectories(path, id_col="tid")
    assert len(result) == 2
    ids = {t.id for t in result}
    assert ids == {"a", "b"}


def test_build_trajectories_sort_col(tmp_path):
    path = _write_gpkg(
        tmp_path,
        [
            {"geometry": Point(3.0, 0.0), "tid": "a", "t": 3},
            {"geometry": Point(1.0, 0.0), "tid": "a", "t": 1},
            {"geometry": Point(2.0, 0.0), "tid": "a", "t": 2},
        ],
    )
    result = build_trajectories(path, id_col="tid", sort_col="t")
    xs = [geom.x for geom in result[0].points.geometry]
    assert xs == [1.0, 2.0, 3.0]


def test_write_trajectories_writes_files(tmp_path):
    path = _write_gpkg(
        tmp_path,
        [
            {"geometry": Point(0.0, 0.0), "tid": "a", "speed": 1.2},
            {"geometry": Point(1.0, 0.0), "tid": "b", "speed": 2.3},
            {"geometry": Point(2.0, 0.0), "tid": "a", "speed": 3.4},
        ],
    )
    trajectories = build_trajectories(path, id_col="tid")
    output_dir = tmp_path / "out"
    outputs = write_trajectories(trajectories, output_dir)

    assert {path.name for path in outputs} == {"a.gpkg", "b.gpkg"}
    for out_path in outputs:
        assert out_path.exists()
        gdf = read_points(out_path)
        assert "tid" in gdf.columns
        assert "speed" in gdf.columns
        assert len(gdf) >= 1


def test_public_exports():
    import vecraspy

    assert hasattr(vecraspy, "Trajectory")
    assert hasattr(vecraspy, "build_trajectories")
    assert hasattr(vecraspy, "write_trajectories")


# --- cutting polygons by lines ----------------------------------------------

SQUARE = box(0, 0, 10, 10)
VERTICAL = LineString([(5, -1), (5, 11)])


def test_cut_polygon_by_line_two_pieces():
    pieces = cut_polygon_by_line(SQUARE, VERTICAL)
    assert len(pieces) == 2
    assert all(p.geom_type == "Polygon" for p in pieces)
    assert sum(p.area for p in pieces) == pytest.approx(SQUARE.area)
    assert sorted(p.area for p in pieces) == pytest.approx([50, 50])


def test_cut_polygon_by_line_zigzag_three_pieces():
    zigzag = LineString([(3, -1), (3, 11), (7, 11), (7, -1)])
    pieces = cut_polygon_by_line(SQUARE, zigzag)
    assert len(pieces) == 3
    assert sum(p.area for p in pieces) == pytest.approx(SQUARE.area)


def test_cut_polygon_by_multilinestring():
    lines = MultiLineString([[(3, -1), (3, 11)], [(-1, 5), (11, 5)]])
    assert len(cut_polygon_by_line(SQUARE, lines)) == 4


def test_cut_polygon_by_line_no_cut_returns_empty():
    assert cut_polygon_by_line(SQUARE, LineString([(20, 0), (20, 10)])) == []
    # a line ending inside the polygon does not cut it
    assert cut_polygon_by_line(SQUARE, LineString([(5, -1), (5, 5)])) == []


def test_cut_multipolygon_keeps_uncut_parts():
    multi = MultiPolygon([SQUARE, box(20, 0, 30, 10)])
    pieces = cut_polygon_by_line(multi, VERTICAL)
    assert len(pieces) == 3
    assert sum(p.area for p in pieces) == pytest.approx(multi.area)


def test_cut_polygon_by_line_rejects_wrong_types():
    with pytest.raises(ValueError, match="polygon"):
        cut_polygon_by_line(VERTICAL, VERTICAL)
    with pytest.raises(ValueError, match="line"):
        cut_polygon_by_line(SQUARE, SQUARE)


def test_cut_polygons_by_line_keeps_attributes():
    gdf = gpd.GeoDataFrame(
        {"name": ["a", "b"], "value": [1, 2]},
        geometry=[SQUARE, box(20, 0, 30, 10)],
        index=[7, 8],
        crs="EPSG:25832",
    )
    lines = gpd.GeoDataFrame(geometry=[VERTICAL], crs="EPSG:25832")
    pieces = cut_polygons_by_line(gdf, lines)
    assert len(pieces) == 2
    assert list(pieces["name"]) == ["a", "a"]
    assert list(pieces["value"]) == [1, 1]
    assert list(pieces["source_index"]) == [7, 7]
    assert pieces.crs == gdf.crs


def test_cut_polygons_by_line_accepts_geometry_and_handles_no_cut():
    gdf = gpd.GeoDataFrame({"name": ["a"]}, geometry=[SQUARE], crs="EPSG:25832")
    assert len(cut_polygons_by_line(gdf, VERTICAL)) == 2
    empty = cut_polygons_by_line(gdf, LineString([(20, 0), (20, 10)]))
    assert empty.empty
    assert "source_index" in empty.columns


def test_cut_polygons_by_line_reprojects_lines():
    gdf = gpd.GeoDataFrame(
        geometry=[box(500000, 5700000, 500100, 5700100)], crs="EPSG:25832"
    )
    line_utm = LineString([(500050, 5699990), (500050, 5700110)])
    lines = gpd.GeoDataFrame(geometry=[line_utm], crs="EPSG:25832").to_crs(4326)
    with pytest.warns(UserWarning, match="Reprojecting"):
        pieces = cut_polygons_by_line(gdf, lines)
    assert len(pieces) == 2


def test_cut_wkb_by_line_round_trip_is_exact():
    poly = Polygon([(0.123456789, 0), (10, 0.987654321), (10, 10), (0, 10)])
    other = box(20, 0, 30, 10)
    result = cut_wkb_by_line(
        [shapely.to_wkb(poly, hex=True), shapely.to_wkb(other, hex=True)],
        shapely.to_wkb(VERTICAL, hex=True),
    )
    assert len(result) == 2
    assert result[1] == []
    pieces = [shapely.from_wkb(h) for h in result[0]]
    assert len(pieces) == 2
    coords = {c for p in pieces for c in p.exterior.coords}
    assert (0.123456789, 0) in coords
    assert sum(p.area for p in pieces) == pytest.approx(poly.area)
