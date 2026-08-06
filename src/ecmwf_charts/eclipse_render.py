"""Full-bleed static rendering for eclipse risk maps."""

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps
from matplotlib.colors import Normalize
from matplotlib.patches import Polygon as PolygonPatch
from shapely.geometry import LineString


def _pixel_transform(extent, pixels_per_degree_lat):
    min_lon, max_lon, min_lat, max_lat = extent
    pixels_per_degree_lon = round(
        pixels_per_degree_lat * np.cos(np.deg2rad((min_lat + max_lat) / 2)),
    )
    width = round((max_lon - min_lon) * pixels_per_degree_lon)
    height = round((max_lat - min_lat) * pixels_per_degree_lat)

    def transform(lon, lat):
        return (
            (lon - min_lon) * pixels_per_degree_lon,
            (max_lat - lat) * pixels_per_degree_lat,
        )

    return width, height, transform


def _draw_geometry(ax, geometry, transform, **style):
    if geometry is None or geometry.is_empty:
        return
    if geometry.geom_type == "GeometryCollection":
        for part in geometry.geoms:
            _draw_geometry(ax, part, transform, **style)
    elif geometry.geom_type in ("LineString", "LinearRing"):
        points = [transform(lon, lat) for lon, lat in geometry.coords]
        line_style = {key: value for key, value in style.items() if key not in ("facecolor", "edgecolor")}
        ax.plot(*zip(*points), **line_style)
    elif geometry.geom_type == "MultiLineString":
        for part in geometry.geoms:
            _draw_geometry(ax, part, transform, **style)
    elif geometry.geom_type == "Polygon":
        points = [transform(lon, lat) for lon, lat in geometry.exterior.coords]
        ax.add_patch(PolygonPatch(points, **style))
    elif geometry.geom_type == "MultiPolygon":
        for part in geometry.geoms:
            _draw_geometry(ax, part, transform, **style)
    elif geometry.geom_type == "Point":
        x, y = transform(*geometry.coords[0])
        ax.plot(x, y, marker="o", **style)
    elif geometry.geom_type == "MultiPoint":
        for part in geometry.geoms:
            _draw_geometry(ax, part, transform, **style)


def _draw_layer(ax, path, transform, **style):
    if path is None:
        return
    for geometry in gpd.read_file(path).geometry:
        _draw_geometry(ax, geometry, transform, **style)




def _cells(risk, grid, extent):
    min_lon, max_lon, min_lat, max_lat = extent
    values = np.asarray(risk)
    cells = []
    for row in range(grid.nj):
        lat = grid.lat0 - row * grid.dlat
        if not min_lat - abs(grid.dlat) <= lat <= max_lat + abs(grid.dlat):
            continue
        for col in range(grid.ni):
            lon = grid.lon0 + col * grid.dlon
            if not min_lon - abs(grid.dlon) <= lon <= max_lon + abs(grid.dlon):
                continue
            value = values[row, col]
            if np.isnan(value):
                continue
            cells.append((
                value,
                (
                    lon - abs(grid.dlon) / 2, lat - abs(grid.dlat) / 2,
                    lon + abs(grid.dlon) / 2, lat + abs(grid.dlat) / 2,
                ),
            ))
    return cells


def render_risk_map(
    risk: np.ndarray,
    grid,
    eclipse_path,
    output_path: str | Path,
    *,
    coastline_path: str | Path | None = None,
    boundaries_path: str | Path | None = None,
    places_path: str | Path | None = None,
    extent: tuple[float, float, float, float],
    size: tuple[int, int] | None = None,
    pixels_per_degree_lat: int = 100,
) -> None:
    """Render one risk array as a full-bleed, undecorated PNG map."""
    width, height, transform = _pixel_transform(extent, pixels_per_degree_lat)
    if size is not None:
        raise ValueError("size is incompatible with pixel-based map output")
    min_lon, max_lon, min_lat, max_lat = extent
    transform = lambda lon, lat: (
        (lon - min_lon) * width / (max_lon - min_lon),
        (max_lat - lat) * height / (max_lat - min_lat),
    )

    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100, facecolor="#dcecf4")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    ax.set_facecolor("#dcecf4")

    norm = Normalize(0.0, 1.0)
    cmap = colormaps["magma"]
    for value, (left, bottom, right, top) in _cells(risk, grid, extent):
        points = [
            transform(left, bottom), transform(right, bottom),
            transform(right, top), transform(left, top),
        ]
        ax.add_patch(PolygonPatch(
            points, facecolor=cmap(norm(value)), linewidth=0,
        ))

    _draw_layer(ax, boundaries_path, transform, color="#6d6d6d", linewidth=0.55, edgecolor="#6d6d6d", facecolor="none", zorder=10)
    _draw_layer(ax, coastline_path, transform, color="#202020", linewidth=0.8, edgecolor="#202020", facecolor="none", zorder=11)

    for field, colour, linewidth, zorder in (
        ("northern_limit", "#00e5ff", 1.4, 20),
        ("southern_limit", "#00e5ff", 1.4, 20),
        ("centreline", "white", 1.8, 21),
    ):
        points = [getattr(row, field) for row in eclipse_path.rows]
        points = [point for point in points if point is not None]
        if len(points) > 1:
            _draw_geometry(
                ax, LineString([(lon, lat) for lat, lon in points]),
                transform, color=colour, linewidth=linewidth, zorder=zorder,
            )

    _draw_layer(ax, places_path, transform, color="white", markersize=4, zorder=30)
    fig.savefig(
        output_path, dpi=100, transparent=False, pad_inches=0,
        facecolor="#dcecf4", edgecolor="#dcecf4",
    )
    plt.close(fig)
