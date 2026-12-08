import json
from pathlib import Path

import numpy as np
import pytest

from hartland_sim.loop.vrp import road_distances, travel_minutes


def district_centroid(reference: Path, code: str) -> tuple[float, float]:
    """Area-weighted (lat, lon) from the committed GeoJSON, subtracting holes."""
    features = json.loads((reference / "osm" / "okres-boundaries.geojson").read_text(encoding="utf-8"))["features"]
    (feature,) = [f for f in features if f["properties"]["code"] == code]
    geometry = feature["geometry"]
    polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
    total = lat = lon = 0.0
    for polygon in polygons:
        for hole, ring in enumerate(polygon):
            a = x = y = 0.0
            for (x1, y1), (x2, y2) in zip(ring, ring[1:], strict=False):
                cross = x1 * y2 - x2 * y1
                a += cross
                x += (x1 + x2) * cross
                y += (y1 + y2) * cross
            area = abs(a) if hole == 0 else -abs(a)
            total += area
            lon += area * x / (3 * a)
            lat += area * y / (3 * a)
    return lat / total, lon / total


def test_road_matrix_matches_the_district_centroid_reference_and_is_symmetric(ref: Path) -> None:
    jirny = district_centroid(ref, "CZ0209")
    brno = district_centroid(ref, "CZ0642")
    matrix = road_distances([jirny, brno, jirny])
    assert matrix.shape == (3, 3)
    assert np.array_equal(matrix, matrix.T)
    assert np.array_equal(matrix.diagonal(), np.zeros(3))
    assert matrix[0, 2] == 0
    # The centroid differences are about 95 km north/south and 138 km east/west at 50° N.
    assert matrix[0, 1] == pytest.approx(218, rel=0.05)


def test_travel_minutes_use_synthetic_speed_and_the_destination_service_time() -> None:
    assert travel_minutes(25, 10) == 40
    assert travel_minutes(25, 45, speed_kmh=60) == 70
    assert travel_minutes(0, 2) == 2
    with pytest.raises(ValueError, match="positive"):
        travel_minutes(25, 10, speed_kmh=0)
