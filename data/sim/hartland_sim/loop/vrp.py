"""Distances and routing for the offline delivery planner."""

from collections.abc import Sequence
from math import isfinite

import numpy as np
from numpy.typing import NDArray

EARTH_RADIUS_KM = 6371.0088
ROAD_FACTOR = 1.3
AVERAGE_SPEED_KMH = 50.0


def road_distances(coordinates: Sequence[tuple[float, float]]) -> NDArray[np.float64]:
    """The symmetric road-km matrix estimated from the locations' (latitude, longitude)."""
    points = np.asarray(coordinates, dtype=np.float64).reshape(-1, 2)
    if not np.all(np.isfinite(points) & (np.abs(points) <= (90, 180))):
        raise ValueError("route coordinates must be finite latitudes and longitudes")
    lat, lon = np.radians(points).T
    delta_lat = lat[:, None] - lat
    delta_lon = lon[:, None] - lon
    chord = np.sin(delta_lat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat) * np.sin(delta_lon / 2) ** 2
    return np.asarray(2 * EARTH_RADIUS_KM * ROAD_FACTOR * np.arcsin(np.sqrt(np.clip(chord, 0, 1))))


def travel_minutes(road_km: float, unloading_minutes: int, *, speed_kmh: float = AVERAGE_SPEED_KMH) -> float:
    """Minutes driving a road leg and unloading its stop at the synthetic planning speed."""
    if not isfinite(speed_kmh) or speed_kmh <= 0:
        raise ValueError("route planning speed must be positive")
    return 60 * road_km / speed_kmh + unloading_minutes
