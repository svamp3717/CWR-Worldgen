# SPDX-License-Identifier: GPL-3.0-or-later
"""Read-only Open Poseidon .ways networks in local world X/Z metres."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterator

MAX_WAYS_BYTES = 64 * 1024**2
_MAX_LINE = 8192
_MAX_NODES_PER_WAY = 512
Point = tuple[float, float]


@dataclass(frozen=True, slots=True)
class NativeWay:
    way_id: int
    width: float
    surface: str
    node_ids: tuple[int, ...]
    points: tuple[Point, ...]
    bounds: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class NativeWays:
    ways: tuple[NativeWay, ...]
    payload: bytes

    def visible(
        self, left: float, bottom: float, right: float, top: float,
    ) -> Iterator[NativeWay]:
        """Include roads crossing the viewport even when no node is inside it."""
        for way in self.ways:
            x0, z0, x1, z1 = way.bounds
            if x1 >= left and x0 <= right and z1 >= bottom and z0 <= top:
                yield way


def parse_native_ways(payload: bytes) -> NativeWays:
    if len(payload) > MAX_WAYS_BYTES:
        raise ValueError("Native .ways exceeds the 64 MiB limit")
    nodes: dict[int, Point] = {}
    pending: dict[int, tuple[int, float, str, tuple[int, ...]]] = {}
    for number, raw in enumerate(payload.splitlines(), 1):
        try:
            if len(raw) > _MAX_LINE:
                raise ValueError("line exceeds 8192 bytes")
            fields = raw.decode("utf-8").split()
            if not fields or fields[0].startswith("#"):
                continue
            if fields[0] == "node" and len(fields) == 4:
                node_id = int(fields[1])
                point = (float(fields[2]), float(fields[3]))
                if node_id <= 0 or node_id in nodes:
                    raise ValueError("invalid or duplicate node ID")
                if not all(math.isfinite(value) for value in point):
                    raise ValueError("nonfinite node coordinate")
                nodes[node_id] = point
            elif fields[0] == "way" and 6 <= len(fields) <= 4 + _MAX_NODES_PER_WAY:
                way_id = int(fields[1])
                width = float(fields[2])
                ids = tuple(map(int, fields[4:]))
                if way_id <= 0 or way_id in pending:
                    raise ValueError("invalid or duplicate way ID")
                if not math.isfinite(width) or width <= 0:
                    raise ValueError("road width must be positive and finite")
                pending[way_id] = (number, width, fields[3], ids)
            else:
                raise ValueError("unsupported or malformed record")
        except ValueError as exc:
            raise ValueError(f"Native .ways line {number}: {exc}") from exc
    ways = []
    for way_id, (number, width, surface, ids) in pending.items():
        try:
            points = tuple(nodes[node_id] for node_id in ids)
        except KeyError as exc:
            raise ValueError(
                f"Native .ways line {number}: missing node {exc.args[0]}"
            ) from exc
        xs, zs = zip(*points)
        radius = width / 2
        bounds = (min(xs) - radius, min(zs) - radius,
                  max(xs) + radius, max(zs) + radius)
        ways.append(NativeWay(way_id, width, surface, ids, points, bounds))
    return NativeWays(tuple(ways), payload)


def load_native_ways(wrp: Path) -> NativeWays | None:
    """Load only the matching sidecar; absence is normal for legacy maps."""
    try:
        with wrp.with_suffix(".ways").open("rb") as stream:
            payload = stream.read(MAX_WAYS_BYTES + 1)
    except FileNotFoundError:
        return None
    return parse_native_ways(payload)
