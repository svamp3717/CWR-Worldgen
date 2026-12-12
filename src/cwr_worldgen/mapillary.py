# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional Mapillary point features, frozen alongside the OSM source bundle.

Only point features are requested, never images or the traffic-sign layer.
The small MVT decoder below supports the point subset of the Mapbox vector
tile specification without adding a native dependency to packaged builds.
"""
from __future__ import annotations

from collections import defaultdict
import gzip
import json
import math
import os
from pathlib import Path
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ZOOM = 14
TILE_COUNT = 1 << ZOOM
TILE_URL = "https://tiles.mapillary.com/maps/vtp/mly_map_feature_point/2"
TOKEN_ENV = "MAPILLARY_ACCESS_TOKEN"
# A conservative per-fetch ceiling; the service's own rate limit remains authoritative.
MAX_REQUESTS = 15000
MAX_TILE_BYTES = 16 * 1024 * 1024

POINT_CLASSES = {
    "object--bench": "bench",
    "object--street-light": "street_light",
    "object--trash-can": "waste_bin",
    "object--support--utility-pole": "power_pole",
    "object--support--pole": "pole",
    "object--mailbox": "mailbox",
    "object--bike-rack": "bike_rack",
    "object--fire-hydrant": "fire_hydrant",
    "object--junction-box": "junction_box",
    "object--phone-booth": "phone_booth",
    "object--parking-meter": "parking_meter",
    "object--cctv-camera": "cctv_camera",
}
OSM_CLASSES = {
    ("amenity", "bench"): "bench",
    ("amenity", "waste_basket"): "waste_bin",
    ("amenity", "waste_disposal"): "waste_bin",
    ("highway", "street_lamp"): "street_light",
    ("power", "pole"): "power_pole",
    ("man_made", "pole"): "pole",
    ("amenity", "post_box"): "mailbox",
    ("amenity", "bicycle_parking"): "bike_rack",
    ("emergency", "fire_hydrant"): "fire_hydrant",
    ("man_made", "street_cabinet"): "junction_box",
    ("amenity", "telephone"): "phone_booth",
    ("man_made", "surveillance"): "cctv_camera",
}


def _varint(data, i):
    result = 0
    for shift in range(0, 70, 7):
        if i >= len(data):
            raise ValueError("truncated MVT varint")
        value = data[i]
        i += 1
        result |= (value & 127) << shift
        if not value & 128:
            return result, i
    raise ValueError("oversized MVT varint")


def _fields(data):
    i = 0
    while i < len(data):
        tag, i = _varint(data, i)
        field, wire = tag >> 3, tag & 7
        if not field:
            raise ValueError("invalid MVT field")
        if wire == 0:
            value, i = _varint(data, i)
        elif wire in (1, 2, 5):
            if wire == 2:
                length, i = _varint(data, i)
            else:
                length = 8 if wire == 1 else 4
            if length > len(data) - i:
                raise ValueError("truncated MVT field")
            value = data[i:i + length]
            i += length
        else:
            raise ValueError("unsupported MVT wire type")
        yield field, value


def _packed(data):
    if isinstance(data, int):
        return [data]
    i = 0
    out = []
    while i < len(data):
        value, i = _varint(data, i)
        out.append(value)
    return out


def _zigzag(n):
    return (n >> 1) ^ -(n & 1)


def _value(data):
    for field, value in _fields(data):
        if field == 1 and isinstance(value, bytes):
            return value.decode("utf-8")
        if field in (4, 5, 6, 7) and isinstance(value, int):
            return _zigzag(value) if field == 6 else value
    return None


def _tile_xy(lat, lon):
    lat = min(85.05112878, max(-85.05112878, lat))
    return ((lon + 180.0) / 360.0 * TILE_COUNT,
            (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * TILE_COUNT)


def _tile_range(bbox):
    south, west, north, east = bbox
    x0, y0 = _tile_xy(north, west)
    x1, y1 = _tile_xy(south, east)
    return (max(0, math.floor(x0)), max(0, math.floor(y0)),
            min(TILE_COUNT - 1, math.floor(x1)), min(TILE_COUNT - 1, math.floor(y1)))


def road_tiles(bbox, osm_document):
    """Tiles intersecting road segments plus one adjacent tile for road margins.

    This includes rural roads. If OSM has no roads, return no requests rather
    than download a potentially huge empty region. Clip all requests to bbox.
    """
    bounds = _tile_range(bbox)
    chosen = set()
    for element in osm_document.get("elements", ()):
        if not isinstance(element, dict):
            continue
        tags = element.get("tags") or {}
        if element.get("type") != "way" or not tags.get("highway"):
            continue
        if tags.get("highway") in {"proposed", "construction", "raceway"}:
            continue
        points = element.get("geometry", ())
        previous = None
        for point in points:
            try:
                current = _tile_xy(float(point["lat"]), float(point["lon"]))
                if not all(math.isfinite(v) for v in current):
                    raise ValueError
            except (KeyError, ValueError, TypeError):
                previous = None
                continue
            start = previous or current
            previous = current
            x0 = max(bounds[0], math.floor(min(start[0], current[0])) - 1)
            y0 = max(bounds[1], math.floor(min(start[1], current[1])) - 1)
            x1 = min(bounds[2], math.floor(max(start[0], current[0])) + 1)
            y1 = min(bounds[3], math.floor(max(start[1], current[1])) + 1)
            for x in range(x0, x1 + 1):
                for y in range(y0, y1 + 1):
                    chosen.add((x, y))
    return sorted(chosen)


def decode_tile(data: bytes, x: int, y: int, bbox):
    """Decode whitelisted point features, clipping even buffered tile geometry."""
    if data.startswith(b"\x1f\x8b"):
        import io
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
            data = stream.read(MAX_TILE_BYTES + 1)
    if len(data) > MAX_TILE_BYTES:
        raise ValueError("Mapillary tile exceeds decode limit")
    south, west, north, east = bbox
    result = []
    for field, layer in _fields(data):
        if field != 3 or not isinstance(layer, bytes):
            continue
        name, extent, keys, values, features = "", 4096, [], [], []
        for tag, value in _fields(layer):
            if tag == 1:
                name = value.decode("utf-8")
            elif tag == 2:
                features.append(value)
            elif tag == 3:
                keys.append(value.decode("utf-8"))
            elif tag == 4:
                values.append(_value(value))
            elif tag == 5:
                extent = int(value)
        if name != "point" or extent <= 0:
            continue
        for raw in features:
            fid, geom_type, tags, geometry = None, 0, [], []
            for tag, value in _fields(raw):
                if tag == 1:
                    fid = value
                elif tag == 2:
                    tags.extend(_packed(value))
                elif tag == 3:
                    geom_type = value
                elif tag == 4:
                    geometry.extend(_packed(value))
            if geom_type != 1 or len(tags) % 2:
                continue
            if any(k >= len(keys) or v >= len(values) for k, v in zip(tags[::2], tags[1::2])):
                continue
            properties = {keys[k]: values[v] for k, v in zip(tags[::2], tags[1::2])}
            object_class = properties.get("value")
            kind = POINT_CLASSES.get(object_class)
            identity = properties.get("id", fid)
            if not kind or identity is None or not geometry or geometry[0] != 9 or len(geometry) != 3:
                continue
            fx, fy = _zigzag(geometry[1]), _zigzag(geometry[2])
            lon = (x + fx / extent) / TILE_COUNT * 360 - 180
            lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y + fy / extent) / TILE_COUNT))))
            if not (south <= lat <= north and west <= lon <= east):
                continue
            result.append({"id": str(identity), "kind": kind, "value": object_class,
                           "lat": lat, "lon": lon,
                           "first_seen_at": properties.get("first_seen_at"),
                           "last_seen_at": properties.get("last_seen_at")})
    return result


class TileError(RuntimeError):
    def __init__(self, message, stop=False):
        super().__init__(message)
        self.stop = stop


def download_tile(x, y, token):
    url = f"{TILE_URL}/{ZOOM}/{x}/{y}?" + urlencode({"access_token": token})
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "CWR-Worldgen/Mapillary", "Accept": "application/vnd.mapbox-vector-tile"})
            with urlopen(request, timeout=20) as response:
                data = response.read(MAX_TILE_BYTES + 1)
            if len(data) > MAX_TILE_BYTES:
                raise TileError("tile exceeds download limit")
            return data
        except HTTPError as exc:
            if exc.code in (401, 403, 429):
                raise TileError(f"HTTP {exc.code}: authentication or service limit", stop=True) from None
            if exc.code == 204:
                return b""
            if exc.code not in (408, 500, 502, 503, 504) or attempt == 2:
                raise TileError(f"HTTP {exc.code}") from None
        except (URLError, TimeoutError, OSError):
            if attempt == 2:
                raise TileError("network request failed") from None
        time.sleep(2 ** attempt)
    raise TileError("network request failed")


def _write_cache(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".tile-")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def fetch_points(bbox, osm_document, cache_dir: Path, *, token=None,
                 refresh=False, progress=lambda _message: None):
    tiles = road_tiles(bbox, osm_document)
    token = token or os.environ.get(TOKEN_ENV, "").strip()
    features, failures = {}, []
    completed = cached = requests = 0
    stop = None
    for i, (x, y) in enumerate(tiles):
        path = cache_dir / "point-v2" / str(ZOOM) / str(x) / f"{y}.mvt"
        if i == 0 or i % max(1, len(tiles) // 50) == 0:
            progress(f"Mapillary point tiles {i}/{len(tiles)} ({cached} cached)")
        if path.is_file() and not refresh:
            try:
                rows = decode_tile(path.read_bytes(), x, y, bbox)
                cached += 1
                completed += 1
                for row in rows:
                    features.setdefault((row["kind"], row["id"]), row)
                continue
            except (OSError, ValueError, TypeError):
                pass
        if stop or not token or requests >= MAX_REQUESTS:
            failures.append([x, y])
            stop = stop or ("missing access token" if not token else "per-fetch request budget reached")
            continue
        try:
            requests += 1
            data = download_tile(x, y, token)
            rows = decode_tile(data, x, y, bbox)
            _write_cache(path, data)
            completed += 1
            for row in rows:
                features.setdefault((row["kind"], row["id"]), row)
        except (TileError, ValueError, TypeError, OSError) as exc:
            failures.append([x, y])
            if isinstance(exc, TileError) and exc.stop:
                stop = str(exc)
    status = "complete" if not failures else "partial" if completed else "unavailable"
    return sorted(features.values(), key=lambda row: (row["kind"], row["id"])), {
        "provider": "Mapillary", "url": "https://www.mapillary.com/",
        "status": status, "tile_count": len(tiles), "completed_tile_count": completed,
        "cached_tile_count": cached, "failed_tiles": failures,
        "features": len(features), "reason": stop or ("some tiles failed" if failures else ""),
        "coverage": "OSM road tiles and adjacent tiles, not a guarantee of observations",
    }


def osm_kind(tags):
    return next((kind for (key, value), kind in OSM_CLASSES.items()
                 if tags.get(key) == value), None)


class PointIndex:
    """Small world-coordinate spatial index for class-specific or general proximity."""
    def __init__(self, bucket_size=16.0):
        self.size = bucket_size
        self.buckets = defaultdict(list)

    def add(self, kind, x, z):
        self.buckets[(math.floor(x / self.size), math.floor(z / self.size))].append((kind, x, z))

    def near(self, kind, x, z, distance):
        for ix in range(math.floor((x-distance)/self.size), math.floor((x+distance)/self.size)+1):
            for iz in range(math.floor((z-distance)/self.size), math.floor((z+distance)/self.size)+1):
                for other, ox, oz in self.buckets.get((ix, iz), ()):
                    if (kind is None or kind == other) and (x-ox)**2 + (z-oz)**2 <= distance**2:
                        return True
        return False


def read_model_overrides():
    """Optional model paths for furniture not available in vanilla CWA/OFP.

    Resolve against the same storage base as the application, then freeze the
    mapping in the source snapshot so offline builds remain deterministic.
    """
    from .gui_entry import storage_base_dir
    path = storage_base_dir() / "mapillary_models.json"
    if not path.is_file():
        return {}
    try:
        document = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(document, dict):
            raise ValueError("expected an object of furniture kind to P3D path")
        result = {}
        for kind, raw in document.items():
            if kind not in POINT_CLASSES.values():
                raise ValueError(f"unsupported furniture kind: {kind}")
            if not isinstance(raw, str):
                raise ValueError(f"{kind}: expected a P3D path string")
            model = raw.strip().replace("/", "\\")
            model.encode("ascii")
            if (not model.casefold().endswith(".p3d") or ":" in model or
                    any(part in {"", ".", ".."} for part in model.split("\\"))):
                raise ValueError(f"{kind}: expected a relative addon P3D path")
            result[kind] = model
        return result
    except (OSError, ValueError, UnicodeError) as exc:
        raise ValueError(f"Invalid Mapillary model mapping {path.name}: {exc}") from exc


def furniture_features(document):
    """Return OSM furniture first, then Mapillary features, retaining provenance."""
    # Do not change legacy OSM-only worlds: this is an optional enrichment pass.
    if "cwr_mapillary_points" not in document:
        return ()
    rows = []
    models = document.get("cwr_mapillary_models", {})
    for element in document.get("elements", ()):
        if not isinstance(element, dict):
            continue
        tags = element.get("tags") or {}
        kind = osm_kind(tags)
        # Native OSM power-pole placement is already handled by Worldgen.
        if element.get("type") == "node" and kind:
            try:
                lat, lon = float(element["lat"]), float(element["lon"])
            except (KeyError, ValueError, TypeError):
                continue
            rows.append({"source": "osm", "id": str(element.get("id")), "kind": kind,
                         "lat": lat, "lon": lon})
    for row in document["cwr_mapillary_points"]:
        if isinstance(row, dict) and row.get("kind") in POINT_CLASSES.values():
            rows.append({**row, "source": "mapillary"})
    return tuple(sorted(
        ({**row, "model": models.get(row["kind"], "")} for row in rows),
        key=lambda row: (row["source"] != "osm", row["kind"], str(row["id"])),
    ))
