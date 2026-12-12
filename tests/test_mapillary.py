from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from cwr_worldgen import mapillary as m
from cwr_worldgen.gui import build_fetch_command
from cwr_worldgen.milestone9 import _Milestone9PlayabilitySpec
from cwr_worldgen.normalization import NormalizationSpec, normalize_source_bundle, load_normalized_dataset
from cwr_worldgen.osm import (
    BboxProjection, OsmDataset, OsmPointFeature, OsmRaster, generate_world_objects,
    STOCK_STREET_BENCH_MODELS, STOCK_STREET_BIN_MODELS, parse_overpass_json,
)
from cwr_worldgen.source_pipeline import SourceFetchSpec, SourceRegridSpec, fetch_sources, regrid_sources


def vi(value):
    out = bytearray()
    while value >= 128:
        out.append((value & 127) | 128)
        value >>= 7
    out.append(value)
    return bytes(out)


def integer(field, value):
    return vi(field * 8) + vi(value)


def blob(field, value):
    if isinstance(value, str):
        value = value.encode()
    return vi(field * 8 + 2) + vi(len(value)) + value


def synthetic_tile(classes, *, extent=4096, pos=(1000, 1000), first_id=100):
    layer = blob(1, "point") + blob(3, "value") + blob(3, "id") + integer(5, extent) + integer(15, 2)
    for index, value in enumerate(classes):
        layer += blob(4, blob(1, value)) + blob(4, integer(5, first_id + index))
        feature = integer(1, first_id + index)
        feature += blob(2, b"".join(vi(i) for i in (0, 2*index, 1, 2*index+1)))
        feature += integer(3, 1)
        feature += blob(4, b"".join(vi(i) for i in (9, pos[0]*2, pos[1]*2)))
        layer += blob(2, feature)
    return blob(3, layer)


def test_decode_tile_whitelist_coordinates_and_gzip():
    data = synthetic_tile(["object--bench", "object--manhole", "object--sign--store",
                           "object--support--traffic-sign-frame", "object--mailbox"])
    rows = m.decode_tile(gzip.compress(data), 8192, 8192, (-1, -1, 1, 1))
    assert [row["kind"] for row in rows] == ["bench", "mailbox"]
    assert rows[0]["id"] == "100"
    assert rows[0]["lon"] > 0 and rows[0]["lat"] < 0
    assert math.isclose(rows[0]["lon"], 1000 / 4096 / 16384 * 360, abs_tol=1e-10)
    assert m.decode_tile(data, 8192, 8192, (0.01, 0.01, 0.02, 0.02)) == []


def test_tiles_cover_roads_not_whole_bbox():
    doc = {"elements": [{"type": "way", "tags": {"highway": "residential"},
                         "geometry": [{"lat": 0.05, "lon": 0.05}, {"lat": 0.05, "lon": 0.07}]}]}
    tiles = m.road_tiles((0, 0, 1, 1), doc)
    assert tiles
    assert len(tiles) < 30
    assert not m.road_tiles((0, 0, 1, 1), {"elements": []})


def test_cache_dedup_and_rate_limit(tmp_path):
    bbox = (-1, -1, 1, 1)
    tiles = [(8192, 8192), (8192, 8193), (8192, 8194)]
    data = synthetic_tile(["object--bench"])
    with patch.object(m, "road_tiles", return_value=tiles), patch.object(
        m, "download_tile", side_effect=[data, data, m.TileError("HTTP 429", stop=True)],
    ) as fetch:
        points, status = m.fetch_points(bbox, {}, tmp_path, token="secret")
        assert len(points) == 1
        assert status["status"] == "partial"
        assert status["completed_tile_count"] == 2
        assert fetch.call_count == 3
    with patch.object(m, "road_tiles", return_value=tiles), patch.object(
        m, "download_tile", return_value=data,
    ) as fetch:
        points, status = m.fetch_points(bbox, {}, tmp_path, token="secret")
        assert fetch.call_count == 1
        assert status["cached_tile_count"] == 2
        assert len(points) == 1
        assert status["status"] == "complete"


def test_rate_limit_stops_new_requests_but_reuses_cache(tmp_path):
    tiles = [(8192, y) for y in range(8192, 8196)]
    path = tmp_path / "point-v2" / "14" / "8192" / "8195.mvt"
    path.parent.mkdir(parents=True)
    path.write_bytes(synthetic_tile(["object--bench"]))
    with patch.object(m, "road_tiles", return_value=tiles), patch.object(
        m, "download_tile", side_effect=m.TileError("HTTP 429", stop=True),
    ) as fetch:
        points, status = m.fetch_points((-1,-1,1,1), {}, tmp_path, token="secret")
    assert fetch.call_count == 1
    assert len(points) == 1
    assert status["completed_tile_count"] == 1
    assert status["status"] == "partial"


def test_optional_gui_flag_and_no_secret_in_command():
    values = {"source_dir": "sources", "selection_mode": "bbox",
              "south": "0", "west": "0", "north": "1", "east": "1"}
    assert "--mapillary" not in build_fetch_command(values)
    command = build_fetch_command({**values, "mapillary": True})
    assert "--mapillary" in command
    assert "access_token" not in " ".join(command)


def test_session_token_is_not_serialized_in_gui_profiles():
    from types import SimpleNamespace
    from cwr_worldgen.gui import WorldgenGui

    secret = "test-token-not-for-profiles"
    owner = SimpleNamespace(
        vars={"mapillary": SimpleNamespace(get=lambda: True),
              "mapillary_refresh_tiles": SimpleNamespace(get=lambda: False)},
        _mapillary_token_var=SimpleNamespace(get=lambda: secret),
        asset_roots=[],
    )
    profile = WorldgenGui._profile_document(owner)
    assert profile["values"]["mapillary"] is True
    assert secret not in json.dumps(profile)


def test_raw_and_normalized_frozen_source_and_regrid(tmp_path):
    root = tmp_path / "source"
    elevation = root / "elevation" / "raw"
    elevation.mkdir(parents=True)
    with ZipFile(elevation / "N00E000.hgt.zip", "w") as archive:
        archive.writestr("N00E000.hgt", b"".join((72).to_bytes(2, "big", signed=True) for _ in range(9)))
    osm = root / "osm"
    osm.mkdir()
    raw = json.dumps({"elements": [
        {"type": "node", "id": 5, "lat": 0.005, "lon": 0.005,
         "tags": {"amenity": "bench"}},
    ]}).encode()
    (osm / "raw-overpass.json").write_bytes(raw)
    points = [{"id": "42", "kind": "waste_bin", "lat": 0.006, "lon": 0.006,
               "value": "object--trash-can"}]
    status = {"provider": "Mapillary", "status": "complete", "tile_count": 1,
              "completed_tile_count": 1, "features": 1, "failed_tiles": []}
    spec = SourceFetchSpec(source_dir=root, bbox=(0, 0, .01, .01),
                           cells=64, cell_size=50, dem_provider="hgt",
                           overture_buildings_enabled=False, mapillary_enabled=True)
    with patch.object(m, "fetch_points", return_value=(points, status)), patch.object(
        m, "read_model_overrides", return_value={},
    ):
        bundle = fetch_sources(spec)
    assert (osm / "raw-overpass.json").read_bytes() == raw
    assert bundle.osm_json_path.name == "worldgen-input.json"
    assert len(parse_overpass_json(bundle.osm_json_path.read_bytes()).mapped_street_furniture) == 2
    document = json.loads(bundle.manifest_path.read_text())
    assert document["mapillary"]["features"] == 1
    assert "attribution/MAPILLARY-ATTRIBUTION.txt" in document["files"]
    normalized = normalize_source_bundle(NormalizationSpec(source_dir=root))
    assert normalized.counts["mapped-street-furniture"] == 2
    dataset = load_normalized_dataset(normalized)
    assert [(p.tags["source"], p.tags["kind"]) for p in dataset.mapped_street_furniture] == [
        ("osm", "bench"), ("mapillary", "waste_bin"),
    ]
    cache = tmp_path / "parsed-cache"
    load_normalized_dataset(normalized, cache_dir=cache)
    cached = load_normalized_dataset(normalized, cache_dir=cache)
    assert cached.parsed_cache_hit and len(cached.mapped_street_furniture) == 2
    target = regrid_sources(SourceRegridSpec(source_dir=root, output_source_dir=tmp_path / "regrid", cell_size=25))
    assert target.osm_json_path.read_bytes() == bundle.osm_json_path.read_bytes()
    assert (target.root / "osm" / "raw-overpass.json").read_bytes() == raw
    assert json.loads(target.manifest_path.read_text())["mapillary"]["features"] == 1


def test_observed_furniture_placement_prioritizes_osm_and_skips_duplicate():
    projection = BboxProjection.create((0, 0, 1, 1), 200)
    features = tuple(
        OsmPointFeature(f"{source}/{index}", {"source": source, "kind": kind},
                        projection.to_latlon(position))
        for index, (source, kind, position) in enumerate((
            ("osm", "bench", (30, 30)),
            ("mapillary", "bench", (32, 31)),
            ("mapillary", "waste_bin", (90, 90)),
            ("mapillary", "mailbox", (150, 150)),
        ))
    )
    dataset = OsmDataset(source_generator="test", element_count=0, coastlines=(), water=(),
                         forests=(), farmland=(), urban=(), roads=(), mapped_street_furniture=features)
    raster = OsmRaster(cells=8, water=(False,)*64, forest=(False,)*64, farmland=(False,)*64,
                       urban=(False,)*64, roads=(False,)*64, buildings=(False,)*64,
                       high_resolution=8, coastline_seed_count=0)
    spec = _Milestone9PlayabilitySpec(
        name="mapillary_test", heightmap_path=Path("unused.png"), bbox=(0,0,1,1),
        cells=8, cell_size=25, max_road_objects=0, max_buildings=0, max_forest_objects=0,
        street_furniture_enabled=True, maximum_street_furniture_objects=100,
        rural_vegetation_enabled=False, meadow_grass_enabled=False, wetland_reeds_enabled=False,
        barriers_enabled=False, bridges_enabled=False, forest_undergrowth_enabled=False,
        forest_border_enabled=False, rocky_forest_fallback_enabled=False,
        steep_hill_bushes_enabled=False, strict_assets=False,
    )
    result = generate_world_objects(dataset, projection, raster, (5.0,)*64, spec,
                                    include_roads=False, building_placement_plans=())
    benches = [obj for obj in result.objects if obj.model_path in STOCK_STREET_BENCH_MODELS]
    bins = [obj for obj in result.objects if obj.model_path in STOCK_STREET_BIN_MODELS]
    assert len(benches) == 1 and len(bins) == 1
    assert math.isclose(benches[0].x, 30)
    assert math.isclose(bins[0].x, 90)
