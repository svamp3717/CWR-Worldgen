from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

from cwr_worldgen import stock_building_extensions as ext


def write_catalogue(path: Path, model: str, display_name: str = "My mod"):
    path.write_text(json.dumps({
        "schema": 5, "display_name": display_name,
        "categories": ["Residential"], "placements": ["Rural", "Urban", "Both"],
        "models": [{
            "model_path": model, "categories": ["Residential"], "placement": "Both",
            "reviewed": True, "width_m": 8, "length_m": 12, "height_m": 6,
            "origin_to_bottom_m": 1,
        }],
    }), encoding="utf-8")


def test_discovery_overrides_by_filename_and_adds_custom_presets(tmp_path):
    builtin_paths = ext._BUILTIN_STOCK_CATALOGUE_BY_PRESET
    builtin_options = ext._BUILTIN_STOCK_BUILDING_OPTIONS
    builtin = ext.STOCK_BUILDING_HAUS_ONLY_PRESET
    override = tmp_path / builtin_paths[builtin].name.upper()
    custom = tmp_path / "my mod.json"
    write_catalogue(override, "haus/new.p3d", "Replacement")
    write_catalogue(custom, "custom/house.p3d")
    paths, options, external, warnings = ext.discover_custom_building_presets(
        tmp_path, builtin_paths, builtin_options,
    )
    assert not warnings
    assert paths[builtin] == override
    assert dict(options)[builtin] == "Replacement"
    identifier, = external - {builtin}
    assert identifier.startswith("stock-custom-my-mod-")
    assert paths[identifier] == custom
    assert dict(options)[identifier] == "My mod (Custom)"
    assert len(paths) == len(builtin_paths) + 1


def test_invalid_override_preserves_builtin_and_reports_warning(tmp_path):
    builtin = ext.STOCK_BUILDING_HAUS_ONLY_PRESET
    path = ext._BUILTIN_STOCK_CATALOGUE_BY_PRESET[builtin]
    (tmp_path / path.name).write_text('{"schema": 5, "models": []}', encoding="utf-8")
    (tmp_path / "unrelated.json").write_text('{"other": true}', encoding="utf-8")
    paths, options, external, warnings = ext.discover_custom_building_presets(
        tmp_path, ext._BUILTIN_STOCK_CATALOGUE_BY_PRESET, ext._BUILTIN_STOCK_BUILDING_OPTIONS,
    )
    assert paths[builtin] == path
    assert not external
    assert len(warnings) == 2


def test_custom_catalogue_is_available_in_fresh_generator_process(tmp_path):
    write_catalogue(tmp_path / "my mod.json", "custom/house.p3d")
    override_name = ext._BUILTIN_STOCK_CATALOGUE_BY_PRESET[ext.STOCK_BUILDING_HAUS_ONLY_PRESET].name
    write_catalogue(tmp_path / override_name, "haus/new.p3d", "Replacement")
    env = dict(os.environ, CWR_WORLDGEN_BUILDING_PRESETS_DIR=str(tmp_path))
    code = r'''
from cwr_worldgen import generator, cli
from cwr_worldgen import stock_building_extensions as ext
from cwr_worldgen.multi_building_presets import (
    encode_building_presets, building_preset_ids, selected_building_jsons,
    PROCEDURAL_AUTO_PRESET,
)
from cwr_worldgen.building_preset_preview import stock_preview_models
from cwr_worldgen.stock_building_policy import StockBuildingLibrary

identifier, = [value for value in ext.STOCK_BUILDING_PRESETS if value.startswith("stock-custom-")]
assert identifier in cli.HOUSE_STYLE_PRESET_IDENTIFIERS
assert building_preset_ids(identifier) == (identifier,)
assert dict(ext.STOCK_BUILDING_OPTIONS)[identifier] == "My mod (Custom)"
assert selected_building_jsons(identifier) == ("building_presets/my mod.json",)
library = generator.ProceduralBuildingLibrary(world_name="test", house_style_preset=identifier)
assert isinstance(library, StockBuildingLibrary)
assert tuple(m.model_path for m in library.models) == ("custom\\house.p3d",)
assert stock_preview_models(identifier) == library.models
assert tuple(m.model_path for m in stock_preview_models(ext.STOCK_BUILDING_HAUS_ONLY_PRESET)) == ("haus\\new.p3d",)
mixed = encode_building_presets((identifier, PROCEDURAL_AUTO_PRESET))
assert set(building_preset_ids(mixed)) == {identifier, PROCEDURAL_AUTO_PRESET}
payload = {"spec": {"house_style_preset": mixed}}
before = generator.cache_key(ext._STOCK_PLACEMENT_CACHE_V96, payload)
path = ext._STOCK_CATALOGUE_BY_PRESET[identifier]
path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
after = generator.cache_key(ext._STOCK_PLACEMENT_CACHE_V96, payload)
assert before != after
'''
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                            text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
