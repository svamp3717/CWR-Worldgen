from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cwr_worldgen.gui import (
    WIZARD_STEPS,
    FROZEN_CLI_MARKER,
    APPEARANCE_PRESETS,
    GROUND_TEXTURE_OPTIONS,
    VEGETATION_OPTIONS,
    VEGETATION_EVERON,
    VEGETATION_NONE,
    VEGETATION_KOLGUJEV,
    VEGETATION_MALDEN,
    VEGETATION_RESISTANCE_LEAF,
    VEGETATION_RESISTANCE_PINE,
    VEGETATION_VIETNAM,
    HOUSE_STYLE_AUTO_LABEL,
    HOUSE_STYLE_PRESET_LABELS,
    RECOMMENDED_APPEARANCE_PRESET,
    RESISTANCE_APPEARANCE_PRESET,
    PINE_NOGOVA_APPEARANCE_PRESET,
    NOGOVA_FOREST_BLOCK_MODEL,
    NOGOVA_FOREST_STEEP_MODEL,
    NOGOVA_PINE_FOREST_BLOCK_MODEL,
    NOGOVA_PINE_FOREST_STEEP_MODEL,
    NOGOVA_LEAF_SINGLE_TREE_MODEL,
    NOGOVA_PINE_SINGLE_TREE_MODEL,
    KOLGUJEV_FOREST_BLOCK_MODEL,
    KOLGUJEV_FOREST_STEEP_MODEL,
    KOLGUJEV_SINGLE_TREE_MODEL,
    VIETNAM_FOREST_BLOCK_MODEL,
    VIETNAM_FOREST_STEEP_MODEL,
    VIETNAM_SINGLE_TREE_MODEL,
    WorldgenGui,
    application_base_dir,
    build_fetch_command,
    cli_command_prefix,
    build_gui_osm_asset_mapping_document,
    build_milestone9_command,
    build_wizard_pipeline_commands,
    default_gui_path,
    default_gui_values,
    defaults_with_recent_source,
    existing_source_preview_path,
    format_wizard_world_size,
    gui_house_style_preset_identifier,
    increment_trailing_number,
    main as gui_main,
    load_gui_state,
    quote_command,
    resolve_gui_appearance_values,
    resolve_gui_path,
    save_gui_state,
    slugify_world_name,
    suggested_world_values,
    validate_wizard_step,
    write_gui_osm_asset_mapping,
)


class FrozenGuiDispatchTests(unittest.TestCase):
    def test_frozen_cli_prefix_reenters_executable_without_python_dash_m(self) -> None:
        with (
            patch("cwr_worldgen.gui.sys.executable", r"C:\\Worldgen\\cwr-worldgen-gui.exe"),
            patch("cwr_worldgen.gui.sys.frozen", True, create=True),
        ):
            self.assertEqual(
                cli_command_prefix(),
                [r"C:\\Worldgen\\cwr-worldgen-gui.exe", FROZEN_CLI_MARKER],
            )
            command = build_milestone9_command({
                "source_dir": "source",
                "output": "build",
                "name": "map",
                "display_name": "Map",
            })
            self.assertEqual(command[:3], [r"C:\\Worldgen\\cwr-worldgen-gui.exe", FROZEN_CLI_MARKER, "milestone9"])
            self.assertNotIn("-m", command[:4])

    def test_explicit_python_launcher_stays_compatible_with_source_mode(self) -> None:
        self.assertEqual(cli_command_prefix("python"), ["python", "-m", "cwr_worldgen"])

    def test_frozen_defaults_and_relative_paths_live_beside_executable(self) -> None:
        with TemporaryDirectory() as temporary:
            app_dir = Path(temporary).resolve()
            executable = app_dir / "CWR-Worldgen.exe"
            with (
                patch("cwr_worldgen.gui.sys.executable", str(executable)),
                patch("cwr_worldgen.gui.sys.frozen", True, create=True),
            ):
                self.assertEqual(application_base_dir(), app_dir)
                self.assertEqual(resolve_gui_path("relative-output"), app_dir / "relative-output")
                self.assertEqual(default_gui_path(Path("build") / "map"), str(app_dir / "build" / "map"))
                defaults = default_gui_values()
                self.assertEqual(defaults["output"], str(app_dir / "build" / "my_world"))
                self.assertEqual(defaults["source_dir"], str(app_dir / "source-data" / "my_world"))
                suggested = suggested_world_values(
                    "Stockholm Test", source_mode="new", source_dir=str(app_dir / "unused")
                )
                self.assertEqual(suggested["output"], str(app_dir / "build" / "stockholm_test"))
                self.assertEqual(suggested["source_dir"], str(app_dir / "source-data" / "stockholm_test"))

    def test_private_frozen_marker_dispatches_to_cli_without_opening_gui(self) -> None:
        with patch("cwr_worldgen.cli.main", return_value=23) as cli_main:
            result = gui_main([FROZEN_CLI_MARKER, "inspect-sources", "--source-dir", "bundle"])
        self.assertEqual(result, 23)
        cli_main.assert_called_once_with(["inspect-sources", "--source-dir", "bundle"])


class DeployControlStateTests(unittest.TestCase):
    class _Var:
        def __init__(self, value: bool) -> None:
            self.value = value

        def get(self) -> bool:
            return self.value

    class _Widget:
        def __init__(self) -> None:
            self.state = ""

        def configure(self, *, state: str) -> None:
            self.state = state

    def test_deploy_folder_picker_tracks_copy_checkbox(self) -> None:
        enabled = self._Var(False)
        entry = self._Widget()
        button = self._Widget()
        fake_gui = type("FakeGui", (), {})()
        fake_gui.vars = {"deploy_to_mod_folder": enabled}
        fake_gui.entry_widgets = {"deploy_mod_dir": entry}
        fake_gui.browse_buttons = {"deploy_mod_dir": button}

        WorldgenGui._update_deploy_controls(fake_gui)
        self.assertEqual(entry.state, "disabled")
        self.assertEqual(button.state, "disabled")

        enabled.value = True
        WorldgenGui._update_deploy_controls(fake_gui)
        self.assertEqual(entry.state, "normal")
        self.assertEqual(button.state, "normal")


class NoneAppearancePresetTests(unittest.TestCase):
    @staticmethod
    def _last_option_value(command: list[str], option: str) -> str | None:
        indices = [index for index, value in enumerate(command) if value == option]
        if not indices:
            return None
        index = indices[-1]
        return command[index + 1] if index + 1 < len(command) else None

    def test_terrain_none_is_exposed_and_passed_to_cli(self) -> None:
        values = default_gui_values()
        values["ground_textures"] = "none"
        resolved = resolve_gui_appearance_values(values)
        self.assertEqual(resolved["ground_textures"], "none")
        command = build_milestone9_command(values, python="python")
        self.assertEqual(self._last_option_value(command, "--ground-textures"), "none")

    def test_vegetation_none_overrides_advanced_reenable_attempts(self) -> None:
        values = default_gui_values()
        values["vegetation_style"] = VEGETATION_NONE
        values["advanced_args"] = (
            "--max-forest-objects 123 --max-mapped-tree-objects 456 "
            "--max-rural-vegetation-objects 789"
        )
        resolved = resolve_gui_appearance_values(values)
        self.assertEqual(resolved["vegetation_style"], VEGETATION_NONE)

        command = build_milestone9_command(values, python="python")
        for option in (
            "--max-forest-objects",
            "--max-mapped-tree-objects",
            "--max-rural-vegetation-objects",
            "--max-meadow-grass-objects",
            "--max-wetland-reed-objects",
            "--max-rocky-forest-objects",
        ):
            self.assertEqual(self._last_option_value(command, option), "0")
        for flag in (
            "--no-forest-clusters",
            "--no-severe-hill-forest-fallback",
            "--no-forest-undergrowth",
            "--no-steep-hill-bushes",
            "--no-forest-borders",
            "--no-forest-single-trees",
            "--no-ditch-grass",
            "--no-rural-vegetation",
            "--no-meadow-grass",
            "--no-wetland-reeds",
            "--no-rocky-forest-fallback",
        ):
            self.assertIn(flag, command)


class GuiCommandTests(unittest.TestCase):
    def test_build_command_contains_repeatable_asset_roots_and_flags(self) -> None:
        command = build_milestone9_command({
            "source_dir": "source-data/map",
            "output": "build/map",
            "name": "cwr_map",
            "display_name": "Map",
            "profile": "cwr-ce",
            "ground_textures": "everon",
            "forest_profile": "everon",
            "pbo_backend": "poseidon",
            "poseidon_tools": "C:/tools/PoseidonTools.exe",
            "asset_roots": ["DTA_unpacked", "O.pbo"],
            "strict_assets": True,
            "forest_individual_objects_only": True,
            "forest_clusters": True,
            "forest_undergrowth": False,
            "overture_buildings": False,
            "rocky_forest_rocks_per_patch": "4",
            "rocky_forest_spread": "16",
            "lake_shore_smoothing_cells": "10",
            "lake_shore_max_slope": "7.5",
            "building_ground_clearance": "0.10",
            "building_foundation_depth": "0.50",
            "procedural_building_interiors": True,
            "advanced_args": "--max-barrier-objects 123",
        }, python="python")
        self.assertEqual(command[:4], ["python", "-m", "cwr_worldgen", "milestone9"])
        self.assertEqual(command.count("--asset-root"), 2)
        self.assertIn("--strict-assets", command)
        self.assertIn("--replace-forest-polygons-with-clusters", command)
        self.assertIn("--pbo-backend", command)
        self.assertIn("poseidon", command)
        self.assertIn("--poseidon-tools", command)
        self.assertIn("--no-forest-undergrowth", command)
        self.assertIn("--no-overture-buildings", command)
        self.assertIn("--rocky-forest-rocks-per-patch", command)
        self.assertIn("--rocky-forest-spread", command)
        self.assertIn("--lake-shore-smoothing-cells", command)
        self.assertIn("--lake-shore-max-slope", command)
        self.assertIn("--building-ground-clearance", command)
        self.assertIn("--building-foundation-depth", command)
        self.assertIn("--procedural-building-interiors", command)
        self.assertNotIn("--no-forest-clusters", command)
        self.assertNotIn("--verify-regeneration", command)
        self.assertEqual(command[-2:], ["--max-barrier-objects", "123"])

    def test_building_preset_defaults_to_area_country_auto_detection(self) -> None:
        values = default_gui_values()
        self.assertEqual(values["house_style_preset"], HOUSE_STYLE_AUTO_LABEL)
        self.assertEqual(len(HOUSE_STYLE_PRESET_LABELS), 25)
        command = build_milestone9_command(values, python="python")
        index = command.index("--house-style-preset")
        self.assertEqual(command[index + 1], "auto")

    def test_building_preset_dropdown_can_override_detected_region(self) -> None:
        values = default_gui_values()
        east_asia_label = next(label for label in HOUSE_STYLE_PRESET_LABELS if "East Asia" in label)
        values["house_style_preset"] = east_asia_label
        self.assertEqual(gui_house_style_preset_identifier(east_asia_label), "east_asia")
        command = build_milestone9_command(values, python="python")
        index = command.index("--house-style-preset")
        self.assertEqual(command[index + 1], "east_asia")

    def test_build_command_accepts_desert_ground_texture_profile(self) -> None:
        values = default_gui_values()
        values["ground_textures"] = "desert"
        command = build_milestone9_command(values, python="python")
        self.assertIn("--ground-textures", command)
        self.assertEqual(command[command.index("--ground-textures") + 1], "desert")

    def test_ground_and_vegetation_selectors_are_independent_by_default(self) -> None:
        values = default_gui_values()
        self.assertEqual(values["profile"], "cwa")
        self.assertEqual(values["ground_textures"], "nogova")
        self.assertEqual(values["vegetation_style"], VEGETATION_EVERON)
        self.assertEqual(
            GROUND_TEXTURE_OPTIONS,
            ("nogova", "kolgujev", "malden", "everon", "desert", "generated", "none"),
        )
        self.assertEqual(
            VEGETATION_OPTIONS,
            (
                VEGETATION_EVERON,
                VEGETATION_KOLGUJEV,
                VEGETATION_MALDEN,
                VEGETATION_RESISTANCE_LEAF,
                VEGETATION_RESISTANCE_PINE,
                VEGETATION_VIETNAM,
                VEGETATION_NONE,
            ),
        )

    def test_kolgujev_ground_and_vegetation_use_cain_profile(self) -> None:
        values = default_gui_values()
        values["ground_textures"] = "kolgujev"
        values["vegetation_style"] = VEGETATION_KOLGUJEV

        command = build_milestone9_command(values, python="python")

        self.assertEqual(
            command[command.index("--ground-textures") + 1],
            "kolgujev",
        )
        self.assertEqual(
            command[command.index("--forest-profile") + 1],
            "kolgujev",
        )
        self.assertEqual(
            command[command.index("--forest-single-tree-model") + 1],
            KOLGUJEV_SINGLE_TREE_MODEL,
        )
        self.assertEqual(command[-4:], [
            "--forest-block-model", KOLGUJEV_FOREST_BLOCK_MODEL,
            "--forest-steep-model", KOLGUJEV_FOREST_STEEP_MODEL,
        ])

    def test_kolgujev_vegetation_does_not_change_selected_ground_texture(self) -> None:
        values = default_gui_values()
        values["ground_textures"] = "nogova"
        values["vegetation_style"] = VEGETATION_KOLGUJEV

        command = build_milestone9_command(values, python="python")

        self.assertEqual(command[command.index("--ground-textures") + 1], "nogova")
        self.assertEqual(command[command.index("--forest-profile") + 1], "kolgujev")

    def test_vietnam_ia_drang_vegetation_uses_seb_jungle_family(self) -> None:
        values = default_gui_values()
        values["ground_textures"] = "generated"
        values["vegetation_style"] = VEGETATION_VIETNAM
        values["advanced_args"] = "--forest-block-model custom-block.p3d"

        command = build_milestone9_command(values, python="python")

        self.assertEqual(
            command[command.index("--ground-textures") + 1],
            "generated",
        )
        self.assertEqual(
            command[command.index("--forest-profile") + 1],
            "vietnam",
        )
        self.assertEqual(
            command[command.index("--forest-single-tree-model") + 1],
            VIETNAM_SINGLE_TREE_MODEL,
        )
        self.assertEqual(command[-4:], [
            "--forest-block-model", VIETNAM_FOREST_BLOCK_MODEL,
            "--forest-steep-model", VIETNAM_FOREST_STEEP_MODEL,
        ])
        self.assertIn("sebnam_obj.pbo", VEGETATION_VIETNAM)

    def test_nogova_ground_can_be_combined_with_malden_vegetation(self) -> None:
        values = default_gui_values()
        values["ground_textures"] = "nogova"
        values["vegetation_style"] = VEGETATION_MALDEN

        command = build_milestone9_command(values, python="python")

        self.assertEqual(command[command.index("--ground-textures") + 1], "nogova")
        self.assertEqual(command[command.index("--forest-profile") + 1], "malden")
        self.assertEqual(
            command[command.index("--forest-single-tree-model") + 1],
            r"data3d\str_fikovnik.p3d",
        )

    def test_legacy_appearance_profile_migrates_to_split_selectors(self) -> None:
        resolved = resolve_gui_appearance_values({
            "appearance_preset": "Malden classic",
        })
        self.assertEqual(resolved["ground_textures"], "malden")
        self.assertEqual(resolved["vegetation_style"], VEGETATION_MALDEN)
        self.assertEqual(resolved["forest_profile"], "malden")

        resolved = resolve_gui_appearance_values({
            "appearance_preset": PINE_NOGOVA_APPEARANCE_PRESET,
        })
        self.assertEqual(resolved["ground_textures"], "nogova")
        self.assertEqual(resolved["vegetation_style"], VEGETATION_RESISTANCE_PINE)
        self.assertEqual(resolved["forest_profile"], "everon")
        self.assertEqual(
            resolved["forest_single_tree_model"],
            NOGOVA_PINE_SINGLE_TREE_MODEL,
        )

    def test_malden_classic_selects_malden_ground_and_forest_profiles(self) -> None:
        class Var:
            def __init__(self, value):
                self.value = value

            def get(self):
                return self.value

            def set(self, value):
                self.value = value

        fake = type("FakeGui", (), {})()
        fake._preset_guard = False
        fake.vars = {
            "appearance_preset": Var("Malden classic"),
            "ground_textures": Var("everon"),
            "forest_profile": Var("everon"),
            "forest_single_tree_model": Var(r"data3d\str smrk_medium.p3d"),
        }

        WorldgenGui._apply_appearance_preset(fake)

        self.assertEqual(fake.vars["ground_textures"].get(), "malden")
        self.assertEqual(fake.vars["forest_profile"].get(), "malden")
        self.assertEqual(
            fake.vars["forest_single_tree_model"].get(),
            r"data3d\str_fikovnik.p3d",
        )

    def test_everon_classic_keeps_matching_modern_profile_pair(self) -> None:
        class Var:
            def __init__(self, value):
                self.value = value

            def get(self):
                return self.value

            def set(self, value):
                self.value = value

        fake = type("FakeGui", (), {})()
        fake._preset_guard = False
        fake.vars = {
            "appearance_preset": Var("Everon classic"),
            "ground_textures": Var("malden"),
            "forest_profile": Var("malden"),
            "forest_single_tree_model": Var(r"data3d\str_fikovnik.p3d"),
        }

        WorldgenGui._apply_appearance_preset(fake)

        self.assertEqual(fake.vars["ground_textures"].get(), "everon")
        self.assertEqual(fake.vars["forest_profile"].get(), "everon")
        self.assertEqual(
            fake.vars["forest_single_tree_model"].get(),
            r"data3d\str smrk_medium.p3d",
        )

    def test_debug_vegetation_presets_are_removed(self) -> None:
        labels = {preset.casefold() for preset in APPEARANCE_PRESETS}
        self.assertFalse(any("safe bushes" in preset for preset in labels))
        self.assertFalse(any("diagnostic" in preset for preset in labels))

    def test_obsolete_terrainfit_test_preset_is_removed(self) -> None:
        self.assertFalse(any("terrain-fit" in preset.casefold() for preset in APPEARANCE_PRESETS))
        self.assertFalse(any("10m" in preset.casefold() for preset in APPEARANCE_PRESETS))

    def test_recommended_preset_keeps_everon_forest_models(self) -> None:
        values = default_gui_values()
        command = build_milestone9_command(values, python="python")
        self.assertNotIn("--forest-block-model", command)
        self.assertNotIn("--forest-steep-model", command)

    def test_pine_nogova_preset_uses_conifer_polygon_models(self) -> None:
        values = default_gui_values()
        values["vegetation_style"] = VEGETATION_RESISTANCE_PINE
        values["forest_polygon_sink_fraction"] = "0.25"
        values["advanced_args"] = "--forest-block-model custom-block.p3d"
        command = build_milestone9_command(values, python="python")
        self.assertEqual(command[-4:], [
            "--forest-block-model", NOGOVA_PINE_FOREST_BLOCK_MODEL,
            "--forest-steep-model", NOGOVA_PINE_FOREST_STEEP_MODEL,
        ])
        self.assertEqual(command.count("--forest-single-tree-model"), 1)
        self.assertEqual(command.count("--forest-polygon-sink-fraction"), 1)
        self.assertEqual(
            command[command.index("--forest-polygon-sink-fraction") + 1], "0.25"
        )
        self.assertEqual(NOGOVA_PINE_FOREST_BLOCK_MODEL, r"o\tree\les_nw_jehl_T1.p3d")
        self.assertEqual(NOGOVA_PINE_FOREST_STEEP_MODEL, r"o\tree\les_nw_jehl_trojuhelnik.p3d")

    def test_resistance_pine_vegetation_does_not_change_ground_texture(self) -> None:
        values = default_gui_values()
        values["ground_textures"] = "malden"
        values["vegetation_style"] = VEGETATION_RESISTANCE_PINE

        command = build_milestone9_command(values, python="python")

        self.assertEqual(command[command.index("--ground-textures") + 1], "malden")
        self.assertEqual(command[command.index("--forest-profile") + 1], "everon")
        self.assertEqual(
            command[command.index("--forest-single-tree-model") + 1],
            NOGOVA_PINE_SINGLE_TREE_MODEL,
        )
        self.assertEqual(command[-4:], [
            "--forest-block-model", NOGOVA_PINE_FOREST_BLOCK_MODEL,
            "--forest-steep-model", NOGOVA_PINE_FOREST_STEEP_MODEL,
        ])

    def test_resistance_preset_overrides_forest_geometry_after_advanced_args(self) -> None:
        values = default_gui_values()
        values["vegetation_style"] = VEGETATION_RESISTANCE_LEAF
        values["forest_polygon_sink_fraction"] = "0.75"
        values["advanced_args"] = "--forest-block-model custom-block.p3d"
        command = build_milestone9_command(values, python="python")
        self.assertEqual(command[-4:], [
            "--forest-block-model", NOGOVA_FOREST_BLOCK_MODEL,
            "--forest-steep-model", NOGOVA_FOREST_STEEP_MODEL,
        ])
        self.assertEqual(command.count("--forest-single-tree-model"), 1)
        self.assertEqual(command.count("--forest-polygon-sink-fraction"), 1)
        self.assertEqual(
            command[command.index("--forest-polygon-sink-fraction") + 1], "0.75"
        )
        self.assertNotIn("--forest-block-max-burial", command)
        self.assertNotIn("--forest-steep-max-burial", command)

    def test_overture_checkbox_describes_download_and_merge(self) -> None:
        gui_source = (
            Path(__file__).resolve().parents[1] / "src" / "cwr_worldgen" / "gui.py"
        ).read_text(encoding="utf-8")
        source_page = gui_source.split("    def _build_source_page(", 1)[1].split("\n    def ", 1)[0]
        self.assertIn('text="Download/merge Overture building data"', source_page)
        self.assertIn('self._var("overture_buildings", True, boolean=True)', source_page)
        self.assertIn('text="Download Mapillary street furniture (optional)"', source_page)
        self.assertIn('self._var("mapillary", False, boolean=True)', source_page)
        self.assertIn('text="Refresh cached Mapillary tiles"', source_page)
        self.assertTrue(default_gui_values()["overture_buildings"])
        self.assertFalse(default_gui_values()["mapillary"])

    def test_procedural_building_interiors_are_opt_in(self) -> None:
        values = default_gui_values()
        self.assertFalse(values["procedural_building_interiors"])
        self.assertNotIn(
            "--procedural-building-interiors",
            build_milestone9_command(values, python="python"),
        )
        values["procedural_building_interiors"] = True
        self.assertIn(
            "--procedural-building-interiors",
            build_milestone9_command(values, python="python"),
        )

    def test_procedural_bridges_are_default_with_stock_opt_out(self) -> None:
        values = default_gui_values()
        self.assertTrue(values["bridges"])
        self.assertTrue(values["procedural_bridges"])
        default_command = build_milestone9_command(values, python="python")
        self.assertNotIn("--procedural-bridges", default_command)
        self.assertNotIn("--stock-bridges", default_command)
        self.assertIn("--bridge-module-length", default_command)
        self.assertEqual(default_command[default_command.index("--bridge-module-length") + 1], "30")
        values["procedural_bridges"] = False
        self.assertIn(
            "--stock-bridges",
            build_milestone9_command(values, python="python"),
        )

    def test_custom_osm_asset_mapping_is_forwarded_and_validated(self) -> None:
        with TemporaryDirectory() as temporary:
            mapping = Path(temporary) / "asset-map.json"
            mapping.write_text('{"schema": 1, "rules": []}', encoding="utf-8")
            values = default_gui_values()
            values["osm_asset_map"] = str(mapping)
            command = build_milestone9_command(values, python="python")
            self.assertIn("--osm-asset-map", command)
            self.assertEqual(command[command.index("--osm-asset-map") + 1], str(mapping))
            validate_wizard_step(2, values)
            values["osm_asset_map"] = str(Path(temporary) / "missing.json")
            with self.assertRaisesRegex(ValueError, "mapping JSON"):
                validate_wizard_step(2, values)

    def test_visual_osm_mapping_editor_builds_and_validates_schema_one_document(self) -> None:
        values = default_gui_values()
        values["osm_asset_mapping_enabled"] = True
        values["osm_asset_mapping_inherit_defaults"] = True
        values["osm_asset_mapping_global_models"] = r"O/Hous/Nahrobek1.p3d" + "\n" + r"O\Hous\Nahrobek2.p3d"
        values["osm_asset_mapping_global_textures"] = "Eden/tn.paa"
        values["osm_asset_mapping_rules"] = json.dumps([{
            "id": "custom-graves",
            "layers": ["sites"],
            "geometry": "polygon",
            "match": {"site": ["cemetery"]},
            "exclude": {},
            "models": [r"O\Hous\Nahrobek3.p3d"],
            "textures": [],
            "description": "GUI-created rule",
            "enabled": True,
        }])
        document = build_gui_osm_asset_mapping_document(values)
        self.assertTrue(document["inherit_defaults"])
        self.assertEqual(document["global"]["models"], [r"O\Hous\Nahrobek1.p3d", r"O\Hous\Nahrobek2.p3d"])
        self.assertEqual(document["rules"][0]["id"], "custom-graves")
        with TemporaryDirectory() as temporary:
            path = write_gui_osm_asset_mapping(Path(temporary) / "gui-map.json", values)
            self.assertTrue(path.is_file())
            written = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(written["schema"], 1)

    def test_gui_state_remembers_visual_osm_mapping_between_restarts(self) -> None:
        rule_json = json.dumps([{"id": "custom", "layers": ["roads"], "geometry": "line", "match": {}, "exclude": {}, "models": [], "textures": [], "enabled": False}])
        defaults = defaults_with_recent_source(default_gui_values(), {
            "osm_asset_mapping_enabled": True,
            "osm_asset_mapping_inherit_defaults": False,
            "osm_asset_mapping_rules": rule_json,
            "osm_asset_mapping_global_models": r"O\Hous\Nahrobek1.p3d",
            "osm_asset_mapping_global_textures": r"Eden\tn.paa",
        })
        self.assertTrue(defaults["osm_asset_mapping_enabled"])
        self.assertFalse(defaults["osm_asset_mapping_inherit_defaults"])
        self.assertEqual(defaults["osm_asset_mapping_rules"], rule_json)

    def test_asset_checking_is_off_unless_explicitly_enabled(self) -> None:
        values = default_gui_values()
        command = build_milestone9_command(values, python="python")
        self.assertFalse(values["strict_assets"])
        self.assertNotIn("--strict-assets", command)
        self.assertEqual(format_wizard_world_size(values), "6.4 km (256×256 at 25 m)")

    def test_vegetation_defaults_emit_dense_interior_hillside_and_wetland_options(self) -> None:
        values = default_gui_values()
        command = build_milestone9_command(values, python="python")
        self.assertFalse(values["forest_individual_objects_only"])
        self.assertNotIn("--replace-forest-polygons-with-clusters", command)
        self.assertEqual(values["forest_undergrowth_max_objects"], "120000")
        self.assertEqual(values["forest_undergrowth_spacing"], "30")
        self.assertEqual(values["forest_polygon_sink_fraction"], "0")
        self.assertEqual(values["max_steep_hill_bush_objects"], "80000")
        self.assertEqual(values["steep_hill_bush_spacing"], "24")
        self.assertEqual(values["max_wetland_reed_objects"], "100000")
        self.assertEqual(values["wetland_reed_spacing"], "18")
        self.assertEqual(values["max_residential_infill_buildings"], "1500")
        self.assertEqual(values["residential_infill_spacing"], "68")
        self.assertTrue(values["overture_buildings"])
        self.assertIn("--forest-undergrowth-max-objects", command)
        self.assertIn("--forest-polygon-sink-fraction", command)
        self.assertIn("--max-residential-infill-buildings", command)
        self.assertIn("--residential-infill-spacing", command)
        self.assertNotIn("--no-overture-buildings", command)
        self.assertIn("--max-steep-hill-bush-objects", command)
        self.assertIn("--max-wetland-reed-objects", command)
        self.assertNotIn("--no-steep-hill-bushes", command)
        self.assertNotIn("--no-wetland-reeds", command)

    def test_game_profile_is_remembered_and_restored(self) -> None:
        class _Choice:
            def __init__(self, value: str) -> None:
                self.value = value
                self.callback = None

            def get(self) -> str:
                return self.value

            def set(self, value: str) -> None:
                self.value = value
                if self.callback is not None:
                    self.callback()

            def trace_add(self, mode: str, callback) -> None:
                assert mode == "write"
                self.callback = callback

        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "gui-state.json"
            gui = object.__new__(WorldgenGui)
            gui.state_path = path
            selection = _Choice("cwa")
            gui.vars = {"profile": selection}
            WorldgenGui._install_game_profile_persistence(gui)
            selection.set("Open Poseidon")
            self.assertEqual(load_gui_state(path)["profile"], "open-poseidon")
            restored = defaults_with_recent_source(
                default_gui_values(), load_gui_state(path),
            )
            self.assertEqual(restored["profile"], "Open Poseidon")
            self.assertIn("open-poseidon", build_milestone9_command(
                restored, python="python",
            ))
            selection.set("cwr-ce")
            self.assertEqual(load_gui_state(path)["profile"], "cwr-ce")
            for old_profile in ("cwr-ce-ways", "open-poseidon", "Open Poseidon"):
                restored = defaults_with_recent_source(
                    default_gui_values(), {"profile": old_profile},
                )
                self.assertEqual(restored["profile"], "Open Poseidon")
                command = build_milestone9_command(restored, python="python")
                self.assertEqual(command[command.index("--profile") + 1], "open-poseidon")

    def test_game_profile_ignores_corrupt_or_obsolete_state(self) -> None:
        for state in ({}, {"profile": "not-a-profile"}, {"profile": 19}):
            restored = defaults_with_recent_source(default_gui_values(), state)
            self.assertEqual(restored["profile"], "cwa")


    def test_native_way_width_flag_parses_for_frozen_source_builds(self) -> None:
        from cwr_worldgen.cli import _parser

        for name in ("milestone5", "milestone6", "milestone7", "milestone8", "milestone9"):
            args = _parser().parse_args([
                name, "--output", "out", "--source-dir", "source",
                "--profile", "open-poseidon", "--native-way-donor-width",
            ])
            self.assertTrue(args.native_way_donor_width)
            self.assertEqual(args.profile, "open-poseidon")
            legacy = _parser().parse_args([
                name, "--output", "out", "--source-dir", "source",
                "--profile", "cwr-ce-ways",
            ])
            self.assertEqual(legacy.profile, "open-poseidon")

    def test_native_donor_width_reaches_real_milestone9_spec_constructor(self) -> None:
        """Exercise CLI -> Milestone9Spec, not just argparse flag parsing."""
        from cwr_worldgen import cli
        from cwr_worldgen.milestone9 import Milestone9Spec

        values = default_gui_values()
        values.update({
            "profile": "Open Poseidon",
            "native_way_donor_width": True,
        })
        gui_command = build_milestone9_command(values, python="python")
        # Run the exact GUI-generated command through CLI dispatch. No actual
        # world build is needed to expose a missing dataclass constructor field.
        command = gui_command[gui_command.index("milestone9"):]
        with patch.object(cli, "build_milestone9") as build, patch.object(
            cli, "_print_result",
        ):
            self.assertEqual(cli.main(command), 0)
        spec = build.call_args.args[1]
        self.assertIsInstance(spec, Milestone9Spec)
        self.assertTrue(spec.native_way_donor_width)
        self.assertEqual(spec.profile, "open-poseidon")

        # Unchecking remains a valid no-op default in the actual constructor.
        values["native_way_donor_width"] = False
        command = build_milestone9_command(values, python="python")
        command = command[command.index("milestone9"):]
        with patch.object(cli, "build_milestone9") as build, patch.object(
            cli, "_print_result",
        ):
            self.assertEqual(cli.main(command), 0)
        self.assertFalse(build.call_args.args[1].native_way_donor_width)

    def test_native_donor_width_accepted_by_all_frozen_milestone_specs(self) -> None:
        from cwr_worldgen.source_pipeline import Milestone5Spec
        from cwr_worldgen.milestone6 import Milestone6Spec
        from cwr_worldgen.milestone7 import Milestone7Spec
        from cwr_worldgen.milestone8 import Milestone8Spec
        from cwr_worldgen.milestone9 import Milestone9Spec
        for spec_type in (
            Milestone5Spec, Milestone6Spec, Milestone7Spec,
            Milestone8Spec, Milestone9Spec,
        ):
            with self.subTest(spec=spec_type.__name__):
                self.assertTrue(spec_type(
                    source_dir=Path("."), native_way_donor_width=True,
                ).native_way_donor_width)
                self.assertFalse(spec_type(source_dir=Path(".")).native_way_donor_width)

    def test_native_way_donor_width_is_optional_and_saved_in_gui_commands(self) -> None:
        defaults = default_gui_values()
        defaults["profile"] = "open-poseidon"
        self.assertFalse(defaults["native_way_donor_width"])
        command = build_milestone9_command(defaults, python="python")
        self.assertNotIn("--native-way-donor-width", command)

        defaults["native_way_donor_width"] = True
        command = build_milestone9_command(defaults, python="python")
        self.assertEqual(command.count("--native-way-donor-width"), 1)
        restored = defaults_with_recent_source(
            default_gui_values(), {"native_way_donor_width": True},
        )
        self.assertTrue(restored["native_way_donor_width"])
        restored_off = defaults_with_recent_source(
            default_gui_values(), {"native_way_donor_width": False},
        )
        self.assertFalse(restored_off["native_way_donor_width"])
        invalid = defaults_with_recent_source(
            default_gui_values(), {"native_way_donor_width": "false"},
        )
        self.assertFalse(invalid["native_way_donor_width"])

    def test_gui_state_restores_road_donors_between_restarts(self) -> None:
        defaults = defaults_with_recent_source(
            default_gui_values(),
            {
                "paved_road_model": r"mod\\road25.p3d",
                "paved_road_curve_model": r"mod\\road10 25.p3d",
                "gravel_road_model": r"sebnam_obj\\sebtrailpath25.p3d",
                "gravel_road_curve_model": r"sebnam_obj\\sebtrailpath10 25.p3d",
                "dirt_road_model": r"mod\\track25.p3d",
                "dirt_road_curve_model": r"mod\\track_curve.p3d",
            },
        )
        self.assertEqual(defaults["paved_road_model"], r"mod\\road25.p3d")
        self.assertEqual(
            defaults["gravel_road_model"],
            r"sebnam_obj\\sebtrailpath25.p3d",
        )
        self.assertEqual(
            defaults["gravel_road_curve_model"],
            r"sebnam_obj\\sebtrailpath10 25.p3d",
        )
        self.assertEqual(defaults["dirt_road_curve_model"], r"mod\\track_curve.p3d")

    def test_road_and_asset_persistence_writes_gui_state(self) -> None:
        class _Value:
            def __init__(self, value: object) -> None:
                self.value = value

            def get(self) -> object:
                return self.value

        with TemporaryDirectory() as temporary:
            state_path = Path(temporary) / "gui-state.json"
            gui = object.__new__(WorldgenGui)
            gui.state_path = state_path
            gui.asset_roots = [
                r"G:\\mods\\sebnam_obj.pbo",
                r"G:\\mods\\liberation.pbo.zst",
            ]
            gui.vars = {
                "paved_road_model": _Value(r"o\\road\\sil25.p3d"),
                "paved_road_curve_model": _Value(""),
                "gravel_road_model": _Value(r"sebnam_obj\\sebtrailpath25.p3d"),
                "gravel_road_curve_model": _Value(
                    r"sebnam_obj\\sebtrailpath10 25.p3d"
                ),
                "dirt_road_model": _Value(r"o\\road\\ces25.p3d"),
                "dirt_road_curve_model": _Value(""),
                "native_way_donor_width": _Value(True),
            }

            WorldgenGui._persist_road_asset_state(gui)

            state = load_gui_state(state_path)
            self.assertIs(state["native_way_donor_width"], True)
            self.assertTrue(defaults_with_recent_source(
                default_gui_values(), state,
            )["native_way_donor_width"])
            self.assertEqual(
                state["gravel_road_model"],
                r"sebnam_obj\\sebtrailpath25.p3d",
            )
            self.assertEqual(
                state["gravel_road_curve_model"],
                r"sebnam_obj\\sebtrailpath10 25.p3d",
            )
            self.assertEqual(
                state["asset_roots"],
                [
                    r"G:\\mods\\sebnam_obj.pbo",
                    r"G:\\mods\\liberation.pbo.zst",
                ],
            )

    def test_gui_state_restores_ground_and_vegetation_selections(self) -> None:
        defaults = defaults_with_recent_source(
            default_gui_values(),
            {
                "ground_textures": "malden",
                "vegetation_style": VEGETATION_RESISTANCE_LEAF,
            },
        )
        self.assertEqual(defaults["ground_textures"], "malden")
        self.assertEqual(
            defaults["vegetation_style"],
            VEGETATION_RESISTANCE_LEAF,
        )

    def test_appearance_selection_persistence_writes_gui_state(self) -> None:
        class _Value:
            def __init__(self, value: object) -> None:
                self.value = value

            def get(self) -> object:
                return self.value

        with TemporaryDirectory() as temporary:
            state_path = Path(temporary) / "gui-state.json"
            gui = object.__new__(WorldgenGui)
            gui.state_path = state_path
            gui.vars = {
                "ground_textures": _Value("everon"),
                "vegetation_style": _Value(VEGETATION_MALDEN),
            }

            WorldgenGui._persist_appearance_state(gui)

            state = load_gui_state(state_path)
            self.assertEqual(state["ground_textures"], "everon")
            self.assertEqual(state["vegetation_style"], VEGETATION_MALDEN)

    def test_odol_building_checkbox_persists_its_latest_selection(self) -> None:
        class _BooleanValue:
            def __init__(self) -> None:
                self.value = False
                self.on_write = None

            def get(self) -> bool:
                return self.value

            def set(self, value: bool) -> None:
                self.value = value
                if self.on_write is not None:
                    self.on_write()

            def trace_add(self, mode: str, callback) -> None:
                self.assert_mode(mode)
                self.on_write = callback

            @staticmethod
            def assert_mode(mode: str) -> None:
                assert mode == "write"

        with TemporaryDirectory() as temporary:
            state_path = Path(temporary) / "gui-state.json"
            save_gui_state(state_path, {"ground_textures": "malden"})
            gui = object.__new__(WorldgenGui)
            gui.state_path = state_path
            checkbox = _BooleanValue()
            gui.vars = {"odol_buildings": checkbox}

            # Setting the variable behaves like a user checking the Tk checkbox.
            WorldgenGui._install_odol_building_state_persistence(gui)
            checkbox.set(True)
            state = load_gui_state(state_path)
            self.assertIs(state["odol_buildings"], True)
            self.assertEqual(state["ground_textures"], "malden")
            restored = defaults_with_recent_source(default_gui_values(), state)
            self.assertIs(restored["odol_buildings"], True)
            self.assertIn("--odol-buildings", build_milestone9_command(restored, python="python"))

            # Unchecking must also be persisted, without wiping other settings.
            checkbox.set(False)
            state = load_gui_state(state_path)
            self.assertIs(state["odol_buildings"], False)
            self.assertEqual(state["ground_textures"], "malden")
            restored = defaults_with_recent_source(default_gui_values(), state)
            self.assertIs(restored["odol_buildings"], False)
            self.assertNotIn("--odol-buildings", build_milestone9_command(restored, python="python"))

    def test_odol_building_persistence_defaults_off_without_valid_saved_boolean(self) -> None:
        self.assertIs(default_gui_values()["odol_buildings"], False)
        for old_state in ({}, {"odol_buildings": "true"}, {"odol_buildings": 1}):
            restored = defaults_with_recent_source(default_gui_values(), old_state)
            self.assertIs(restored["odol_buildings"], False)

    def test_gui_state_restores_remembered_building_preset_selection(self) -> None:
        defaults = defaults_with_recent_source(
            default_gui_values(),
            {
                "house_style_preset": (
                    "building-multi:stock-vanilla,se_sweden"
                )
            },
        )
        self.assertEqual(
            defaults["house_style_preset"],
            "building-multi:stock-vanilla,se_sweden",
        )

    def test_gui_state_remembers_last_downloaded_source_after_restart(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "downloaded-source"
            source.mkdir()
            (source / "source.json").write_text("{}", encoding="utf-8")
            state_path = root / "gui-state.json"
            save_gui_state(state_path, {"last_downloaded_source": str(source)})
            state = load_gui_state(state_path)
            defaults = defaults_with_recent_source(default_gui_values(), state)
            self.assertEqual(defaults["source_mode"], "existing")
            self.assertEqual(defaults["source_dir"], str(source.resolve()))
            self.assertEqual(defaults["fetch_source_dir"], str(source.resolve()))

    def test_gui_state_prefers_last_used_source_over_last_downloaded_source(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            downloaded = root / "downloaded-source"
            used = root / "used-source"
            downloaded.mkdir()
            used.mkdir()
            (downloaded / "source.json").write_text("{}", encoding="utf-8")
            (used / "source.json").write_text("{}", encoding="utf-8")

            defaults = defaults_with_recent_source(
                default_gui_values(),
                {
                    "last_downloaded_source": str(downloaded),
                    "last_used_source": str(used),
                },
            )

            self.assertEqual(defaults["source_mode"], "existing")
            self.assertEqual(defaults["source_dir"], str(used.resolve()))
            self.assertEqual(defaults["fetch_source_dir"], str(used.resolve()))

    def test_gui_state_falls_back_to_downloaded_source_when_used_source_is_missing(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            downloaded = root / "downloaded-source"
            downloaded.mkdir()
            (downloaded / "source.json").write_text("{}", encoding="utf-8")

            defaults = defaults_with_recent_source(
                default_gui_values(),
                {
                    "last_used_source": str(root / "missing-used-source"),
                    "last_downloaded_source": str(downloaded),
                },
            )

            self.assertEqual(defaults["source_dir"], str(downloaded.resolve()))

    def test_successful_build_remembers_source_that_was_used(self) -> None:
        class _Value:
            def __init__(self, value: object) -> None:
                self.value = value

            def get(self) -> object:
                return self.value

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "used-source"
            source.mkdir()
            (source / "source.json").write_text("{}", encoding="utf-8")
            state_path = root / "gui-state.json"

            gui = object.__new__(WorldgenGui)
            gui.state_path = state_path
            gui.vars = {"source_dir": _Value(str(root / "other-source"))}
            gui._append_log = lambda _text: None

            WorldgenGui._remember_used_source(
                gui,
                ["python", "milestone9", "--source-dir", str(source)],
            )

            state = load_gui_state(state_path)
            self.assertEqual(state["last_used_source"], str(source.resolve()))

    def test_gui_state_restores_postbuild_checkbox_values(self) -> None:
        defaults = defaults_with_recent_source(
            default_gui_values(),
            {
                "deploy_to_mod_folder": True,
                "run_road_inspector_after_build": True,
            },
        )

        self.assertTrue(defaults["deploy_to_mod_folder"])
        self.assertTrue(defaults["run_road_inspector_after_build"])

    def test_existing_source_preview_prefers_manifest_reference_image(self) -> None:
        with TemporaryDirectory() as temporary:
            source = Path(temporary) / "source"
            reference = source / "reference"
            reference.mkdir(parents=True)
            expected = reference / "custom-map.png"
            expected.write_bytes(b"not-an-image-but-path-selection-does-not-decode")
            (reference / "opentopomap.png").write_bytes(b"fallback")
            (source / "source.json").write_text(
                json.dumps({"reference_map": {"path": "reference/custom-map.png"}}),
                encoding="utf-8",
            )
            self.assertEqual(existing_source_preview_path(source), expected.resolve())

    def test_existing_source_preview_falls_back_to_reference_folder_without_tiles(self) -> None:
        with TemporaryDirectory() as temporary:
            source = Path(temporary) / "source"
            reference = source / "reference"
            tiles = reference / "tiles" / "12" / "1"
            tiles.mkdir(parents=True)
            (tiles / "2.png").write_bytes(b"tile")
            expected = reference / "opentopomap.png"
            expected.write_bytes(b"preview")
            (source / "source.json").write_text("{}", encoding="utf-8")
            self.assertEqual(existing_source_preview_path(source), expected)

    def test_existing_source_preview_rejects_manifest_path_outside_bundle(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            outside = root / "outside.png"
            outside.write_bytes(b"outside")
            (source / "source.json").write_text(
                json.dumps({"reference_map": {"path": "../outside.png"}}),
                encoding="utf-8",
            )
            self.assertIsNone(existing_source_preview_path(source))

    def test_gui_state_suggests_next_world_name_after_restart(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "downloaded-source"
            source.mkdir()
            (source / "source.json").write_text("{}", encoding="utf-8")
            state_path = root / "gui-state.json"
            save_gui_state(
                state_path,
                {
                    "last_downloaded_source": str(source),
                    "last_world_name": "cwr_test10",
                    "last_world_display_name": "Test 10",
                    "last_world_output": str(Path("build") / "test10"),
                },
            )
            defaults = defaults_with_recent_source(
                default_gui_values(), load_gui_state(state_path)
            )
            self.assertEqual(defaults["name"], "cwr_test11")
            self.assertEqual(defaults["display_name"], "Test 11")
            self.assertEqual(defaults["output"], str(Path("build") / "test11"))
            self.assertEqual(defaults["source_mode"], "existing")
            self.assertEqual(defaults["source_dir"], str(source.resolve()))

    def test_gui_state_remembers_existing_deployment_mod_folder(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            mod_folder = root / "@MyMod"
            mod_folder.mkdir()
            state_path = root / "gui-state.json"
            save_gui_state(
                state_path,
                {"last_deploy_mod_dir": str(mod_folder), "deploy_to_mod_folder": True},
            )
            defaults = defaults_with_recent_source(
                default_gui_values(), load_gui_state(state_path)
            )
            self.assertTrue(defaults["deploy_to_mod_folder"])
            self.assertEqual(defaults["deploy_mod_dir"], str(mod_folder.resolve()))

    def test_gui_state_preserves_disabled_deploy_checkbox_with_remembered_folder(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            mod_folder = root / "@MyMod"
            mod_folder.mkdir()
            defaults = defaults_with_recent_source(
                default_gui_values(),
                {
                    "last_deploy_mod_dir": str(mod_folder),
                    "deploy_to_mod_folder": False,
                },
            )
            self.assertFalse(defaults["deploy_to_mod_folder"])
            self.assertEqual(defaults["deploy_mod_dir"], str(mod_folder.resolve()))

    def test_build_command_deploys_to_existing_mod_folder(self) -> None:
        with TemporaryDirectory() as temporary:
            mod_folder = Path(temporary) / "@MyMod"
            mod_folder.mkdir()
            values = default_gui_values()
            values["deploy_to_mod_folder"] = True
            values["deploy_mod_dir"] = str(mod_folder)
            command = build_milestone9_command(values, python="python")
            self.assertIn("--deploy-mod-dir", command)
            self.assertEqual(command[command.index("--deploy-mod-dir") + 1], str(mod_folder))
            validate_wizard_step(1, values)

    def test_gui_state_ignores_missing_or_malformed_recent_sources(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            state_path = root / "gui-state.json"
            state_path.write_text("not-json", encoding="utf-8")
            self.assertEqual(load_gui_state(state_path), {})
            defaults = defaults_with_recent_source(
                default_gui_values(),
                {"last_downloaded_source": str(root / "missing")},
            )
            self.assertEqual(defaults["source_mode"], "new")

    def test_bus_stop_signs_default_on_and_can_be_disabled(self) -> None:
        values = {
            "source_dir": "source-data/map",
            "output": "build/map",
            "name": "cwr_map",
            "display_name": "Map",
            "bus_stop_signs": False,
        }
        self.assertIn("--no-bus-stop-signs", build_milestone9_command(values, python="python"))
        values["bus_stop_signs"] = True
        command = build_milestone9_command(values, python="python")
        self.assertIn("--bus-stop-signs", command)
        self.assertNotIn("--no-bus-stop-signs", command)

    def test_legacy_bus_stop_profile_key_still_enables_signs(self) -> None:
        values = {
            "source_dir": "source-data/map",
            "output": "build/map",
            "name": "cwr_map",
            "display_name": "Map",
            "bus_stops": True,
        }
        self.assertIn("--bus-stop-signs", build_milestone9_command(values, python="python"))

    def test_invalid_world_name_is_rejected_in_gui_preflight(self) -> None:
        values = default_gui_values()
        values["name"] = "Bad World Name"
        with self.assertRaisesRegex(ValueError, "world name must be"):
            build_milestone9_command(values, python="python")

    def test_regeneration_verification_is_explicit_opt_in(self) -> None:
        command = build_milestone9_command({
            "source_dir": "source-data/map",
            "output": "build/map",
            "name": "cwr_map",
            "display_name": "Map",
            "verify_regeneration": True,
        }, python="python")
        self.assertIn("--verify-regeneration", command)

    def test_build_command_requires_core_fields(self) -> None:
        with self.assertRaises(ValueError):
            build_milestone9_command({}, python="python")

    def test_fetch_map_url(self) -> None:
        command = build_fetch_command({
            "source_dir": "source-data/map",
            "selection_mode": "map_url",
            "map_url": "https://www.opentopomap.org/#map=13/1/2",
            "cells": 256,
            "cell_size": 25,
            "refresh": True,
        }, python="python")
        self.assertIn("--map-url", command)
        self.assertIn("--refresh", command)

    def test_fetch_command_can_disable_overture_download(self) -> None:
        command = build_fetch_command({
            "source_dir": "source-data/map",
            "selection_mode": "map_url",
            "map_url": "https://www.opentopomap.org/#map=13/1/2",
            "overture_buildings": False,
        }, python="python")
        self.assertIn("--no-overture-buildings", command)

    def test_fetch_command_keeps_overture_enabled_by_default(self) -> None:
        command = build_fetch_command({
            "source_dir": "source-data/map",
            "selection_mode": "map_url",
            "map_url": "https://www.opentopomap.org/#map=13/1/2",
        }, python="python")
        self.assertNotIn("--no-overture-buildings", command)

    def test_fetch_command_defaults_to_recommended_256_cell_area(self) -> None:
        command = build_fetch_command({
            "source_dir": "source-data/map",
            "selection_mode": "map_url",
            "map_url": "https://www.opentopomap.org/#map=13/1/2",
        }, python="python")
        self.assertEqual(command[command.index("--cells") + 1], "256")
        self.assertEqual(command[command.index("--cell-size") + 1], "25.0")


    def test_wizard_defaults_are_safe_and_nogova_first(self) -> None:
        values = default_gui_values()
        self.assertEqual(values["source_mode"], "new")
        self.assertEqual(values["selection_mode"], "bbox")
        self.assertEqual(values["ground_textures"], "nogova")
        self.assertEqual(values["forest_profile"], "everon")
        self.assertFalse(values["verify_regeneration"])
        self.assertFalse(values["strict_assets"])
        self.assertTrue(values["include_minor_roads"])
        self.assertTrue(values["bus_stop_signs"])
        self.assertEqual(values["rocky_forest_rocks_per_patch"], "3")
        self.assertEqual(values["rocky_forest_spread"], "18")
        self.assertEqual(values["lake_shore_smoothing_cells"], "8")
        self.assertEqual(values["lake_shore_max_slope"], "8")
        self.assertEqual(values["building_ground_clearance"], "0.10")
        self.assertEqual(values["building_foundation_depth"], "0.50")
        self.assertEqual(values["max_road_objects"], "1024000")
        self.assertEqual(values["max_buildings"], "1000000")
        self.assertEqual(values["max_forest_objects"], "500000")
        self.assertEqual(int(str(values["fetch_cells"])), 256)
        self.assertEqual(float(str(values["fetch_cell_size"])), 25.0)

    def test_default_wizard_values_validate_through_appearance_step(self) -> None:
        values = default_gui_values()
        values["cells"] = values["fetch_cells"]
        values["cell_size"] = values["fetch_cell_size"]
        for step in (0, 1, 2):
            validate_wizard_step(step, values, [])

    def test_existing_source_mode_requires_manifest(self) -> None:
        from tempfile import TemporaryDirectory
        from pathlib import Path

        with TemporaryDirectory() as temporary:
            values = default_gui_values()
            values.update({
                "source_mode": "existing",
                "source_dir": temporary,
                "cells": values["fetch_cells"],
                "cell_size": values["fetch_cell_size"],
            })
            with self.assertRaises(ValueError):
                validate_wizard_step(0, values)
            Path(temporary, "source.json").write_text(
                json.dumps({
                    "selection": {
                        "bbox_south_west_north_east": [59.0, 17.0, 59.1, 17.1],
                        "cells": 512,
                        "cell_size_metres": 25,
                    },
                    "osm": {"raw_json": "osm/raw.json", "query": "osm/query.txt"},
                    "elevation": {"heightmap": "elevation/heightmap.png"},
                }),
                encoding="utf-8",
            )
            validate_wizard_step(0, values)

    def test_existing_source_review_uses_manifest_grid_instead_of_fetch_defaults(self) -> None:
        from tempfile import TemporaryDirectory
        from pathlib import Path

        with TemporaryDirectory() as temporary:
            Path(temporary, "source.json").write_text(
                json.dumps({
                    "selection": {
                        "bbox_south_west_north_east": [59.0, 17.0, 59.2, 17.2],
                        "cells": 1024,
                        "cell_size_metres": 25,
                    },
                    "osm": {"raw_json": "osm/raw.json", "query": "osm/query.txt"},
                    "elevation": {"heightmap": "elevation/heightmap.png"},
                }),
                encoding="utf-8",
            )
            values = default_gui_values()
            values.update({"source_mode": "existing", "source_dir": temporary})
            self.assertEqual(format_wizard_world_size(values), "25.6 km (1024×1024 at 25 m)")

    def test_world_slug_is_cwa_friendly(self) -> None:
        self.assertEqual(slugify_world_name("Lake Mälaren 2026!"), "lake_m_laren_2026")
        self.assertEqual(slugify_world_name("123"), "world_123")

    def test_increment_trailing_number_preserves_width(self) -> None:
        self.assertEqual(increment_trailing_number("test10"), "test11")
        self.assertEqual(increment_trailing_number("test009"), "test010")
        self.assertEqual(increment_trailing_number("test"), "test2")

    def test_name_suggestion_preserves_existing_source_bundle(self) -> None:
        values = suggested_world_values(
            "foresttest3",
            source_mode="existing",
            source_dir="source-data/foresttest2",
        )
        self.assertEqual(values["name"], "cwr_foresttest3")
        self.assertEqual(values["output"], str(Path("build") / "foresttest3"))
        self.assertEqual(values["source_dir"], "source-data/foresttest2")

    def test_name_suggestion_updates_source_folder_for_new_area(self) -> None:
        values = suggested_world_values(
            "foresttest3",
            source_mode="new",
            source_dir="source-data/foresttest2",
        )
        self.assertEqual(values["source_dir"], str(Path("source-data") / "foresttest3"))


    def test_wizard_new_area_build_pipeline_fetches_then_builds(self) -> None:
        values = default_gui_values()
        fetch_values = {
            "source_dir": values["source_dir"],
            "selection_mode": values["selection_mode"],
            "south": values["south"],
            "west": values["west"],
            "north": values["north"],
            "east": values["east"],
            "cells": values["fetch_cells"],
            "cell_size": values["fetch_cell_size"],
        }
        commands = build_wizard_pipeline_commands(
            source_mode="new",
            fetch_values=fetch_values,
            build_values=values,
            python="python",
        )
        self.assertEqual(len(commands), 2)
        self.assertIn("fetch-sources", commands[0])
        self.assertIn("milestone9", commands[1])

    def test_wizard_pipeline_skips_fetch_for_existing_bundle(self) -> None:
        values = default_gui_values()
        commands = build_wizard_pipeline_commands(
            source_mode="existing",
            fetch_values={},
            build_values=values,
            python="python",
        )
        self.assertEqual(len(commands), 1)
        self.assertIn("milestone9", commands[0])

    def test_wizard_has_progressive_build_sequence(self) -> None:
        self.assertEqual(
            [step.title for step in WIZARD_STEPS],
            ["Choose map area", "Name the world", "Choose appearance", "Build"],
        )

    def test_primary_action_does_not_turn_a_double_click_into_stop(self) -> None:
        app = object.__new__(WorldgenGui)
        app.process = object()
        app._pipeline_active = True
        stop_calls: list[bool] = []
        app._stop_process = lambda: stop_calls.append(True)

        WorldgenGui._primary_action(app)

        self.assertEqual(stop_calls, [])

    def test_command_preview_quotes_spaces(self) -> None:
        rendered = quote_command(["python", "-m", "cwr_worldgen", "--value", "a b"])
        self.assertIn("a b", rendered)


class AdvancedSettingHighlightTests(unittest.TestCase):
    class _Var:
        def __init__(self, value: object) -> None:
            self.value = value

        def get(self) -> object:
            return self.value

    class _Widget:
        def __init__(self) -> None:
            self.style = ""

        def configure(self, *, style: str) -> None:
            self.style = style

    def test_numeric_formatting_equal_to_default_stays_unbolded(self) -> None:
        self.assertTrue(WorldgenGui._advanced_value_matches_default("0.50", "0.5"))
        self.assertTrue(WorldgenGui._advanced_value_matches_default("8.0", "8"))
        self.assertFalse(WorldgenGui._advanced_value_matches_default("0.25", "0.5"))

    def test_advanced_setting_style_bolds_changed_values_and_restores_default(self) -> None:
        label = self._Widget()
        checkbox = self._Widget()
        fake_gui = type("FakeGui", (), {})()
        fake_gui.vars = {
            "forest_polygon_sink_fraction": self._Var("0.25"),
            "cache_refresh": self._Var(False),
        }
        fake_gui._advanced_default_values = {
            "forest_polygon_sink_fraction": "0.5",
            "cache_refresh": False,
        }
        fake_gui.advanced_setting_widgets = {
            "forest_polygon_sink_fraction": [
                (label, "TLabel", "AdvancedChanged.TLabel")
            ],
            "cache_refresh": [
                (checkbox, "TCheckbutton", "AdvancedChanged.TCheckbutton")
            ],
        }
        fake_gui._advanced_value_matches_default = WorldgenGui._advanced_value_matches_default

        WorldgenGui._update_advanced_setting_styles(fake_gui)
        self.assertEqual(label.style, "AdvancedChanged.TLabel")
        self.assertEqual(checkbox.style, "TCheckbutton")

        fake_gui.vars["forest_polygon_sink_fraction"].value = "0.500"
        fake_gui.vars["cache_refresh"].value = True
        WorldgenGui._update_advanced_setting_styles(fake_gui)
        self.assertEqual(label.style, "TLabel")
        self.assertEqual(checkbox.style, "AdvancedChanged.TCheckbutton")


if __name__ == "__main__":
    unittest.main()
