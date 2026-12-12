# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import unittest
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from cwr_worldgen.building_preset_preview import (
    SAMPLES,
    PROCEDURAL_GROUPS,
    procedural_previews,
    render_mesh,
    sample_key,
    stock_preview_models,
    stock_preview_groups,
    stock_models_for_placement,
    procedural_context_samples,
    _preview_asset_record,
    stock_model_preview,
    MissingPreviewAssetError,
)
from cwr_worldgen.osm_house_modeler_styles import find_country_profile, load_country_profiles
from cwr_worldgen.stock_building_extensions import STOCK_BUILDING_RESISTANCE_PRESET


class BuildingPresetPreviewTests(unittest.TestCase):
    def test_explicit_country_overrides_map_location(self):
        sweden = find_country_profile(load_country_profiles(), "SE")
        self.assertIsNotNone(sweden)
        key = sample_key(sweden.identifier, (35.0, 139.0), SAMPLES[0])
        self.assertEqual(key.country_style_identifier, sweden.identifier)
        self.assertTrue(key.texture_style_token)

    def test_automatic_style_uses_map_location(self):
        key = sample_key("procedural-auto", (59.8586, 17.6389), SAMPLES[0])
        sweden = find_country_profile(load_country_profiles(), "SE")
        self.assertEqual(key.country_style_identifier, sweden.identifier)

    def test_render_mesh_draws_textured_geometry(self):
        points = ((-1, 0, 0), (1, 0, 0), (0, 2, 0))
        face = SimpleNamespace(texture="wall", vertices=(
            (0, 0, 0.0, 1.0), (1, 0, 1.0, 1.0), (2, 0, 0.5, 0.0),
        ))
        image = render_mesh(points, (face,), {
            "wall": Image.new("RGB", (4, 4), (220, 30, 20)),
        }, size=(100, 100))
        pixels = np.asarray(image)
        self.assertEqual(image.size, (100, 100))
        self.assertTrue(np.any((pixels[:,:,0] > 150) & (pixels[:,:,1] < 60)))

    def test_procedural_preview_uses_real_visual_lod(self):
        previews = procedural_previews("procedural-auto", (59.8586, 17.6389))
        self.assertEqual([p.label for p in previews], [s[0] for s in SAMPLES])
        for preview in previews:
            self.assertEqual(preview.image.size, (300, 240))
            self.assertTrue(np.any(np.asarray(preview.image) != 232))

    def test_procedural_samples_cover_all_engine_families(self):
        from cwr_worldgen import procedural_buildings as pb
        from cwr_worldgen.building_semantics import worship_building_class
        from cwr_worldgen.worship_building_policy import load_worship_style_rules

        keys = [sample_key("procedural-auto", (59.8586, 17.6389), sample)
                for sample in SAMPLES]
        self.assertEqual({key.family for key in keys}, set(pb._FAMILY_COLOURS))
        self.assertEqual({key.outbuilding_kind for key in keys if key.family == "outbuilding"},
                         {"shed", "garage"})
        religious_classes = {
            worship_building_class({"building": sample[1]} if isinstance(sample[1], str)
                                   else sample[1])
            for sample in PROCEDURAL_GROUPS["Religious"]
        }
        self.assertEqual(religious_classes, set(load_worship_style_rules()))

    def test_selected_procedural_examples_render_only_requested_samples(self):
        examples = PROCEDURAL_GROUPS["Industrial"][:1]
        previews = procedural_previews("procedural-auto", (59.8586, 17.6389),
                                       samples=examples)
        self.assertEqual([preview.label for preview in previews], [examples[0][0]])

    def test_stock_preview_lists_real_catalogue_entries(self):
        models = stock_preview_models(STOCK_BUILDING_RESISTANCE_PRESET)
        self.assertTrue(models)
        self.assertTrue(all(m.model_path.casefold().endswith(".p3d") for m in models))

    def test_stock_preview_groups_use_catalogue_categories(self):
        def model(path, categories=(), families=()):
            return SimpleNamespace(model_path=path, categories=categories, families=families)
        house = model("o/house.p3d", ("Residential",))
        shop = model("o/shop.p3d", ("Residential", "Commercial"))
        ruin = model("o/ruin.p3d", ("Ruins",))
        legacy = model("o/legacy.p3d", families=("industrial",))
        unknown = model("o/unknown.p3d")
        groups = stock_preview_groups((ruin, shop, house, legacy, unknown, house))
        self.assertEqual(list(groups), [
            "Residential", "Commercial", "Industrial", "Ruins", "Uncategorized",
        ])
        self.assertEqual(groups["Residential"], (house, shop))
        self.assertEqual(groups["Commercial"], (shop,))
        self.assertEqual(groups["Industrial"], (legacy,))
        self.assertEqual(groups["Uncategorized"], (unknown,))

    def test_stock_preview_groups_include_every_catalogue_model(self):
        models = stock_preview_models(STOCK_BUILDING_RESISTANCE_PRESET)
        groups = stock_preview_groups(models)
        self.assertIn("Residential", groups)
        self.assertEqual(
            {m.model_path for members in groups.values() for m in members},
            {m.model_path for m in models},
        )

    def test_stock_placement_filters_use_exact_catalogue_labels(self):
        rural = SimpleNamespace(placement="Rural")
        urban = SimpleNamespace(placement="Urban")
        both = SimpleNamespace(placement="Both")
        unspecified = SimpleNamespace(placement="")
        models = (rural, urban, both, unspecified)
        self.assertEqual(stock_models_for_placement(models, "Rural"), (rural,))
        self.assertEqual(stock_models_for_placement(models, "Urban"), (urban,))
        self.assertEqual(stock_models_for_placement(models, "Both"), (both,))
        self.assertEqual(stock_models_for_placement(models, "All placements"), models)

    def test_procedural_placement_uses_real_settlement_contexts(self):
        for sample in SAMPLES:
            rural, urban = procedural_context_samples(sample, "Both")
            self.assertEqual(rural[-1], "rural")
            self.assertEqual(urban[-1], sample[-1] if sample[-1] in {"town", "city"} else "town")
            self.assertEqual(rural[1:4], urban[1:4])
            self.assertEqual(procedural_context_samples(sample, "Rural"), (rural,))
            self.assertEqual(procedural_context_samples(sample, "Urban"), (urban,))
        with self.assertRaises(ValueError):
            procedural_context_samples(SAMPLES[0], "invalid")

    def test_both_procedural_placement_renders_two_labelled_variants(self):
        sample = PROCEDURAL_GROUPS["Residential"][0]
        previews = procedural_previews(
            "procedural-auto", (59.8586, 17.6389),
            samples=procedural_context_samples(sample, "Both"),
        )
        self.assertEqual([p.label for p in previews],
                         ["Rural house (Rural)", "Rural house (Urban)"])

    def test_exact_lookup_does_not_request_full_archive_fallback(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = SimpleNamespace(path="data3d\\house.p3d", readable=True)
            with patch("cwr_worldgen.fast_asset_scan_policy.locate_assets_fast",
                       return_value=SimpleNamespace(records=(record,))) as locate:
                self.assertIs(_preview_asset_record("Data3D/house.p3d", (root,), root), record)
                self.assertEqual(locate.call_args.args[1], ("data3d\\house.p3d",))
                self.assertFalse(locate.call_args.kwargs["allow_archive_fallback"])

    def test_stock_preview_decodes_only_selected_model_and_reuses_it_on_rotation(self):
        record = SimpleNamespace(path="data3d\\house.p3d", source="Data3D.pbo",
                                 size=100, dependencies=(), readable=True)
        catalog, sources, renderer = Mock(), Mock(), Mock()
        catalog.load_model.return_value = SimpleNamespace(
            points=np.zeros((3, 3)), faces=(object(),), source="Data3D.pbo!house.p3d",
        )
        renderer.render_textured_model.return_value = (np.zeros((20, 20, 3), dtype=np.uint8), 1, 0)
        cache = {}
        with patch("cwr_worldgen.building_preset_preview._stock_browser_modules",
                   return_value=(catalog, sources, renderer)), \
             patch("cwr_worldgen.building_preset_preview._preview_asset_record",
                   return_value=record) as lookup, \
             patch("cwr_worldgen.building_preset_preview._preview_texture_resolver"):
            stock_model_preview(record.path, (), 35.0, cache)
            stock_model_preview(record.path, (), 125.0, cache)
            lookup.assert_called_once()
            catalog.load_model.assert_called_once()
            catalog.scan_catalogue.assert_not_called()
            self.assertEqual(renderer.render_textured_model.call_count, 2)

    def test_missing_model_has_distinct_recoverable_error(self):
        catalog, sources, renderer = Mock(), Mock(), Mock()
        with patch("cwr_worldgen.building_preset_preview._stock_browser_modules",
                   return_value=(catalog, sources, renderer)), \
             patch("cwr_worldgen.building_preset_preview._preview_asset_record",
                   return_value=None), \
             patch("cwr_worldgen.building_preset_preview._preview_texture_resolver"):
            with self.assertRaises(MissingPreviewAssetError):
                stock_model_preview("data3d/house.p3d", (), 35.0, {})

    def test_missing_textures_are_reported_with_rendered_preview(self):
        catalog, sources, renderer = Mock(), Mock(), Mock()
        renderer.render_textured_model.return_value = (np.zeros((20, 20, 3), dtype=np.uint8), 1, 2)
        cache = {
            "resolver": Mock(),
            "mipmaps": Mock(),
            "model_path": "data3d\\house.p3d",
            "model": SimpleNamespace(points=np.zeros((3, 3)), faces=(object(),), source="Data3D.pbo!house.p3d"),
        }
        with patch("cwr_worldgen.building_preset_preview._stock_browser_modules",
                   return_value=(catalog, sources, renderer)):
            preview = stock_model_preview("data3d/house.p3d", (), 35.0, cache)
        self.assertTrue(preview.missing_assets)
        self.assertIn("unresolved textures", preview.detail)

    def test_sample_key_rejects_unknown_preset(self):
        with self.assertRaises(ValueError):
            sample_key("not-a-country", (0.0, 0.0), SAMPLES[0])


if __name__ == "__main__":
    unittest.main()
