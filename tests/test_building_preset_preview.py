# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image

from cwr_worldgen.building_preset_preview import (
    SAMPLES,
    procedural_previews,
    render_mesh,
    sample_key,
    stock_preview_models,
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

    def test_stock_preview_lists_real_catalogue_entries(self):
        models = stock_preview_models(STOCK_BUILDING_RESISTANCE_PRESET)
        self.assertTrue(models)
        self.assertTrue(all(m.model_path.casefold().endswith(".p3d") for m in models))

    def test_sample_key_rejects_unknown_preset(self):
        with self.assertRaises(ValueError):
            sample_key("not-a-country", (0.0, 0.0), SAMPLES[0])


if __name__ == "__main__":
    unittest.main()
