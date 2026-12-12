# SPDX-License-Identifier: GPL-3.0-or-later
"""Read-only previews of building presets; no world build or generated files."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import math
import queue
import sys
import threading
import time
from typing import Sequence

import numpy as np
from PIL import Image, ImageTk

from . import procedural_buildings as pb
from .osm_house_modeler_styles import find_country_profile, load_country_profiles

# Synthetic footprints rather than a prediction of the buildings in the selected area.
PROCEDURAL_GROUPS = {
    "Residential": (
        ("Rural house", "house", 8.0, 12.0, "rural"),
        ("Town house", "terrace", 10.0, 16.0, "town"),
        ("Apartment building", "apartments", 14.0, 24.0, "city"),
        ("Cabin", "cabin", 6.0, 8.0, "rural"),
    ),
    "Commercial": (
        ("Shop", "retail", 10.0, 16.0, "town"),
        ("Office building", "office", 16.0, 24.0, "city"),
        ("Supermarket", "supermarket", 20.0, 32.0, "town"),
        ("Hotel", "hotel", 16.0, 28.0, "city"),
    ),
    "Industrial": (
        ("Factory", "factory", 20.0, 32.0, "town"),
        ("Warehouse", "warehouse", 24.0, 40.0, "town"),
        ("Hangar", "hangar", 24.0, 32.0, "rural"),
    ),
    "Agricultural": (
        ("Barn", "barn", 12.0, 24.0, "rural"),
        ("Farm building", "farm_auxiliary", 10.0, 18.0, "rural"),
        ("Stable", "stable", 10.0, 20.0, "rural"),
    ),
    "Civic / Public": (
        ("School", "school", 16.0, 30.0, "town"),
        ("Public building", "public", 14.0, 22.0, "town"),
        ("Hospital", "hospital", 20.0, 32.0, "city"),
        ("Kindergarten", "kindergarten", 10.0, 16.0, "town"),
    ),
    "Religious": (
        ("Church", "church", 12.0, 22.0, "town"),
        ("Orthodox church", {"building": "church", "religion": "christian",
                             "denomination": "orthodox"}, 14.0, 20.0, "town"),
        ("Mosque", "mosque", 14.0, 20.0, "town"),
        ("Synagogue", "synagogue", 12.0, 18.0, "town"),
        ("Temple", "temple", 14.0, 20.0, "town"),
        ("Shrine", "shrine", 6.0, 8.0, "rural"),
        ("Place of worship", {"building": "yes", "amenity": "place_of_worship"},
         12.0, 18.0, "town"),
    ),
    "Outbuildings": (
        ("Shed", "shed", 4.0, 6.0, "rural"),
        ("Garage", "garage", 6.0, 8.0, "town"),
        ("Carport", "carport", 6.0, 8.0, "rural"),
    ),
}
SAMPLES = tuple(sample for group in PROCEDURAL_GROUPS.values() for sample in group)


@dataclass(frozen=True)
class PreviewSample:
    label: str
    image: Image.Image
    detail: str
    missing_assets: bool = False


class MissingPreviewAssetError(ValueError):
    """The selected stock/mod model could not be located in local assets."""


def sample_key(identifier: str, center: tuple[float, float], sample, world_name: str = "preview"):
    """Use the same style-aware variant selection as real building generation."""
    _label, building, width, length, context = sample
    lat, lon = center
    tags = {"building": building} if isinstance(building, str) else dict(building)
    profile = None
    if identifier not in {"auto", "procedural-auto"}:
        profile = find_country_profile(load_country_profiles(), identifier)
        if profile is None:
            raise ValueError(f"Unknown country preset: {identifier}")
        tags["addr:country"] = profile.iso_alpha2
    library = pb.ProceduralBuildingLibrary(world_name=world_name or "preview", cache_enabled=False)
    # The runtime style adapter uses the projection midpoint when no placement
    # coordinates are supplied. No real source bundle is needed for these samples.
    library._modeler_projection = SimpleNamespace(south=lat, north=lat, west=lon, east=lon)
    if profile is not None:
        library.house_style_identifier = profile.identifier
    return library.key_for(tags, width, length, settlement_context=context)


def render_mesh(points, faces, textures, *, size=(300, 240), azimuth=35.0) -> Image.Image:
    """Small orthographic UV renderer for the generator's in-memory visual LOD.

    Uses an actual depth buffer (not painter sorting) and repeat-wrapped UVs.
    No OpenGL, third-party tools, temporary P3Ds or texture conversion required.
    """
    width, height = size
    points = np.asarray(points, dtype=float)
    if not len(points):
        raise ValueError("The model contains no preview vertices")
    points = points - (points.min(axis=0) + points.max(axis=0)) / 2
    a, e = math.radians(azimuth), math.radians(25)
    right = np.array([math.cos(a), 0.0, math.sin(a)])
    toward = np.array([math.sin(a)*math.cos(e), math.sin(e), -math.cos(a)*math.cos(e)])
    up = np.cross(right, toward)
    xy = np.column_stack((points @ right, -(points @ up)))
    span = np.maximum(np.ptp(xy, axis=0), 0.01)
    scale = min((width-28)/span[0], (height-28)/span[1])
    xy = (xy-(xy.min(axis=0)+xy.max(axis=0))/2)*scale + (width/2, height/2)
    depth = points @ toward
    zbuf = np.full((height, width), -np.inf)
    image = np.full((height, width, 3), 232, dtype=np.uint8)
    texture_arrays = {name: np.asarray(im.convert("RGBA")) for name, im in textures.items()}

    for face in faces:
        vertices = face.vertices
        for i in range(1, len(vertices)-1):
            tri = (vertices[0], vertices[i], vertices[i+1])
            idx = np.array([v[0] for v in tri], dtype=int)
            p = xy[idx]
            lo = np.maximum(np.floor(p.min(axis=0)).astype(int), 0)
            hi = np.minimum(np.ceil(p.max(axis=0)).astype(int), (width-1, height-1))
            if np.any(hi < lo):
                continue
            x0,y0 = p[0]; x1,y1 = p[1]; x2,y2 = p[2]
            den = (y1-y2)*(x0-x2)+(x2-x1)*(y0-y2)
            if abs(den) < 1e-8:
                continue
            x = np.arange(lo[0],hi[0]+1)[None,:]+0.5
            y = np.arange(lo[1],hi[1]+1)[:,None]+0.5
            w0 = ((y1-y2)*(x-x2)+(x2-x1)*(y-y2))/den
            w1 = ((y2-y0)*(x-x2)+(x0-x2)*(y-y2))/den
            w2 = 1-w0-w1
            z = w0*depth[idx[0]]+w1*depth[idx[1]]+w2*depth[idx[2]]
            subz = zbuf[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
            mask = (w0>=-1e-7)&(w1>=-1e-7)&(w2>=-1e-7)&(z>subz)
            if not mask.any():
                continue
            tex = texture_arrays.get(face.texture)
            normal = np.cross(points[idx[1]]-points[idx[0]],points[idx[2]]-points[idx[0]])
            norm = np.linalg.norm(normal)
            shade = 0.8 if norm < 1e-8 else 0.72+0.28*abs(normal @ toward/norm)
            subim = image[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
            if tex is None:
                subim[mask] = (np.array([175,180,185])*shade).astype(np.uint8)
            else:
                uv = np.array([(v[2],v[3]) for v in tri])
                u = w0[mask]*uv[0,0]+w1[mask]*uv[1,0]+w2[mask]*uv[2,0]
                v = w0[mask]*uv[0,1]+w1[mask]*uv[1,1]+w2[mask]*uv[2,1]
                pixels = tex[(np.mod(v,1)*tex.shape[0]).astype(int) % tex.shape[0],
                             (np.mod(u,1)*tex.shape[1]).astype(int) % tex.shape[1]]
                rows,cols = np.nonzero(mask)
                opaque = pixels[:,3]>=16
                mask[rows[~opaque],cols[~opaque]] = False
                subim[mask] = (pixels[opaque,:3]*shade).astype(np.uint8)
            subz[mask] = z[mask]
    return Image.fromarray(image)


def procedural_previews(identifier: str, center: tuple[float,float], world_name="preview",
                        azimuth=35.0, *, samples=None):
    from .osm_house_modeler_texture_bridge import (
        modeler_wall_texture_image, modeler_front_texture_image,
        modeler_roof_texture_image, modeler_foundation_texture_image,
        modeler_open_wall_texture_image,
    )

    results = []
    for sample in SAMPLES if samples is None else samples:
        key = sample_key(identifier, center, sample, world_name)
        token = key.texture_style_token or key.regional_style
        roof_token = f"{key.roof_style}|{key.roof_material}|{','.join(key.colour_palette[:4])}"
        textures = {
            "wall": modeler_wall_texture_image(key.family, size=128, regional_style=token, texture_variant=key.texture_variant),
            "front": modeler_front_texture_image(key.family, size=128, regional_style=token, texture_variant=key.texture_variant, outbuilding_kind=key.outbuilding_kind),
            "roof": modeler_roof_texture_image(roof_token, size=128, texture_variant=key.texture_variant),
            "foundation": modeler_foundation_texture_image(128),
        }
        plain_wall = None
        if key.family in pb._GROUND_FLOOR_ONLY_FACADE_FAMILIES or key.family == "church" or key.family in pb._PAINTED_WINDOW_FAMILIES:
            plain_wall = "plain_wall"
            textures[plain_wall] = modeler_open_wall_texture_image(
                key.family, size=128, regional_style=token, texture_variant=key.texture_variant,
            )
        lod = pb._visual_lod(key, "wall", "roof", key.roof_pitch_degrees or 35.0,
                            front_texture="front", foundation_texture="foundation",
                            foundation_depth=key.foundation_depth_m, plain_wall_texture=plain_wall)
        image = render_mesh(lod.points,lod.faces,textures,azimuth=azimuth)
        detail = f"{key.width_m:g} × {key.length_m:g} m · {key.roof_style} roof"
        if key.wall_material:
            detail += f" · {key.wall_material.replace('_',' ')}"
        results.append(PreviewSample(sample[0], image, detail))
    return results


def stock_preview_models(identifier: str):
    from .stock_building_extensions import _load_stock_preset_models
    return _load_stock_preset_models((identifier,))


STOCK_PLACEMENT_FILTERS = ("All placements", "Rural", "Urban", "Both")
PROCEDURAL_PLACEMENT_FILTERS = ("Rural", "Urban", "Both")


def stock_models_for_placement(models, placement):
    """Filter exact reviewed placement labels, not guessed model dimensions."""
    if placement == "All placements":
        return tuple(models)
    return tuple(model for model in models
                 if model.placement.strip().casefold() == placement.casefold())


def procedural_context_samples(sample, placement):
    """Generate the same representative footprint in actual settlement contexts.

    Both displays a rural and urban variant, not a fictional third style.
    Preserve town vs city for samples originally designed for an urban context.
    """
    label, building, width, length, context = sample
    urban_context = context if context in {"town", "city"} else "town"
    rural = (f"{label} (Rural)", building, width, length, "rural")
    urban = (f"{label} (Urban)", building, width, length, urban_context)
    if placement == "Rural":
        return (rural,)
    if placement == "Urban":
        return (urban,)
    if placement == "Both":
        return (rural, urban)
    raise ValueError(f"Unknown procedural preview placement: {placement}")


def stock_preview_groups(models):
    """Use reviewed catalogue categories, with legacy family metadata as fallback.

    Multi-category models appear in every applicable group, but only once in
    the All buildings view. No asset lookup or rendering is needed to group.
    """
    groups = {}
    seen = set()
    for model in sorted(models, key=lambda model: model.model_path.casefold()):
        path = model.model_path.replace("/", "\\").casefold()
        if path in seen:
            continue
        seen.add(path)
        labels = model.categories or tuple(family.replace("_", " ").title()
                                            for family in model.families)
        labels = tuple(dict.fromkeys(label.strip() for label in labels if label.strip()))
        for label in labels or ("Uncategorized",):
            groups.setdefault(label, []).append(model)

    order = ("Residential", "Commercial", "Industrial", "Agricultural",
             "Military", "Civic / Public", "Religious", "Infrastructure",
             "Ruins", "Prop / Misc", "Uncategorized")
    rank = {label.casefold(): index for index, label in enumerate(order)}
    return {label: tuple(groups[label]) for label in sorted(
        groups, key=lambda label: (rank.get(label.casefold(), len(order)), label.casefold())
    )}


def _stock_browser_modules():
    """Reuse the existing standalone P3D browser backend in source/frozen builds."""
    try:
        import p3d_asset_browser_catalog as catalog
        import p3d_texture_sources as sources
        import p3d_texture_render as renderer
    except ImportError:
        tools = Path(__file__).resolve().parents[2] / "tools"
        if not (tools / "p3d_asset_browser_catalog.py").is_file():
            raise RuntimeError("The bundled P3D preview backend is unavailable in this installation.") from None
        sys.path.insert(0,str(tools))
        try:
            import p3d_asset_browser_catalog as catalog
            import p3d_texture_sources as sources
            import p3d_texture_render as renderer
        finally:
            sys.path.remove(str(tools))
    return catalog, sources, renderer


def _preview_asset_record(path: str, roots: Sequence[Path], cache_dir: Path):
    """Resolve just one asset; never build a complete installation catalogue."""
    from .assets import canonical_asset_path
    from .fast_asset_scan_policy import locate_assets_fast

    canonical = canonical_asset_path(path)
    namespace = canonical.split("\\", 1)[0]
    existing = tuple(root for root in roots if root.exists())
    # Prefer the archive explicitly matching the requested namespace, then
    # installation directories, then other explicit archives.
    ordered = tuple(sorted(existing, key=lambda root: (
        0 if root.is_file() and root.name.casefold() in
        {namespace + ".pbo", namespace + ".pbo.zst"} else
        1 if root.is_dir() else 2
    )))
    result = locate_assets_fast(
        ordered, (canonical,), cache_dir=cache_dir, allow_archive_fallback=False,
    )
    return next((record for record in result.records
                 if record.path == canonical and record.readable), None)


def _preview_texture_resolver(sources, roots, cache_dir):
    """Share the browser's lazy decoder but forbid a whole-game texture scan."""
    from .assets import canonical_asset_path, read_asset_record_bytes
    from .fast_asset_scan_policy import _dependency_candidates

    class PreviewTextureResolver(sources.TextureResolver):
        def _index_all(self):
            # The asset tools normally fall back to indexing every installed PBO.
            # A single preview must not do that for one missing texture.
            return

        def load_bytes(self, texture_path, source):
            canonical = canonical_asset_path(texture_path)
            if canonical in self.bytes_cache:
                return super().load_bytes(canonical, source)
            data = super().load_bytes(canonical, source)
            if data is not None:
                return data
            model_path = canonical_asset_path(source.rsplit("!", 1)[-1])
            for candidate in _dependency_candidates(model_path, canonical):
                record = _preview_asset_record(candidate, roots, cache_dir)
                if record is None:
                    continue
                try:
                    data = read_asset_record_bytes(record)
                except (OSError, ValueError, RuntimeError):
                    continue
                self._cache_raw(canonical, data)
                return data
            return None

    return PreviewTextureResolver(roots)


def stock_model_preview(model_path: str, roots: Sequence[Path], azimuth: float,
                        cache: dict, progress=lambda _message: None):
    """Render one local P3D using the shared browser backend and exact lookup."""
    from .assets import canonical_asset_path
    catalog, sources, renderer = _stock_browser_modules()
    canonical = canonical_asset_path(model_path)
    cache_dir = catalog._browser_cache_dir()
    if "resolver" not in cache:
        cache["resolver"] = _preview_texture_resolver(sources, roots, cache_dir)
        cache["mipmaps"] = renderer.MipmapCache()
    if cache.get("model_path") != canonical:
        progress("Locating selected P3D in game/mod assets…")
        record = _preview_asset_record(canonical, roots, cache_dir)
        if record is None:
            raise MissingPreviewAssetError("Model not found. Add its PBO or game/mod folder in Asset utilities.")
        item = catalog.BrowserAsset("model", record.path, record.source,
                                    record.size, record.dependencies)
        single = catalog.BrowserCatalogue(tuple(roots), (item,),
                                          {(item.source, item.path): record})
        progress("Decoding selected P3D geometry…")
        model = catalog.load_model(item, single, lod_quality="full")
        if not len(model.faces):
            raise ValueError("This P3D's visual geometry could not be decoded.")
        cache["model"] = model
        cache["model_path"] = canonical
    model = cache["model"]
    progress("Rendering model and resolving its textures…")
    pixels, hits, misses = renderer.render_textured_model(
        model.points, model.faces, cache["resolver"], model.source,
        width=420, height=300, azim_deg=azimuth, elev_deg=25.0,
        mipmap_cache=cache["mipmaps"],
    )
    note = "Local P3D model"
    if misses:
        note += " · some faces have unresolved textures" if hits else " · textures unavailable"
    return PreviewSample(model_path, Image.fromarray(pixels), note, missing_assets=bool(misses))


def open_building_preset_preview(owner, options, selected, stock_ids):
    """Open a browser without changing any of the wizard's selection checkboxes."""
    import tkinter as tk
    from tkinter import ttk

    win = tk.Toplevel(owner)
    win.title("Building preset preview")
    win.geometry("980x520")
    win.minsize(720,440)
    win.transient(owner)
    win.columnconfigure(0,weight=1)
    win.rowconfigure(3,weight=1)
    ids = tuple(identifier for identifier,_ in options)
    names = tuple(label for _,label in options)
    controls = ttk.Frame(win,padding=10)
    controls.grid(row=0,column=0,sticky="ew")
    controls.columnconfigure(1,weight=1)
    ttk.Label(controls,text="Building preset").grid(row=0,column=0,padx=(0,8))
    picker = ttk.Combobox(controls,values=names,state="readonly")
    picker.grid(row=0,column=1,sticky="ew")
    initial = selected[0] if selected and selected[0] in ids else "procedural-auto"
    picker.current(ids.index(initial) if initial in ids else 0)
    angle = [35.0]
    stock_cache = {}
    from .gui import resolve_gui_path

    def current_roots():
        root_values = list(owner.asset_roots)
        game_folder = owner.vars.get("game_folder")
        if game_folder is not None and str(game_folder.get()).strip():
            root_values.append(str(game_folder.get()))
        return tuple(dict.fromkeys(resolve_gui_path(root) for root in root_values if str(root).strip()))

    last_roots = [None]
    center = owner._initial_map_selection()[0]
    world_name = str(owner.vars["name"].get() or "preview")
    status = tk.StringVar(win,value="")
    browse = ttk.Frame(win, padding=(10, 0))
    browse.grid(row=1, column=0, sticky="ew")
    browse.columnconfigure(3, weight=1)
    ttk.Label(browse, text="Placement").grid(row=0, column=4, padx=(12, 6))
    placement_picker = ttk.Combobox(browse, state="disabled", width=15)
    placement_picker.grid(row=0, column=5, sticky="w")
    ttk.Label(browse, text="Category").grid(row=0, column=0, padx=(0, 6))
    category_picker = ttk.Combobox(browse, state="disabled", width=25)
    category_picker.grid(row=0, column=1, sticky="w", padx=(0, 12))
    ttk.Label(browse, text="Building").grid(row=0, column=2, padx=(0, 6))
    model_picker = ttk.Combobox(browse,state="disabled")
    model_picker.grid(row=0,column=3,sticky="ew")
    status_row = ttk.Frame(win, padding=8)
    status_row.grid(row=2, column=0, sticky="ew")
    status_row.columnconfigure(0, weight=1)
    ttk.Label(status_row, textvariable=status, wraplength=560).grid(row=0, column=0, sticky="w")
    asset_button = ttk.Button(status_row, text="Open asset utilities…", command=owner._open_asset_tools)
    asset_button.grid(row=0, column=1, padx=(8, 0))
    asset_button.grid_remove()
    retry_button = ttk.Button(status_row, text="Retry preview", command=lambda: retry())
    retry_button.grid(row=0, column=2, padx=(6, 0))
    retry_button.grid_remove()

    def asset_actions(visible):
        for button in (asset_button, retry_button):
            if visible:
                button.grid()
            else:
                button.grid_remove()
    gallery = ttk.Frame(win,padding=10)
    gallery.grid(row=3,column=0,sticky="nsew")
    photos = []
    models = []
    groups = {}
    stock_models = []
    category_ids = []
    procedural_samples = []
    results = queue.Queue()
    busy = [False]
    closed = [False]
    started_at = [0.0]
    stage = [""]

    def show(items):
        for widget in gallery.winfo_children():
            widget.destroy()
        photos.clear()
        for i,item in enumerate(items):
            gallery.columnconfigure(i,weight=1)
            card = ttk.Frame(gallery,padding=5)
            card.grid(row=0,column=i,sticky="n")
            ttk.Label(card,text=item.label,wraplength=270).pack()
            image = item.image.copy()
            if len(items) > 1:
                available = max(200, (win.winfo_width() - 70) // len(items))
                image.thumbnail((available, 240), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(image,master=win)
            photos.append(photo)
            ttk.Label(card,image=photo).pack(pady=5)
            ttk.Label(card,text=item.detail,wraplength=270).pack()

    def start():
        if busy[0] or closed[0]:
            return
        identifier = ids[picker.current()]
        is_stock = identifier in stock_ids
        model = models[model_picker.current()] if is_stock and 0<=model_picker.current()<len(models) else None
        if is_stock and model is None:
            return
        samples = ()
        if not is_stock:
            index = model_picker.current()
            if not 0 <= index < len(procedural_samples):
                return
            samples = tuple(procedural_samples[index])
        roots = current_roots() if is_stock else ()
        asset_actions(False)
        if is_stock and not roots:
            show([])
            rotate.configure(state="disabled")
            status.set("Add the game/mod folder or PBO in Asset utilities, then retry.")
            asset_actions(True)
            return
        if is_stock and roots != last_roots[0]:
            stock_cache.clear()
            last_roots[0] = roots
        busy[0] = True
        picker.configure(state="disabled")
        category_picker.configure(state="disabled")
        placement_picker.configure(state="disabled")
        model_picker.configure(state="disabled")
        rotate.configure(state="disabled")
        show([])
        started_at[0] = time.monotonic()
        stage[0] = "Rendering preview…" if not is_stock else "Locating selected P3D…"
        status.set(stage[0])
        current_angle = angle[0]
        def work():
            try:
                if is_stock:
                    items = [stock_model_preview(model.model_path, roots, current_angle, stock_cache,
                                                 progress=lambda message: results.put(("progress", message)))]
                else:
                    items = procedural_previews(identifier, center, world_name, current_angle,
                                                samples=samples)
                results.put(("done", (items, None)))
            except Exception as exc:
                results.put(("done", ([], exc)))
        threading.Thread(target=work,daemon=True,name="building-preset-preview").start()

    def poll():
        if closed[0]:
            return
        try:
            kind, payload = results.get_nowait()
        except queue.Empty:
            if busy[0]:
                elapsed = int(time.monotonic() - started_at[0])
                status.set(f"{stage[0]}  ({elapsed}s elapsed; Close remains available)")
            win.after(100,poll)
            return
        if kind == "progress":
            stage[0] = payload
            status.set(stage[0])
            win.after(60,poll)
            return
        items, error = payload
        busy[0] = False
        picker.configure(state="readonly")
        is_stock = ids[picker.current()] in stock_ids
        category_picker.configure(state="readonly" if category_ids else "disabled")
        placement_picker.configure(state="readonly")
        model_picker.configure(state="readonly" if (models if is_stock else procedural_samples) else "disabled")
        rotate.configure(state="normal")
        if error:
            status.set(f"Preview unavailable: {error}")
            asset_actions(is_stock and isinstance(error, MissingPreviewAssetError))
        else:
            show(items)
            missing = is_stock and any(item.missing_assets for item in items)
            asset_actions(missing)
            status.set(
                "Some model textures are missing. Add the required assets in Asset utilities, then retry."
                if missing else
                "Actual local model; texture availability depends on the installed assets."
                if is_stock else
                "Representative procedural samples, using actual generated geometry and textures. "
                "Real buildings vary with footprints, OSM tags and terrain."
            )
        win.after(60,poll)

    def choose_category(_event=None):
        if busy[0] or closed[0]:
            return
        index = category_picker.current()
        if not 0 <= index < len(category_ids):
            return
        category = category_ids[index]
        asset_actions(False)
        models.clear()
        procedural_samples.clear()
        if ids[picker.current()] not in stock_ids:
            members = PROCEDURAL_GROUPS[category]
            placement = placement_picker.get()
            variants = [procedural_context_samples(sample, placement) for sample in members]
            if placement == "Both":
                # Keep the two versions of each building side by side.
                procedural_samples.extend(variants)
                labels = [sample[0] for sample in members]
            else:
                # Single-context galleries retain the three-at-a-time layout.
                flat = tuple(variant[0] for variant in variants)
                pages = [flat[i:i + 3] for i in range(0, len(flat), 3)]
                procedural_samples.extend(pages)
                labels = [f"Examples {i * 3 + 1}–{i * 3 + len(page)}"
                          for i, page in enumerate(pages)]
                if len(pages) == 1:
                    labels[0] = "All examples"
                procedural_samples.extend(variants)
                labels.extend(sample[0] for sample in members)
            model_picker.set("")
            model_picker.configure(values=labels, state="readonly")
            model_picker.current(0)
            start()
            return
        if category is None:
            models.extend(sorted(stock_models_for_placement(stock_models, placement_picker.get()),
                                 key=lambda model: model.model_path.casefold()))
        else:
            models.extend(groups[category])
        model_picker.set("")
        model_picker.configure(
            values=[f"{m.model_path}  ·  {m.placement or 'Unspecified'}  ·  "
                    f"{m.width_m:g} × {m.length_m:g} × {m.height_m:g} m" for m in models],
            state="readonly" if models else "disabled",
        )
        if not models:
            show([])
            rotate.configure(state="disabled")
            status.set("No buildings in this category.")
            return
        model_picker.current(0)
        start()

    def choose_placement(_event=None):
        if busy[0] or closed[0]:
            return
        if ids[picker.current()] not in stock_ids:
            choose_category()
            return
        previous = category_picker.current()
        category = category_ids[previous] if 0 <= previous < len(category_ids) else "Residential"
        filtered = stock_models_for_placement(stock_models, placement_picker.get())
        groups.clear()
        groups.update(stock_preview_groups(filtered))
        category_ids[:] = [None, *groups]
        category_picker.configure(
            values=[f"All buildings ({len(filtered)})",
                    *(f"{label} ({len(members)})" for label, members in groups.items())],
            state="readonly",
        )
        category_picker.current(category_ids.index(category) if category in category_ids else 0)
        choose_category()

    def choose(_event=None):
        asset_actions(False)
        models.clear()
        groups.clear()
        stock_models.clear()
        category_ids.clear()
        procedural_samples.clear()
        identifier = ids[picker.current()]
        category_picker.set("")
        category_picker.configure(values=(), state="disabled")
        model_picker.set("")
        model_picker.configure(values=(),state="disabled")
        placement_picker.set("")
        placement_picker.configure(values=(), state="disabled")
        if identifier in stock_ids:
            try:
                stock_models.extend(stock_preview_models(identifier))
            except (OSError,ValueError,RuntimeError) as exc:
                show([])
                rotate.configure(state="disabled")
                status.set(str(exc))
                return
            if not stock_models:
                show([])
                rotate.configure(state="disabled")
                status.set("This preset contains no catalogued buildings.")
                return
            placement_picker.configure(values=STOCK_PLACEMENT_FILTERS, state="readonly")
            placement_picker.current(0)
            choose_placement()
            return
        placement_picker.configure(values=PROCEDURAL_PLACEMENT_FILTERS, state="readonly")
        placement_picker.current(2)
        category_ids.extend(PROCEDURAL_GROUPS)
        category_picker.configure(
            values=[f"{label} ({len(members)})" for label, members in PROCEDURAL_GROUPS.items()],
            state="readonly",
        )
        category_picker.current(0)
        choose_category()

    def retry():
        if busy[0] or closed[0]:
            return
        # Assets may have been added to an existing root. Drop negative texture
        # results and decoded models even when the configured roots did not change.
        stock_cache.clear()
        start()

    def turn():
        angle[0] = (angle[0]+90)%360
        start()

    def close():
        closed[0] = True
        win.destroy()

    rotate = ttk.Button(controls,text="Rotate 90°",command=turn)
    rotate.grid(row=0,column=2,padx=8)
    ttk.Button(controls,text="Close",command=close).grid(row=0,column=3)
    picker.bind("<<ComboboxSelected>>",choose)
    category_picker.bind("<<ComboboxSelected>>",choose_category)
    placement_picker.bind("<<ComboboxSelected>>",choose_placement)
    model_picker.bind("<<ComboboxSelected>>",lambda _event:start())
    win.protocol("WM_DELETE_WINDOW",close)
    win.after(60,poll)
    choose()
