"""Analysis areas of a city: flags, labels, outlines and cells per area."""
from __future__ import annotations

from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from ..config import CityConfig

from .base import (
    _h3_cell_centroids,
)


def _inject_core_outline(city_dir: Path, core_boundary: gpd.GeoDataFrame) -> None:
    """Add the dotted urban-core outline to `map.html` and `results/core_lines.geojson`; non-fatal."""
    try:
        import json as _json

        from transitlos.map.metro_areas import lines_script, metro_lines_geojson

        gdf = core_boundary.to_crs(4326).copy()
        gdf["name"] = "Urban core"
        (city_dir / "results").mkdir(parents=True, exist_ok=True)
        (city_dir / "results" / "core_lines.geojson").write_text(_json.dumps(metro_lines_geojson(gdf, tolerance_deg=0.0003)), encoding="utf-8")
        html_path = city_dir / "map.html"
        html = html_path.read_text(encoding="utf-8")
        if "__core_dots" not in html:
            block = lines_script("results/core_lines.geojson", "Urban core", "core", 7.5, width=0.9)
            html = html.replace("</body>", block + "</body>", 1) if "</body>" in html else html + block
            html_path.write_text(html, encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        print(f"[pipeline] urban-core outline skipped: {exc!r}")


AREA_FILES = {"metro": "un_metro.gpkg", "official": "metro_official.gpkg", "municipality": "municipality.gpkg", "core": "core.gpkg"}
AREA_LABELS = {"metro": "UN metro area", "official": "Region", "municipality": "Municipality", "core": "UN urban core"}


def _load_area_unions(city_dir: Path) -> dict | None:
    """`{area key: geometry (EPSG:4326)}` of the four analysis areas, None when a file is missing."""
    if not all((city_dir / f).is_file() for f in AREA_FILES.values()):
        return None
    from geohierarchy.outlines import one_piece
    from ..area_geom import city_cut
    return {k: one_piece(gpd.read_file(city_dir / f).to_crs(4326).union_all(), city_cut(city_dir.name)) for k, f in AREA_FILES.items()}


def _area_masks(h3_cells: pd.Series, unions: dict) -> dict:
    """`{area key: boolean mask}` of the cells whose centre is inside each area."""
    cents = _h3_cell_centroids(h3_cells)
    return {k: np.asarray(shapely.within(cents, g), dtype=bool) for k, g in unions.items()}


AREA_FLAG_COLUMNS = {"metro": "area_un_metro", "official": "area_official_metro", "municipality": "area_municipality", "core": "area_un_core"}


def _add_area_flags(df: pd.DataFrame, unions: dict, centroids: np.ndarray | None = None) -> pd.DataFrame:
    """Copy of `df` with one 0/1 flag per analysis area and the area populations.

    Args:
        df: Cells with `h3_cell`.
        unions: Area key to geometry (EPSG:4326).
        centroids: Cell centre points; computed when None.

    Returns:
        The new frame.
    """
    cents = centroids if centroids is not None else _h3_cell_centroids(df["h3_cell"])
    out = df.copy()
    for k, g in unions.items():
        out[AREA_FLAG_COLUMNS[k]] = np.asarray(shapely.within(cents, g), dtype=np.int8)
    return _add_area_populations(out)


# area key -> column with the population of the area holding the cell
AREA_POPULATION_COLUMNS = {"municipality": "municipality_population", "metro": "metro_population", "official": "functional_area_population"}


def _add_area_populations(df: pd.DataFrame) -> pd.DataFrame:
    """Add the population (people) of each cell's municipality, UN metro and functional area.

    Args:
        df: Cells with `population` and the area flags.

    Returns:
        `df`, changed in place.
    """
    if "population" not in df.columns:
        return df
    pop = df["population"].to_numpy(float)
    for k, col in AREA_POPULATION_COLUMNS.items():
        flag = AREA_FLAG_COLUMNS[k]
        if flag in df.columns:
            inside = df[flag].to_numpy() == 1
            df[col] = np.where(inside, np.nansum(pop[inside]), np.nan)
    return df


def _set_area_labels(city_dir: Path) -> None:
    """Name the area dropdown after a regional official area (Biobio, Gipuzkoa, Jalisco)."""
    try:
        from transitlos.map import build as _b
        off = gpd.read_file(city_dir / AREA_FILES["official"]).name.iloc[0]
        if off in ("Metro area", "Region"):
            return
        city = gpd.read_file(city_dir / AREA_FILES["municipality"]).name.iloc[0]
        _b._AREA_LABELS_4.update({"official": off, "municipality": city, "metro": f"{city} (UN metro area)", "core": f"{city} (UN urban core)"})
    except Exception as exc:  # noqa: BLE001
        print(f"[pipeline] area labels skipped: {exc!r}")


def _stats_by_area(city_dir: Path, stats_grid: pd.DataFrame, stats_core_mask: np.ndarray) -> dict:
    """Cells per analysis area for the map statistics, with area populations.

    Args:
        city_dir: City folder.
        stats_grid: Statistics cells.
        stats_core_mask: Cells of the urban core.

    Returns:
        Area key to cells; only `metro` and `core` without the area files.
    """
    _set_area_labels(city_dir)
    unions = _load_area_unions(city_dir)
    if not unions:
        return {"metro": stats_grid, "core": stats_grid[stats_core_mask]}
    masks = _area_masks(stats_grid["h3_cell"], unions)
    if "population" in stats_grid.columns:
        stats_grid = stats_grid.copy()
        pop = stats_grid["population"].to_numpy(float)
        for k, col in AREA_POPULATION_COLUMNS.items():
            stats_grid[col] = np.where(masks[k], np.nansum(pop[masks[k]]), np.nan)
    return {k: stats_grid[masks[k]] for k in ("metro", "official", "municipality", "core")}


def write_area_outlines(city_dir: Path) -> None:
    """Write `results/area_lines_{un,official}.geojson` and `area_mask_{un,official}.geojson`, official areas cut to land."""
    import json as _json

    from transitlos.map.metro_areas import metro_lines_geojson

    from geohierarchy.outlines import land_outline, outline
    from ..area_geom import city_cut, land_cover

    res = city_dir / "results"
    res.mkdir(parents=True, exist_ok=True)
    land = land_cover(city_dir)

    def drawn(key: str) -> shapely.Geometry:
        """Outline geometry of one area."""
        g = gpd.read_file(city_dir / AREA_FILES[key]).to_crs(4326).union_all()
        return land_outline(g, land, city_cut(city_dir.name)) if key in ("official", "municipality") and land is not None else outline(g, city_cut(city_dir.name))

    for fname, groups in (("area_lines_un", (("metro", "UN metro area"), ("core", "UN urban core"))),
                          ("area_lines_official", (("official", "Region"), ("municipality", "Municipality")))):
        parts = [gpd.GeoDataFrame({"name": [name]}, geometry=[drawn(key)], crs=4326)[["name", "geometry"]] for key, name in groups]
        gdf = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=4326)
        (res / f"{fname}.geojson").write_text(_json.dumps(metro_lines_geojson(gdf, tolerance_deg=0.0003)), encoding="utf-8")
    # Mask: covers everything outside the displayed area.
    from shapely.geometry import box as _box
    from shapely.geometry import mapping as _mapping
    for key, fname in (("metro", "area_mask_un"), ("official", "area_mask_official")):
        g_ = drawn(key).simplify(0.0003)
        inv = _box(-179.9, -85.0, 179.9, 85.0).difference(g_)
        (res / f"{fname}.geojson").write_text(_json.dumps({"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {}, "geometry": _mapping(inv)}]}), encoding="utf-8")


def _inject_area_outlines(city_dir: Path) -> None:
    """Write the area outlines and masks and add their script to `map.html`; non-fatal."""
    try:
        import json as _json

        from transitlos.map.metro_areas import metro_lines_geojson

        res = city_dir / "results"
        res.mkdir(parents=True, exist_ok=True)
        for fname, groups in (("area_lines_un", (("metro", "UN metro area"), ("core", "UN urban core"))),
                              ("area_lines_official", (("official", "Region"), ("municipality", "Municipality")))):
            parts = []
            for key, name in groups:
                from geohierarchy.outlines import outline
                from ..area_geom import city_cut
                g = gpd.GeoDataFrame({"name": [name]}, geometry=[outline(gpd.read_file(city_dir / AREA_FILES[key]).to_crs(4326).union_all(), city_cut(city_dir.name))], crs=4326)
                parts.append(g[["name", "geometry"]])
            gdf = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=4326)
            (res / f"{fname}.geojson").write_text(_json.dumps(metro_lines_geojson(gdf, tolerance_deg=0.0003)), encoding="utf-8")
        # Mask: covers everything outside the displayed area.
        from shapely.geometry import box as _box
        from shapely.geometry import mapping as _mapping
        for key, fname in (("metro", "area_mask_un"), ("official", "area_mask_official")):
            from geohierarchy.outlines import outline
            from ..area_geom import city_cut
            g_ = outline(gpd.read_file(city_dir / AREA_FILES[key]).to_crs(4326).union_all(), city_cut(city_dir.name)).simplify(0.0003)
            inv = _box(-179.9, -85.0, 179.9, 85.0).difference(g_)
            (res / f"{fname}.geojson").write_text(_json.dumps({"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {}, "geometry": _mapping(inv)}]}), encoding="utf-8")
        html_path = city_dir / "map.html"
        html = html_path.read_text(encoding="utf-8")
        import re as _re
        html = _re.sub(r"<script>\s*\(function\(\) \{\s*// Selected area -> which boundaries are drawn.*?</script>\s*", "", html, flags=_re.S)  # replaces an older outline script
        if "__areaOutlines" not in html:
            block = ("<script>\n" + AREA_OUTLINES_JS + "\n</script>\n")
            html = html.replace("</body>", block + "</body>", 1) if "</body>" in html else html + block
            html_path.write_text(html, encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        print(f"[pipeline] area outlines skipped: {exc!r}")


AREA_OUTLINES_JS = r"""
(function() {
  // Selected area -> which boundaries are drawn: UN metro / UN core show the UN metro area (solid) and the UN core (dotted);
  // official metro / municipality show the official metro area (solid) and the municipality (dotted).
  // Everything outside the displayed area is hidden by a second, basemap-only map laid over the data and clipped (CSS clip-path) to the outside of the area,
  // so the data layers (hexagons, census, roads, stops, circles) show only inside the area while the background map still covers everything.
  var GROUPS = {un: 'results/area_lines_un.geojson', official: 'results/area_lines_official.geojson'};
  var MASKS = {un: 'results/area_mask_un.geojson', official: 'results/area_mask_official.geojson'};   // world box minus the displayed area: its rings are the area outlines
  var SOLID = {un: 'UN metro area', official: 'Region'}, DOT = {un: 'UN urban core', official: 'Municipality'};
  window.__areaOutlines = true;
  function group(area) { return (area === 'official' || area === 'municipality') ? 'official' : 'un'; }
  var ov = null, ovDiv = null, rings = {}, curGroup = 'un', raf = 0, lastStyle = '', restyleT = 0;

  function addLines(m, before) {
    Object.keys(GROUPS).forEach(function(g) {
      var id = '__ao_' + g;
      if (!m.getSource(id)) m.addSource(id, {type: 'geojson', data: GROUPS[g] + '?v=' + ((document.querySelector('meta[name="build-id"]') || {}).content || '')});   // MapLibre loads this URL itself (not through fetch): version it like every other data file
      var vis = {visibility: g === curGroup ? 'visible' : 'none'};
      function L(suf, name, layout, paint) { if (!m.getLayer(id + suf)) m.addLayer({id: id + suf, type: 'line', source: id, filter: ['==', ['get', 'name'], name], layout: Object.assign({}, layout, vis), paint: paint}, before); }
      L('_solid_halo', SOLID[g], {'line-join': 'round'}, {'line-color': '#ffffff', 'line-opacity': 0.8, 'line-width': 4});
      L('_solid', SOLID[g], {'line-join': 'round'}, {'line-color': '#1f2937', 'line-width': 1.6});
      L('_dot_halo', DOT[g], {'line-join': 'round'}, {'line-color': '#ffffff', 'line-opacity': 0.85, 'line-width': 4});
      L('_dot', DOT[g], {'line-join': 'round'}, {'line-color': '#1f2937', 'line-width': 1.6, 'line-dasharray': [4, 3]});
    });
  }
  function basemapStyle(map) {
    var st = map.getStyle(), src = {};
    function keep(id) { return id === 'basemap' || id.indexOf('__bm_') === 0; }
    Object.keys(st.sources || {}).forEach(function(k) { if (keep(k)) src[k] = st.sources[k]; });
    return {version: 8, glyphs: st.glyphs, sprite: st.sprite, sources: src, layers: (st.layers || []).filter(function(l) { return keep(l.id); })};
  }
  function loadRings(g) {
    if (rings[g]) return Promise.resolve(rings[g]);
    return fetch(MASKS[g]).then(function(r) { return r.json(); }).then(function(fc) {
      var out = [];
      fc.features.forEach(function(f) {
        var polys = f.geometry.type === 'Polygon' ? [f.geometry.coordinates] : f.geometry.coordinates;
        polys.forEach(function(poly) { poly.forEach(function(r) {
          if (Math.abs(r[0][0]) >= 179) return;   // the world box is replaced by the viewport rectangle
          var bb = [1e9, 1e9, -1e9, -1e9];
          r.forEach(function(p) { if (p[0] < bb[0]) bb[0] = p[0]; if (p[1] < bb[1]) bb[1] = p[1]; if (p[0] > bb[2]) bb[2] = p[0]; if (p[1] > bb[3]) bb[3] = p[1]; });
          out.push({pts: r, bb: bb});
        }); });
      });
      rings[g] = out; return out;
    });
  }
  function clip() {
    raf = 0;
    var map = window.__map, rs = rings[curGroup]; if (!ov || !map || !rs) return;
    if (map.getPitch() > 0.5) { ovDiv.style.visibility = 'hidden'; return; }   // tilted (3D): the flat mask of the outside would cover the data
    var c = map.getCanvas(), W = c.clientWidth, H = c.clientHeight, b = map.getBounds();
    var oc = ov.getCanvas(); if (Math.abs(oc.clientWidth - W) > 1 || Math.abs(oc.clientHeight - H) > 1) ov.resize();   // the two maps always have one size
    var w = b.getWest(), e = b.getEast(), s = b.getSouth(), n = b.getNorth(), d = 'M0 0H' + W + 'V' + H + 'H0Z';
    rs.forEach(function(r) {
      if (r.bb[2] < w || r.bb[0] > e || r.bb[3] < s || r.bb[1] > n) return;
      for (var i = 0; i < r.pts.length; i++) { var q = map.project(r.pts[i]); d += (i ? 'L' : 'M') + q.x.toFixed(1) + ' ' + q.y.toFixed(1); }
      d += 'Z';
    });
    ovDiv.style.clipPath = 'path(evenodd, "' + d + '")';
    ovDiv.style.visibility = 'visible';
  }
  function schedule() { if (!raf) raf = requestAnimationFrame(clip); }
  function sync() { var map = window.__map; if (!ov) return; ov.jumpTo({center: map.getCenter(), zoom: map.getZoom(), bearing: map.getBearing(), pitch: map.getPitch()}); schedule(); }
  function restyle() {
    var map = window.__map; if (!ov || !map) return;
    var st = basemapStyle(map), js = JSON.stringify(st);
    if (!st.layers.length || js === lastStyle) return;
    lastStyle = js; try { ov.setStyle(st); } catch (e) {}
  }
  function ensureOverlay(map) {
    if (ov) return true;
    var st = basemapStyle(map); if (!st.layers.length) return false;
    ovDiv = document.createElement('div');
    ovDiv.style.cssText = 'position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none;visibility:hidden;';
    var cont = map.getCanvasContainer(); cont.insertBefore(ovDiv, map.getCanvas().nextSibling);
    lastStyle = JSON.stringify(st);
    ov = new maplibregl.Map({container: ovDiv, style: st, center: map.getCenter(), zoom: map.getZoom(), bearing: map.getBearing(), pitch: map.getPitch(), interactive: false, attributionControl: false, fadeDuration: 0});
    ov.on('style.load', function() { try { addLines(ov); } catch (e) {} });
    map.on('move', sync); map.on('resize', function() { ov.resize(); sync(); }); map.on('idle', schedule);
    map.on('styledata', function() { clearTimeout(restyleT); restyleT = setTimeout(restyle, 250); });
    ['basemapSelect', 'basemapOpacitySlider', 'basemapBwCheckbox'].forEach(function(id) {
      var el = document.getElementById(id); if (el) { el.addEventListener('change', function() { setTimeout(restyle, 400); }); el.addEventListener('input', function() { setTimeout(restyle, 100); }); }
    });
    return true;
  }
  function apply(area) {
    var map = window.__map; if (!map || !map.getLayer) return;
    curGroup = group(area);
    [map, ov].forEach(function(m) {
      if (!m || !m.getLayer) return;
      Object.keys(GROUPS).forEach(function(g) {
        ['_solid_halo', '_solid', '_dot_halo', '_dot'].forEach(function(suf) {
          var id = '__ao_' + g + suf; if (m.getLayer(id)) { m.setLayoutProperty(id, 'visibility', g === curGroup ? 'visible' : 'none'); m.moveLayer(id); }
        });
      });
    });
    if (ensureOverlay(map)) loadRings(curGroup).then(function() { sync(); });
  }
  // The Gipuzkoa study is named "Gipuzkoa" only while the official (province) area is shown, "Donostia" in the other three areas (place-rank lists and titles).
  var RENAME = {official: ['Donostia', 'Gipuzkoa'], un: ['Gipuzkoa', 'Donostia']};
  function renameCity() {
    var r = RENAME[window.__areaGroupNow || 'un']; if (!r || !document.body) return;
    var w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT, null), n, hits = [];
    while ((n = w.nextNode())) { if (n.nodeValue.indexOf(r[0]) >= 0 && !/^\s*Donostia \(|^\s*Gipuzkoa \(/.test(n.nodeValue)) hits.push(n); }
    hits.forEach(function(t) { t.nodeValue = t.nodeValue.split(r[0]).join(r[1]); });
  }
  // after the first full pass only the nodes that changed are looked at (a walk over every text node of the page on each DOM change made every hover and every panel update slow)
  function renameIn(root, r) {
    if (root.nodeType === 3) { if (root.nodeValue.indexOf(r[0]) >= 0 && !/^\s*Donostia \(|^\s*Gipuzkoa \(/.test(root.nodeValue)) root.nodeValue = root.nodeValue.split(r[0]).join(r[1]); return; }
    if (root.nodeType !== 1) return;
    var w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, null), n, hits = [];
    while ((n = w.nextNode())) { if (n.nodeValue.indexOf(r[0]) >= 0 && !/^\s*Donostia \(|^\s*Gipuzkoa \(/.test(n.nodeValue)) hits.push(n); }
    hits.forEach(function(x) { x.nodeValue = x.nodeValue.split(r[0]).join(r[1]); });
  }
  var __renaming = false, __mo = new MutationObserver(function(recs) {
    if (__renaming) return; var r = RENAME[window.__areaGroupNow || 'un']; if (!r) return;
    __renaming = true;
    try { recs.forEach(function(m) { if (m.type === 'characterData') renameIn(m.target, r); else m.addedNodes.forEach(function(nd) { renameIn(nd, r); }); }); } finally { __renaming = false; }
  });
  var __gip = /gipuzkoa|donostia/i.test(location.pathname + ' ' + document.title);
  if (__gip) try { __mo.observe(document.documentElement, {childList: true, subtree: true, characterData: true}); } catch (e) {}
  window.__applyAreaOutlines = function(area) { window.__areaGroupNow = group(area); apply(area); if (__gip) renameCity(); };
  var n = 0, t = setInterval(function() {
    var map = window.__map;
    if (map && map.getStyle && map.isStyleLoaded && map.isStyleLoaded()) {
      try { addLines(map, map.getLayer('__stops_cluster') ? '__stops_cluster' : undefined); window.__applyAreaOutlines(window.__currentArea || 'metro'); } catch (e) {}
      if (map.getLayer('__ao_un_dot') && ov) clearInterval(t);
    }
    if (++n > 240) clearInterval(t);
  }, 500);
})();
"""


def _load_aoi_gdf(city_dir: Path, config: CityConfig) -> gpd.GeoDataFrame:
    """Read `aoi.gpkg` unchanged."""
    return gpd.read_file(city_dir / "aoi.gpkg")
