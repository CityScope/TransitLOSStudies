"""Browser data and page of a city map: ``<city>/map.html`` with the "Scoring" tab, written as ``<city>/index.html``.

    python scoring/build_city_web.py <city> [<city> ...]     # after run_city.py

Writes ``<city>/web/`` (station profiles, cells, editor routes), ``<city>/js/``, ``index.html`` and ``presets.json``."""
from __future__ import annotations

import json
import os
import re as _re
import transitlos
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from transitlos.web.export import FRONTEND as TOOLS      # browser code of every map
from transitlos.web.marker_cells import CITY_COLUMNS

COUNTRY2 = {"andorra": "AD", "beerseba": "IL", "boston": "US", "concepcion": "CL", "gipuzkoa": "ES", "guadalajara": "MX", "hamburg": "DE", "san_francisco": "US", "shanghai": "CN", "taipei": "TW", "toronto": "CA"}   # for vehicle prices
# transitlos.map js that replaces the functions baked into the page
MAP_OVERRIDES = ("stats_potential.js",)
HERE = Path(__file__).resolve().parents[1]
CITY_PRESET = Path(__file__).resolve().parent / "presets" / "city_score.json"   # from build_presets.py
# column (first present of each group) -> label; population first: it weights coarser cells
COUNTS = [(("census_residents", "population"), "Population"), (("workplaces", "ba_workplaces", "lodes_wac_workplaces"), "Workplaces"),
          (("under18Population",), "Population under 18"), (("over65Population",), "Population 65+")]


def cell_counts(city: str, ids: np.ndarray) -> pd.DataFrame:
    """Population, workplaces and age counts of the res-11 cells ``ids``; a coarser table is split evenly over children."""
    import h3
    import pyarrow.parquet as pq

    d = HERE / city / "results" / "downloads"
    r = next(r for r in range(11, 4, -1) if (d / f"h3_res{r}.parquet").is_file())
    f = d / f"h3_res{r}.parquet"
    names = pq.read_schema(f).names
    use = [(next(c for c in cands if c in names), lab) for cands, lab in COUNTS if any(c in names for c in cands)]
    t = pd.read_parquet(f, columns=["h3_cell", *[c for c, _ in use]]).drop_duplicates("h3_cell").set_index("h3_cell")
    keys = ids if r == 11 else np.array([h3.cell_to_parent(h, r) for h in ids])
    share = 1.0 / 7 ** (11 - r)
    out = pd.DataFrame(index=range(len(ids)))
    for c, lab in use:
        out[lab] = (pd.to_numeric(t[c], errors="coerce").reindex(keys).fillna(0.0).to_numpy() * share).astype(np.float32)
    return out


def raw_stop_names(city: str, pts: pd.DataFrame) -> pd.DataFrame:
    """Stop names as written in the feeds' stops.txt (the loaded feed can lose non-Latin ones), by id and place: feeds share ids."""
    import re

    ids = [re.sub(r"_file_\d+$", "", str(i)) for i in pts["stop_id"]]
    raw = []
    for f in sorted((HERE / city / "gtfs").glob("*/stops.txt")):
        try:
            raw.append(pd.read_csv(f, usecols=["stop_id", "stop_name", "stop_lat", "stop_lon"], dtype=str, keep_default_na=False))
        except (ValueError, OSError):
            continue
    if not raw:
        return pts
    t = pd.concat(raw, ignore_index=True)
    t["stop_name"] = t["stop_name"].str.strip()
    t["lat"], t["lon"] = pd.to_numeric(t["stop_lat"], errors="coerce"), pd.to_numeric(t["stop_lon"], errors="coerce")
    q = pd.DataFrame({"row": range(len(pts)), "stop_id": ids, "y": pts["stop_lat"].to_numpy(float), "x": pts["stop_lon"].to_numpy(float)}).merge(t[t["stop_name"] != ""], on="stop_id")
    q["d"] = np.hypot((q["lon"] - q["x"]) * np.cos(np.radians(q["y"])), q["lat"] - q["y"]) * 111_195.0
    names = q[q["d"] < 200].sort_values("d", kind="stable").drop_duplicates("row").set_index("row")["stop_name"]
    pts = pts.copy()
    pts["stop_name"] = [names.get(i, n) for i, n in enumerate(pts["stop_name"].astype(str))]
    return pts


def detour_factor(lat: np.ndarray, lon: np.ndarray, cs: pd.DataFrame, n: int = 200_000) -> float:
    """Median street / straight distance of cells to their nearest station, for new stations in the editor.

    Args:
        lat: Station latitudes.
        lon: Station longitudes.
        cs: Cell table with h3, stop_0 and dist_0 (m).
        n: Cells sampled.

    Returns:
        The ratio.
    """
    from transitlos.web.export import detour_factor as df

    return df(lat, lon, cs["h3"].to_numpy(), cs["stop_0"].to_numpy(), cs["dist_0"].to_numpy(), n)


def _area_cells(city: str) -> dict:
    """H3 cells of each statistics area (``compare/``); some reach beyond the metro area."""
    out = {}
    for a in ("metro", "core", "official", "municipality"):
        f = HERE / city / "compare" / f"{a}.json"
        if f.is_file():
            out[a] = json.loads(f.read_text()).get("h3_cell", [])
    return out


def _unit_of_cells(su: tuple | None, cell_bg: np.ndarray) -> np.ndarray:
    """Merged unit of each cell from ``cell_bg.bin``; -1 for none."""
    if su is None:
        return np.full(len(cell_bg), -1, np.int32)
    remap = su[0]
    return np.where(cell_bg >= 0, remap[np.clip(cell_bg, 0, len(remap) - 1)], -1).astype(np.int32)


def _share_units(city: str, web: Path) -> tuple | None:
    """Census units of the share mapping, merged as the fit has them (``scoring/fit/areas.parquet``).

    Args:
        city: City folder name.
        web: The city's web folder.

    Returns:
        ``(remap, units, observed share, weight, offset)``; ``remap``: new unit of each old one, -1 for none. None without outcome units.
    """
    import geopandas as gpd
    from transitlos.web.page_data import read_meta

    f, lk, af = HERE / city / "results" / "outcomes.parquet", HERE / city / "scoring" / "share_link.json", HERE / city / "scoring" / "fit" / "areas.parquet"
    if not f.is_file():
        return None
    g = pd.DataFrame(gpd.read_parquet(f).drop(columns="geometry"))
    ids = [str(x) for x in read_meta(web)["bg_ids"]]
    off0 = json.loads(lk.read_text()).get("offsets", {}) if lk.is_file() else {}
    g["GEOID"] = g["GEOID"].astype(str)
    g = g.drop_duplicates("GEOID").set_index("GEOID").reindex(ids)
    w = np.where(np.isfinite(g["n_tc"].to_numpy(float)) & (g["n_tc"].to_numpy(float) > 0), g["n_tc"].to_numpy(float), 0.0)   # transit vs motorized, as in the fit
    sh = g["share_tc"].to_numpy(float)
    fu = HERE / city / "scoring" / "fit" / "units.parquet"
    if fu.is_file() and not (w > 0).any():   # no sample size (Hamburg, Taipei): use the fit's people per unit
        pu = pd.read_parquet(fu).drop_duplicates("GEOID").set_index("GEOID")
        w = np.where(np.isfinite(pu["weight"].reindex(ids).to_numpy(float)) & (pu["weight"].reindex(ids).to_numpy(float) > 0), pu["weight"].reindex(ids).to_numpy(float), 0.0)
    off = np.array([off0.get(x, 0.0) for x in ids], float)
    key = pd.read_parquet(af).drop_duplicates("GEOID").set_index("GEOID").reindex(ids)["area"].to_numpy() if af.is_file() else np.array(ids, object)
    ok = pd.notna(key) & (w > 0) & np.isfinite(sh)
    uniq, inv = np.unique(np.asarray(key[ok]).astype(str), return_inverse=True)
    remap = np.full(len(ids), -1, np.int32)
    remap[np.flatnonzero(ok)] = inv
    tot = np.bincount(inv, weights=w[ok], minlength=len(uniq))
    mean = lambda a: np.bincount(inv, weights=a[ok] * w[ok], minlength=len(uniq)) / np.maximum(tot, 1e-12)   # noqa: E731
    return remap, uniq.tolist(), mean(sh), tot, mean(off)


def _share_block(city: str, units: tuple | None) -> dict | None:
    """Observed share, weight and model per unit, for the Custom scoring (share.js)."""
    f = HERE / city / "scoring" / "share_link.json"
    if units is None or not f.is_file():
        return None
    _, ids, obs, w, _ = units
    d = json.loads(f.read_text())
    if d.get("ids") != list(ids):
        return None
    return {"obs": [round(float(x), 5) for x in obs], "weight": [round(float(x), 1) for x in w], **d["model"]}


def write_rank_pack(city: str, web: Path) -> tuple:
    """Write ``rank_pack.bin`` (live rescoring across cities); returns the res-9 parents and the share units."""
    from transitlos.web import rank_pack
    from transitlos.web.cellscore import read_array

    meta = json.loads((web / "meta.json").read_text())
    S, P, K, ncol = int(meta["S"]), int(meta["P"]), int(meta["K"]), len(meta["count_columns"])
    units = _share_units(city, web)
    cells = np.array([format(int(x), "x") for x in read_array(web, "cell_h3.bin", "<u8")])
    rp = rank_pack.write(web / "rank_pack.bin", cells, read_array(web, "cell_station.bin", np.int32).reshape(-1, K), read_array(web, "cell_dist.bin", np.uint16).reshape(-1, K),
                         read_array(web, "cell_counts.bin", np.float32).reshape(-1, ncol)[:, 0], read_array(web, "stop_mode.bin", np.int8).reshape(S, P), read_array(web, "stop_h.bin", np.float32).reshape(S, P),
                         read_array(web, "stop_v.bin", np.float32).reshape(S, P), read_array(web, "stop_np.bin", np.int32), HERE / city / "results" / "area_mask_un.geojson", area_cells=_area_cells(city),
                         unit=_unit_of_cells(units, read_array(web, "cell_bg.bin", np.int32)))
    return rp["parents"], units


def write_custom_pack(city: str, web: Path, parents: list, units: tuple | None) -> None:
    """Write ``custom_pack.bin``, the census columns of the live R² of the Custom scoring.

    Args:
        city: City folder name.
        web: The city's web folder.
        parents: Parents from :func:`write_rank_pack`.
        units: Share units from :func:`write_rank_pack`.
    """
    from transitlos.web import custom_pack

    cols = json.loads((HERE / "scoring" / "custom_columns.json").read_text())["columns"]
    f = web / "stats_scoring.json"
    eq = ((json.loads(f.read_text()).get("Fit") or {}).get("metro") or {}) if f.is_file() else {}
    cp = custom_pack.from_compare(HERE / city, parents, cols, web / "custom_pack.bin", density=(eq.get("equity_curve") or {}).get("field"), share=_share_block(city, units))
    print(f"{city}: custom pack {None if cp is None else (cp['n'], len(cp['columns']))}", flush=True)


def write_city_units(city: str, web: Path, cs: pd.DataFrame, country: str) -> None:
    """Write ``cell_bg.bin`` (unit per cell, -1 none) and the unit ids in meta.json.

    Args:
        city: City folder name.
        web: The city's web folder.
        cs: Cell table.
        country: ISO2 code.
    """
    import geopandas as gpd

    from transitlos.access.items import assign_units

    f = HERE / city / "results" / "outcomes.parquet"
    if not f.is_file():   # no census units: rank res-9 hexagons
        import h3

        ids = np.array([h3.cell_to_parent(h, 9) for h in cs["h3"]])
        uniq, u = np.unique(ids, return_inverse=True)
        u.astype(np.int32).tofile(web / "cell_bg.bin")
        np.full(len(u), -1, np.int32).tofile(web / "cell_tract.bin")
        meta = json.loads((web / "meta.json").read_text())
        meta.update({"bg_ids": uniq.tolist(), "tract_ids": [], "unit_label": "H3 hexagon (res 9)"})
        (web / "meta.json").write_text(json.dumps(meta))
        print(f"{city}: no census units, {len(uniq)} res-9 hexagons as ranking units", flush=True)
        return
    units = gpd.read_parquet(f).to_crs(4326).reset_index(drop=True)
    u = assign_units(cs["h3"], units).astype(np.int32)
    u.tofile(web / "cell_bg.bin")
    np.full(len(u), -1, np.int32).tofile(web / "cell_tract.bin")
    meta = json.loads((web / "meta.json").read_text())
    meta.update({"bg_ids": units["GEOID"].astype(str).tolist(), "tract_ids": [], "unit_label": "Census block group" if country == "US" else "Census unit"})
    (web / "meta.json").write_text(json.dumps(meta))
    print(f"{city}: {len(units)} census units, {int((u >= 0).sum())} of {len(u)} cells in one", flush=True)


def write_cell_classes(city: str, web: Path, h3_ids: np.ndarray) -> None:
    """Write ``cell_class.bin`` (goal class 0-4 per cell, 255 = none) and ``has_class`` in meta.json.

    A cell takes the degree-of-urbanization class of its res-9 cell.

    Args:
        city: City folder name.
        web: The city's web folder.
        h3_ids: H3 ids (strings) of the cells in file order.
    """
    import h3

    from pycensus.land import urbanization
    from transitlos.scenarios import goals

    d = pd.read_parquet(HERE / city / "results" / "downloads" / "h3_res9.parquet")
    pop = pd.to_numeric(d["census_residents"] if "census_residents" in d.columns else d["population"], errors="coerce").fillna(0.0).to_numpy()
    cells = d["h3_cell"].astype(str).tolist()
    ll = np.array([h3.cell_to_latlng(c) for c in cells])
    dens = urbanization.sample_smod(ll[:, 1], ll[:, 0])
    cls9 = dict(zip(cells, goals.classify(dens)))
    out = np.full(len(h3_ids), goals.NO_GOAL, np.uint8)
    for i, c in enumerate(h3_ids):
        c = str(c)
        r = h3.get_resolution(c)
        out[i] = cls9.get(h3.cell_to_parent(c, 9) if r > 9 else h3.cell_to_center_child(c, 9) if r < 9 else c, goals.NO_GOAL)
    out.tofile(web / "cell_class.bin")
    meta = json.loads((web / "meta.json").read_text())
    meta["has_class"] = True
    (web / "meta.json").write_text(json.dumps(meta))
    cls = goals.classify(dens)
    share = np.bincount(cls[cls != goals.NO_GOAL], weights=pop[cls != goals.NO_GOAL], minlength=5) / max(float(pop.sum()), 1.0)
    print("goal classes (share of residents; the rest has no goal):", [round(float(x), 3) for x in share], flush=True)


def _sample_table(city: str) -> pd.DataFrame | None:
    """Cell table of the city for the sample pack, without geometry."""
    f = HERE / city / "results" / "metro" / "h3_grid.parquet"
    if not f.is_file():
        return None
    import pyarrow.parquet as pq
    cols = [c for c in pq.ParquetFile(f).schema_arrow.names if c != "geometry"]
    return pd.read_parquet(f, columns=cols)


def write_rates(city: str, web: Path) -> None:
    """Write ``costs_rates.json``, the rates the editor costs an edit with."""
    from transitlos.costs.network import client_rates
    from transitlos.transit.profiles import END, START

    f = HERE / city / "results" / "network_costs.json"
    tracks = (json.loads(f.read_text()).get("alignment") or {}).get("metro") if f.is_file() else None
    rates = client_rates(COUNTRY2[city], {"shanghai": "Shanghai"}.get(city, ""), tracks)   # rates by mode, price level and income
    rates.update({"day_hours": 16.0, "year_factor": 255 + 110 * 0.6, "window_hours": (END.hour * 3600 + END.minute * 60 - START.hour * 3600 - START.minute * 60) / 3600.0})
    (web / "costs_rates.json").write_text(json.dumps(rates))


def _load_scoring(src: Path) -> tuple:
    """Station table, profiles, cell table (sorted by H3 id) and ``CellStops`` of ``<city>/scoring``."""
    from transitlos.access import core
    from transitlos.access.cells import CellStops

    st = pd.read_parquet(src / "stop_profiles.parquet")
    P = sum(1 for c in st.columns if c.startswith("mode_"))
    prof = core.Profiles(np.column_stack([st[f"mode_{j}"] for j in range(P)]), np.column_stack([st[f"h_{j}"] for j in range(P)]),
                         np.column_stack([st[f"v_{j}"] for j in range(P)]))
    cs = pd.read_parquet(src / "cell_stops.parquet")
    K = sum(1 for c in cs.columns if c.startswith("stop_"))
    order = np.argsort([int(h, 16) for h in cs["h3"]], kind="stable")
    cs = cs.iloc[order].reset_index(drop=True)
    cells = np.array([int(h, 16) for h in cs["h3"]], dtype=np.uint64)
    res = CellStops(cells, np.column_stack([cs[f"stop_{k}"] for k in range(K)]).astype(np.int32),
                    np.column_stack([cs[f"dist_{k}"] for k in range(K)]).astype(np.uint16), np.zeros(len(cells), np.uint8), np.zeros(len(cells), np.uint8), {})
    return st, prof, cs, res


def _kept_files(city: str, web_root: Path) -> tuple:
    """Contents of the files a rebuild of ``web`` would delete (None when missing, or when the scoring is newer than the page: they belong to its old stations)."""
    meta, scoring = web_root / city / "meta.json", HERE / city / "scoring" / "stop_profiles.parquet"
    if not meta.is_file() or meta.stat().st_mtime < scoring.stat().st_mtime:
        return None, None, None, None
    keep_ss = (web_root / city / "stats_scoring.json").read_bytes() if (web_root / city / "stats_scoring.json").is_file() else None   # from build_report.py
    keep_sc = (web_root / city / "stats_scenarios.json").read_bytes() if (web_root / city / "stats_scenarios.json").is_file() else None   # scenarios
    keep_sp = (web_root / city / "scen_pack.bin").read_bytes() if (web_root / city / "scen_pack.bin").is_file() else None   # from build_scen_pack.py
    keep_sg = (web_root / city / "scen_goals.bin").read_bytes() if (web_root / city / "scen_goals.bin").is_file() else None
    if keep_sp is None and (HERE / city / "scoring" / "scenarios_fit.json").is_file():   # made from the current page data, before it is removed
        try:
            import build_scen_pack
            build_scen_pack.run(city)
            keep_sp = (web_root / city / "scen_pack.bin").read_bytes()
            keep_sg = (web_root / city / "scen_goals.bin").read_bytes()
        except Exception as exc:  # noqa: BLE001
            print(f"{city}: scenario profiles skipped: {exc!r}", flush=True)
    return keep_ss, keep_sc, keep_sp, keep_sg


def _export(city: str, web: Path, st: pd.DataFrame, prof: object, res: object, counts: pd.DataFrame, meta_run: dict) -> dict:
    """Write the browser data; returns its meta.

    Args:
        city: City folder name.
        web: The city's web folder.
        st: Stop table with lat, lon.
        prof: Stop profiles.
        res: Cell stops.
        counts: Counts per cell.
        meta_run: ``scoring/params.json``.
    """
    from transitlos.scoring import params as sc
    from transitlos.web.export import export_for_browser

    src = HERE / city / "scoring"
    pts = pd.read_parquet(src / "stops_by_id.parquet") if (src / "stops_by_id.parquet").is_file() else None
    if pts is not None:
        pts = raw_stop_names(city, pts)
    city_preset = json.loads(CITY_PRESET.read_text())[0] if CITY_PRESET.is_file() else None   # the page's default
    scoring = sc.ScoreParams.from_json(json.dumps(city_preset["params"])) if city_preset else sc.DEFAULT
    meta = export_for_browser(web, st.lat.to_numpy(), st.lon.to_numpy(), prof, res, scoring, counts=counts,
                              count_labels={c: c for c in counts.columns}, extra_meta={"name": city, "cell_res": int(meta_run.get("resolution", 11)), "build_params": json.loads(sc.DEFAULT.to_json())},   # build_params: scoring the editor rebuilds profiles with
                              points=pts, sample={"scoring_params": {p["name"]: p["params"] for p in json.loads(CITY_PRESET.read_text())}} if CITY_PRESET.is_file() else True,
                              sample_table=_sample_table(city))
    return meta


def _export_editor(city: str, web: Path, st: pd.DataFrame, cs: pd.DataFrame) -> None:
    """Write the map editor's routes and departures."""
    from transitlos.web.export import export_routes
    from run_city import route_parts
    from transitlos.transit.profiles import END, START

    parts = route_parts(city)
    if parts:
        det = detour_factor(st.lat.to_numpy(), st.lon.to_numpy(), cs)
        rr = export_routes(web, st.lat.to_numpy(), st.lon.to_numpy(), parts, START.hour * 3600 + START.minute * 60, END.hour * 3600 + END.minute * 60,
                           detour=det)
        print(f"{city}: editor routes {rr}, detour {det:.2f}", flush=True)


def _write_cell_data(city: str, web: Path, cs: pd.DataFrame) -> tuple:
    """Write units, languages, classes, shifts, rank pack and rates; returns the parents and share units."""
    write_city_units(city, web, cs, COUNTRY2[city])
    from transitlos.map import translations
    translations.write(HERE / city / "i18n")   # page languages (js/i18n.js)
    write_cell_classes(city, web, cs["h3"].to_numpy())
    try:   # for "Color by: Transit share (estimated)"
        from run_scenarios import cell_offsets
        cell_offsets(city, len(cs["h3"])).astype(np.float32).tofile(web / "cell_off.bin")
    except Exception as e:   # a city without outcome units: no shift
        print(f"{city}: no cell_off.bin ({e})", flush=True)
    _parents, _su = write_rank_pack(city, web)
    write_rates(city, web)
    return _parents, _su


def _restore(web: Path, kept: tuple) -> None:
    """Write back the files of :func:`_kept_files`."""
    keep_ss, keep_sc, keep_sp, keep_sg = kept
    if keep_ss is not None:
        (web / "stats_scoring.json").write_bytes(keep_ss)
    if keep_sc is not None:
        (web / "stats_scenarios.json").write_bytes(keep_sc)
    if keep_sp is not None:
        (web / "scen_pack.bin").write_bytes(keep_sp)
    if keep_sg is not None:
        (web / "scen_goals.bin").write_bytes(keep_sg)


def _copy_scripts(city: str) -> None:
    """Fill ``<city>/js`` with the current browser code."""
    from transitlos.web.export import FRONTEND, copy_script

    js = HERE / city / "js"
    shutil.rmtree(js, ignore_errors=True)   # drop files of earlier layouts
    js.mkdir(exist_ok=True)
    for f in ("modesplit.js", "score.js", "editor.js", "edit.js", "scenarios.js", "share.js", "busy.js", "corlive.js", "corfix.js", "opfill.js", "potcells.js", "potflags.js", "mapcards.js", "live.js", "compare.js", "customplace.js", "i18n.js", "mobile.js", "panel.js", "statsui.js"):
        copy_script(f, js)
    for f in MAP_OVERRIDES:   # override baked functions, no new bake needed
        shutil.copy2(Path(transitlos.__file__).parent / "map" / "js" / f, js / f)
    for f in ("score_donut.js", "dotcard.js", "share_response.js", "share_curves.js", "score_colorby.js", "score_tab.js", "score_edit_ui.js", "score_edit.js", "score_scenarios.js", "score_3d.js", "score_rank.js", "scenarios_tab.js", "score_costs.js", "score_config.js", "score_money.js", "score_scn_cfg.js", "score_stops.js", "score_persist.js", "first_bar.js"):
        shutil.copy2(TOOLS / f, js / f)
    from transitlos.web import column_cfg
    column_cfg.copy_scripts(js)
    import fancymaps
    shutil.copy2(Path(fancymaps.__file__).parent / "frontend" / "sampledb.js", js / "sample_db.js")   # browser sample store
    shutil.copy2(FRONTEND / "sdb_scoring.js", js / "sdb_scoring.js")


def _patch_labels(page: str) -> str:
    """Patch names, fonts and scenario labels of the baked page."""
    for a, b in (("  var data = __mainData('dist');\n  __fillByColumn('distBySelect'", "  var data = __mainData('dist');\n  if (!data) return;\n  __fillByColumn('distBySelect'"),
                 ("  if (placeKey && placeKey !== __currentPlaceKey()) return __placeCompareData(placeKey, area);\n  return getStatsData(area, scen);", "  if (placeKey && placeKey !== __currentPlaceKey()) { var other = __placeCompareData(placeKey, area); return scen === 'With edits' && window.__scoreCustomOf ? window.__scoreCustomOf(placeKey, area, other) : other; }   // Custom: that place's own edits, else its base\n  return getStatsData(area, scen);"),
                 ('<option value="">Original</option><option value="With edits">With edits</option>', '<option value="">Original</option><option value="With edits">Custom</option>')):
        if a in page:
            page = page.replace(a, b)
    from transitlos.map.build.stop_groups import restyle_stop_groups
    page = page.replace("layout: {'text-field': ['get', 'point_count_abbreviated'],", "layout: {'text-font': ['Noto Sans Regular'], 'text-field': ['get', 'point_count_abbreviated'],").replace("        'text-field': ['number-format', ['coalesce', ['get', 'max_stop_score'], 0]", "        'text-font': ['Noto Sans Regular'],\n        'text-field': ['number-format', ['coalesce', ['get', 'max_stop_score'], 0]")   # font the glyph server has
    page = restyle_stop_groups(page)   # stop groups: best mode, count, best score
    page = _re.sub(r'(<option value="With edits">)With edits(</option>)', r'\1Custom\2', page)
    page = _re.sub(r'(<option value="" selected>)Original(</option>)', r'\1Base\2', page)   # Base = no edits, Custom = drawn lines
    for x, y in (("{value: '', label: 'Original'}", "{value: '', label: 'Base'}"), ("parts.push(sel === '' ? 'Original' : sel)", "parts.push(sel === '' ? 'Base' : sel === 'With edits' ? 'Custom' : sel)"),
                 ("return sel === '' ? 'baseline' : sel;", "return sel === '' ? 'Base' : sel === 'With edits' ? 'Custom' : sel;"), ("core: 'City core'", "core: 'UN urban core'"), ("metro: 'Urban area'", "metro: 'UN metro area'"),
                 ('<option value="">Original</option>', '<option value="">Base</option>')):
        page = page.replace(x, y)   # same names in the statistics tabs
    return page


def _patch_statistics(page: str) -> str:
    """Patch the correlation tab of the baked page."""
    for a, b in (("  if (target !== 'level_of_service') { __renderCorrelationBy(area, target); return; }", "  if (target !== 'level_of_service') { (window.__renderCorrelationBy || __renderCorrelationBy)(area, target); return; }   // the page may wrap it (the columns are fetched first)"),
                 ("key = area + '|' + target + '|' + __mainScenario('cor');", "key = area + '|' + target + '|' + __mainScenario('cor') + '|' + (window.__statsVersion || 0);   // the version moves with the scoring on show"),
                 ("function renderCorrelation() {", "window.__renderCorrelationBy = __renderCorrelationBy; window.__byColumns = __byColumns;   // for the page's loader of the lazy columns\nfunction renderCorrelation() {")):
        if a in page and b not in page:
            page = page.replace(a, b, 1)
    page = page.replace("    if (measure === 'local') {   // the effect", "    if (measure === 'local' && v.local_influence) {   // (a column without the local fit shows its one effect for the whole area below) the effect")   # columns without a local fit
    page = page.replace('  var names = vars.map(function(v) { return v.name; }), labels = __fieldLabelsFor(names);\n', "  var names = vars.map(function(v) { return v.name; }), labels = __fieldLabelsFor(names);\n  if (!window.__extendedCensus) {   // the simplified census lists a column once: the same name from two sources (derived / Decennial census ...) keeps the one with the biggest effect (the list is sorted)\n    var seenLab = {};\n    vars = vars.filter(function(v) { var k = String(labels[v.name] || v.name).replace(/\\s*\\u00b7\\s.*$/, '').trim().toLowerCase(); if (seenLab[k]) return false; seenLab[k] = 1; return true; });\n    names = vars.map(function(v) { return v.name; });\n  }\n")   # one column per name
    return page


def _patch_opacity(page: str) -> str:
    """Patch "Opacity by" to a log curve over percentiles 10 to 90."""
    page = page.replace("['^', ['max', 0, ['min', 1, ['/', ['-', ['to-number', ['coalesce', ['get', field], d[0]]], d[0]], span]]], gamma],", "['/', ['ln', ['+', 1, ['*', 9, ['max', 0, ['min', 1, ['/', ['-', ['to-number', ['coalesce', ['get', field], d[0]]], d[0]], span]]]]]], Math.log(10)],   // a log curve: a skewed column (Black share) keeps a visible gradation over its usual range")   # log curve: skewed columns stay visible
    page = page.replace('return (minOp + (1 - minOp) * Math.pow(norm, gamma)) * window.__shapeOpacity;', 'return (minOp + (1 - minOp) * Math.log(1 + 9 * norm) / Math.log(10)) * window.__shapeOpacity;')   # buildings
    page = page.replace("Math.pow(norm, 1 + 2 * c)", "Math.log(1 + 9 * norm) / Math.log(10)")
    page = page.replace("      var span = Math.max(d[1] - d[0], 1e-9);\n      var c = Math.max(0, Math.min(1, window.__opacityContrast));\n      var minOp", "      var lg = window.__legendByRes && window.__legendByRes[String(lr != null ? lr : '')] && window.__legendByRes[String(lr != null ? lr : '')][field];\n      if (!lg && window.__legendByRes) { var lk = Object.keys(window.__legendByRes).filter(function(k) { return window.__legendByRes[k][field]; }).map(Number).sort(function(a, b) { return a - b; }); if (lk.length) lg = window.__legendByRes[String(lk[Math.floor(lk.length / 2)])][field]; }\n      if (lg && lg.length === 3 && lg[2] > lg[0]) d = [lg[0], lg[2]];   // the 10th and 90th percentile of the column at this resolution set the range\n      var span = Math.max(d[1] - d[0], 1e-9);\n      var c = Math.max(0, Math.min(1, window.__opacityContrast));\n      var minOp")   # range = percentiles 10 to 90
    return page


def _patch_topbar(city: str, page: str) -> str:
    """Show the Fit level of service in the top bar until live scoring is ready."""
    _tb = HERE / "scoring" / "results" / "topbar_los.json"
    _fit = (json.loads(_tb.read_text()).get(city) if _tb.is_file() else None)
    if isinstance(_fit, (int, float)):   # before live scoring is ready
        page = page.replace("else if (window.__areaScore && window.__areaScore() != null) fields.push('<b>' + fmtNum(window.__areaScore(), 2) + '</b>');", "else if (window.__areaScore && window.__areaScore() != null) fields.push('<b>' + fmtNum(" + repr(float(_fit)) + ", 2) + '</b>');")
    if isinstance(_fit, (int, float)):   # before the statistics arrive
        page = page.replace("      else if (base && base.access != null) fields.push('<b>' + fmtNum(base.access, 2) + '</b>');", "      else fields.push('<b>' + fmtNum(" + repr(float(_fit)) + ", 2) + '</b>');", 1)
    page = page.replace(".slice(0, 12), labels = __fieldLabelsFor(list.map(function(v) { return v.name; }));", ", labels = __fieldLabelsFor(list.map(function(v) { return v.name; }));")   # 'Correlate with': every column
    return page


def _patch_popup_routes(page: str) -> str:
    """Use the current cell popup and shorten route coordinates."""
    from transitlos.map import cell_popup as _cp   # replaces the baked popup
    _s0 = page.find("  if (window.__openCellPopup) return;"); _s0 = page.rfind("(function() {", 0, _s0) if _s0 >= 0 else -1
    _s1 = page.find("\n(function() {\n  var worldQ = null", _s0) if _s0 >= 0 else -1
    _am = _re.search(r"var ABS_TO_REL = (\{.*?\});", page[_s0:_s1] if _s1 > 0 else "")
    if _s0 >= 0 and _s1 > _s0 and _am:
        page = page[:_s0] + _cp.CELL_POPUP_JS.strip().replace("__ABS_TO_REL__", _am.group(1)) + page[_s1:]
    _ra = page.find("var routesFC = {")   # 5 decimals (1 m) suffice
    if _ra >= 0:
        _rb = page.find(";\n", _ra)
        page = page[:_ra] + _re.sub(r"(-?\d+\.\d{5})\d+", r"\1", page[_ra:_rb]) + page[_rb:]
    return page


def _patch_tiles(city: str, page: str) -> tuple:
    """Version the tile URLs; returns the page and the version."""
    _tv = max((int(os.path.getmtime(os.path.join(r, f))) for r, _, fs in os.walk(HERE / city / "map_tiles") for f in fs), default=0)   # tile version
    page = _re.sub(r"(pmtiles://map_tiles/[^'\"{]*?\.pmtiles)/\{z\}", lambda q: q.group(1) + "?v=" + str(_tv) + "/{z}", page)   # cache key (server keeps a day)
    page = page.replace("['coalesce', ['get', field], d[0]]", "['coalesce', ['get', field], ['feature-state', 'opv'], d[0]]")   # fallback value from score_opfill.js
    return page, _tv


def _patch_potential(page: str) -> str:
    """Use the current potential module and tidy the column lists."""
    _pot = (Path(transitlos.__file__).parent / "map" / "js" / "stats_potential.js").read_text()   # replaces the baked module
    _a, _b = page.find("function __potInterp("), page.find("\n}\n", page.find("function renderPotential()"))
    _sa, _sb = _pot.find("function __potInterp("), _pot.find("\n}\n", _pot.find("function renderPotential()"))
    if min(_a, _b, _sa, _sb) >= 0: page = page[:_a] + _pot[_sa:_sb] + page[_b:]
    page = page.replace("🏗️ development</label>", "🏗️ potential</label>")   # layer name
    page = page.replace("      order.forEach(function(i) {\n        var opt = sel.options[i];\n        if (isCol && window.__colVisible", "      var seenTxt = {};\n      order.forEach(function(i) {\n        var opt = sel.options[i];\n        if (isCol && i !== sel.selectedIndex) { var tk = opt.textContent.replace(/\\s*\\u00b7\\s.*$/, '').trim().toLowerCase(); if (seenTxt[tk] && opt.value !== 'none') return; seenTxt[tk] = 1; }\n        if (isCol && window.__colVisible")   # each name once
    page = page.replace("(v.local_influence ? v.local_influence[1] : null); return x == null", "(v.local_influence ? v.local_influence[1] : v.influence); return x == null")
    page = page.replace(" && !/(over|under)estimation(_share|_vs_census|Share)?$/i.test(c)) return false;", ") return false;")   # keep one of twin columns
    return page


def _score_flags(city: str, _tv: int) -> str:
    """The optional ``SCORE_CFG`` entries of the page, as JavaScript."""
    bld = ', buildings: "map_tiles/buildings"' + (', buildingsLo: true' if (HERE / city / "map_tiles" / "buildings" / "buildings_lo.pmtiles").is_file() else '') if (HERE / city / "map_tiles" / "buildings" / "buildings.pmtiles").is_file() else ''
    bld += ', units: true'   # the Ranking tab needs units
    import geopandas as gpd
    rl = HERE / city / "results" / "map_inputs_checkpoint" / "routes_lines.parquet"
    if rl.is_file():
        g = gpd.read_parquet(rl)
        if "has_real_shape" in g.columns and not g["has_real_shape"].any():
            bld += ', noRouteShapes: true'   # no shapes: route lines only in the editor
    bld += ', tilesVersion: "' + str(_tv) + '"'
    if (HERE / city / "scoring" / "baked.json").is_file():
        bld += ', baked: true, bakedCols: ' + json.dumps(json.loads((HERE / city / "scoring" / "baked.json").read_text()).get("presets") or {})   # tiles carry the default scores (bake_city.py)
    _fb = HERE / city / "first_bar.json"
    if _fb.is_file():
        bld += ', firstBar: ' + _fb.read_text().strip()   # top bar shown at once (topbar_values.py)
    bld += ', scoring: "web/' + city + '/scoring.json"'
    bld += ', statsScoring: "web/' + city + '/stats_scoring.json", statsScenarios: "web/' + city + '/stats_scenarios.json"'
    f = HERE / city / "results" / "outcomes.parquet"
    if f.is_file():
        from transitlos.web.survey_areas import year_text
        o = pd.read_parquet(f, columns=["year", "share_tc"])
        bld += ', shareYear: ' + json.dumps(year_text(o.loc[o["share_tc"].notna(), "year"]))
    if (HERE / city / "map_tiles" / "terrain").is_dir():
        bld += ', terrain: "map_tiles/terrain", terrainMeta: ' + (HERE / city / "map_tiles" / "terrain" / "meta.json").read_text()
    return bld


def _injection(city: str, page: str, bld: str) -> str:
    """The scripts added before ``</body>``."""
    from fancymaps.map.maplibre.layer_panel import layer_panel_script
    from transitlos.scenarios.goals import state_script
    inject = (('' if 'window.__goals = {' in page else state_script()) + layer_panel_script() + '<script src="https://cdn.jsdelivr.net/npm/h3-js@4.1.0/dist/h3-js.umd.js"></script>\n'
              '<script>window.SCORE_CFG = {base: "web/", presets: "presets.json", maxStates: 1, minZoom: 8, country: "' + COUNTRY2[city] + '", markers: ' + json.dumps({"url": f"web/{city}/markers.bin.gz", "columns": CITY_COLUMNS}) + bld + '};</script>\n'
              '<script>window.I18N_CFG = {dir: "i18n"};</script><script src="js/i18n.js"></script><script src="js/mobile.js"></script><script src="js/panel.js"></script><script src="js/statsui.js"></script>\n'
              '<script src="js/first_bar.js"></script>\n'
              '<script src="js/busy.js"></script><script src="js/modesplit.js"></script><script src="js/score_money.js"></script><script src="js/score.js"></script><script src="js/share.js"></script><script src="js/editor.js"></script><script>window.__corrAllUrl=\'../corr_all.json\';</script><script src="js/score_donut.js"></script><script src="js/dotcard.js"></script><script src="js/share_response.js"></script><script src="js/share_curves.js"></script><script src="js/score_colorby.js"></script><script src="js/sample_db.js"></script><script src="js/sdb_scoring.js"></script><script src="js/score_tab.js"></script>\n'
              '<script src="js/edit.js"></script><script src="js/score_edit_ui.js"></script><script src="js/score_edit.js"></script><script src="js/scenarios.js"></script><script src="js/score_scenarios.js"></script><script src="js/score_scn_cfg.js"></script><script src="js/score_stops.js"></script><script src="js/score_persist.js"></script><script src="js/score_costs.js"></script><script src="js/score_rank.js"></script><script src="js/scenarios_tab.js"></script><script src="js/score_3d.js"></script><script src="js/corfix.js"></script><script src="js/opfill.js"></script><script src="js/potcells.js"></script><script src="js/potflags.js"></script><script src="js/mapcards.js"></script><script src="js/corlive.js"></script><script src="js/live.js"></script><script src="js/compare.js"></script><script src="js/customplace.js"></script><script src="js/score_config.js"></script>' + "".join(f'<script src="js/{f}"></script>' for f in MAP_OVERRIDES) + "\n")
    if (HERE / "ranking" / "ranking.json").is_file():   # Ranking tab (build_ranking.py)
        from transitlos.map.place_ranking import place_ranking_script

        inject += place_ranking_script("../ranking")
    return inject


def _patch_compare(page: str) -> str:
    """Add the comparison with another place."""
    place_select = ('        <div style="margin-bottom:6px;">\n          <label>Place</label>\n          <select id="%sComparePlaceSelect" class="comparePlaceSelect" style="width:100%%;">\n'
                    '            <option value="" selected>This place</option>\n          </select>\n        </div>\n')
    page = page.replace("    if (sel && out && scoreBar(sel, out)) return;\n", "    if (sel && out && scoreBar(sel, out)) return;\n    if (window.SCORE_CFG) return;   // a  page shows only the numbers of its own scenarios (no figure of the editor's bar while they load)\n", 1)   # for older bakes\n    page = page.replace("window.__enablePlaceComparison = false", "window.__enablePlaceComparison = true")   # compare.js
    for pre in ("dist", "cor"):
        m = _re.search(r'(id="' + pre + r'CompareAreaSelect".*?</select>\s*</div>\n)', page, _re.S)
        if m and ('id="' + pre + 'ComparePlaceSelect"') not in page:
            page = page[:m.end()] + place_select % pre + page[m.end():]
    page = _re.sub(r"fetch\([\"']\.\./[\"'] \+ placeKey \+ '/results/stats_data\.json'\)\s*\.then\(function\(resp\) \{ return resp\.ok \? resp\.json\(\) : null; \}\)\s*\.catch\(function\(\) \{ return null; \}\)", "window.__scorePlacePack(placeKey).catch(function() { return null; })", page)
    page = page.replace("  return cached[area] || cached.metro || null;\n}", "  return window.__scorePlaceView ? window.__scorePlaceView(placeKey, cached, area) : (cached[area] || cached.metro || null);\n}", 1)
    return page


def _write_page(city: str, page: str, inject: str) -> Path:
    """Externalise the data, inject the scripts and write ``<city>/index.html``."""
    from transitlos.map.buildstamp import write_stamped
    from transitlos.web.page_data import externalise

    page = externalise(page, HERE / city)   # data loads from <city>/data/
    page = page.replace("</body>", inject + "</body>", 1).replace("<title>", "<title>Scoring · ", 1)
    out = HERE / city / "index.html"
    from transitlos.map.build.restyle_controls import restyle_controls
    from transitlos.map.cell_popup import refresh_popup
    page = refresh_popup(page)
    page = restyle_controls(page)   # dropdowns, opacity, legends
    from transitlos.web import column_cfg
    page = column_cfg.dress(page, column_cfg.config(HERE / city, outlines=column_cfg.CITY_OUTLINES))   # Color by every column, overlays
    write_stamped(out, page)
    return out


def _publish_data(city: str) -> None:
    """Write presets.json, the sample pack, split units and gzip the arrays."""
    presets = json.loads(CITY_PRESET.read_text()) if CITY_PRESET.is_file() else []   # Fit and Literature
    (HERE / city / "presets.json").write_text(json.dumps(presets), encoding="utf-8")
    if presets:   # nested sample of the cells
        from transitlos.web import sample_pack
        shutil.rmtree(HERE / city / "web" / city / "sdb", ignore_errors=True)
        for old in ("usample", "utiles"):
            shutil.rmtree(HERE / city / "web" / city / old, ignore_errors=True)
        _ix = sample_pack.build_pack(HERE / city / "web" / city, presets, HERE / city / "web" / city / "sdb", extra_units=sample_pack.census_units(HERE / city / "web" / city))
        print(f"{city}: nested sample, {len(_ix['tiles'])} tiles, worst unit error {max(l['error'] for l in _ix['levels'])} points of the scale", flush=True)
    from transitlos.web.page_data import split_units
    for w in (HERE / city / "web" / city, HERE / city / "web" / city / "sample"):
        if (w / "meta.json").is_file():
            split_units(w)
    import gzip
    (HERE / city / "web" / city / "cell_geom.bin").unlink(missing_ok=True)   # the page reads cell_ll.bin; geometry is not published
    for f in (HERE / city / "web").rglob("*.bin"):   # server does not compress .bin; upload the .gz
        if True:
            f.with_name(f.name + ".gz").write_bytes(gzip.compress(f.read_bytes(), 9, mtime=0))


def build(city: str) -> Path:
    """Data, scripts and page of one city (see the module docstring).

    Args:
        city: City folder name.

    Returns:
        The page written.
    """
    src = HERE / city / "scoring"
    st, prof, cs, res = _load_scoring(src)
    counts = cell_counts(city, cs["h3"].to_numpy())
    meta_run = json.loads((src / "params.json").read_text())
    web_root = HERE / city / "web"
    kept = _kept_files(city, web_root)
    if web_root.exists():
        shutil.rmtree(web_root)
    web = web_root / city
    meta = _export(city, web, st, prof, res, counts, meta_run)
    _export_editor(city, web, st, cs)
    _parents, _su = _write_cell_data(city, web, cs)
    _restore(web, kept)
    import map_data
    map_data.write(city, web)   # scoring.json
    write_custom_pack(city, web, _parents, _su)
    bbox = meta.get("bbox") or meta.get("stations_lonlat")
    (web_root / "index.json").write_text(json.dumps({"states": [{"name": city, "path": f"{city}/", "bbox": bbox}]}))
    _copy_scripts(city)
    page = (HERE / city / "map.html").read_text(encoding="utf-8")
    page = _patch_labels(page)
    page = _patch_statistics(page)
    page = _patch_opacity(page)
    page = _patch_topbar(city, page)
    page = _patch_popup_routes(page)
    page, _tv = _patch_tiles(city, page)
    page = _patch_potential(page)
    bld = _score_flags(city, _tv)
    inject = _injection(city, page, bld)
    page = _patch_compare(page)
    out = _write_page(city, page, inject)
    _publish_data(city)
    print(f"{city}: {meta['S']} stations x {meta['P']} profiles, {meta['nc']} res-{meta['cell_res']} cells, K {meta['K']} -> {out}", flush=True)
    return out


if __name__ == "__main__":
    for c in sys.argv[1:]:
        build(c)
