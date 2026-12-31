"""Map columns: which are offered, their order, and part/whole consistency; writes `results/consistency.json` and `map_columns_dropped.json`."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from typing import Iterable
from typing import Optional
import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl

from .base import (
    _H3_POP_LEVELS,
    _LAST_LEVEL_SOURCES,
    _is_rate_col,
)
from .column_names import (
    GLOBAL_POP_AND_WORKPLACES_COLUMN,
    POP_WORKPLACES_DENSITY_COLUMN,
    POP_WORKPLACES_TOTAL_COLUMN,
    _census_columns,
    _source_population_column,
    fine_workplaces_column,
)
from .gba import (
    GBA_VS_CENSUS_COLUMNS,
    _add_gba_vs_census,
)
from .population import (
    _population_follows_census,
    _sexes_from_ratio,
    force_development_resolution,
)
from .shares import (
    SHARE_COLUMNS,
)
from .worldpop import (
    _clip_worldpop_parts,
    _compare_worldpop_with_census,
    _zero_fill_worldpop_differences,
)

_PART_NOT_SUBSET = {"dwellings", "cars", "households", "povertyPopulation"}   # per-household quantities and the poverty universe are not subsets of their `relative_to`


def _clip_parts_to_wholes(frames: dict) -> None:
    """Cap each count part at its `relative_to` whole (sources differ in year, universe or detail).

    Wholes are processed before their parts.
    """
    import json as _json

    import numpy as np
    import pycensus

    sch = {f["feature_name"]: f for f in _json.loads((Path(pycensus.__file__).parent / "census" / "global_schema.json").read_text())}
    order = ["adultPopulation", "laborForce"]
    for k, df in list(frames.items()):
        if df is None or "population" not in df.columns:
            continue
        if "dhc_population" in df.columns and "under18Population" in df.columns and "adultPopulation" in df.columns:
            a = df["dhc_population"].to_numpy(dtype=float) - df["under18Population"].to_numpy(dtype=float)
            df = df.copy(); df["adultPopulation"] = np.where(np.isfinite(a), np.maximum(a, 0.0), df["adultPopulation"].to_numpy(dtype=float))
        if "workingAgePopulation" not in df.columns:
            # labour-force universe: working age (16 US/Spain, 15 Mexico/Taiwan/Canada)
            src = next((c for c in ("acs5_population16plus", "eustat_population16plus", "inegi_population15plus", "moi_population15plus") if c in df.columns and df[c].notna().any()), None)
            if src is not None:
                df = df.copy(); df["workingAgePopulation"] = df[src].to_numpy(dtype=float)
            elif "statcan_age15To64Years" in df.columns and "statcan_age65YearsAndOver" in df.columns:
                df = df.copy(); df["workingAgePopulation"] = df["statcan_age15To64Years"].to_numpy(dtype=float) + df["statcan_age65YearsAndOver"].to_numpy(dtype=float)
        if "educationUniversePopulation" not in df.columns:
            # education universe: 25+ US, 15+ Mexico/Taiwan, 10+ Basque, all in Chile
            src = next((c for c in ("acs5_population25plus", "inegi_population15plus", "moi_population15plus", "eustat_population10plus") if c in df.columns and df[c].notna().any()), None)
            if src is not None:
                df = df.copy(); df["educationUniversePopulation"] = df[src].to_numpy(dtype=float)
            elif "ine_cl_population0to5" in df.columns:
                df = df.copy(); df["educationUniversePopulation"] = df["population"].to_numpy(dtype=float)
        names = ["workingAgePopulation", "educationUniversePopulation"] + order + sorted(n for n in sch if n not in order and n not in ("workingAgePopulation", "educationUniversePopulation"))
        out = None
        for c in names + names:   # two passes settle chained clips
            f = sch.get(c, {}); r = f.get("relative_to")
            if not r or f.get("type") != "count" or c in _PART_NOT_SUBSET or c not in df.columns or r not in df.columns:
                continue
            cur = out if out is not None else df   # compare with the clipped whole
            a, b = cur[c].to_numpy(dtype=float), cur[r].to_numpy(dtype=float)
            bad = np.isfinite(a) & np.isfinite(b) & (a > b * 1.0 + 1e-9)
            if bad.any():
                if out is None:
                    out = df.copy()
                out.loc[bad, c] = b[bad]
        frames[k] = out if out is not None else df


_DEGENERATE_EXTRA = ("worldpop_overestimation_share", "worldpop_underestimation_share", "worldpopOverestimation", "worldpopUnderestimation",
                     "population_overestimation_vs_census", "population_underestimation_vs_census")


def _drop_empty_columns(h3_by_resolution: dict, census_by_level: Optional[dict]) -> None:
    """Drop census and WorldPop-difference columns that are zero or empty in every cell of every grid."""
    import numpy as np

    frames = [f for fr in (h3_by_resolution, census_by_level or {}) for f in fr.values() if f is not None and len(f)]
    if not frames:
        return
    cand = set(_census_columns(frames[0])) | {c for c in _DEGENERATE_EXTRA if c in frames[0].columns}
    drop = []
    for c in sorted(cand):
        ok = True
        for f in frames:
            if c in f.columns:
                v = np.nan_to_num(f[c].to_numpy(dtype=float)) if f[c].dtype.kind in "fiu" else None
                if v is None or np.any(np.abs(v) > (1e-9 if c in _DEGENERATE_EXTRA else 0)):   # differences are float noise where WorldPop is rescaled
                    ok = False; break
        if ok:
            drop.append(c)
    if drop:
        print(f"[pipeline] dropping {len(drop)} all-zero / empty column(s): {drop[:12]}{'...' if len(drop) > 12 else ''}")
        for fr in (h3_by_resolution, census_by_level or {}):
            for k in list(fr):
                if fr[k] is not None:
                    fr[k] = fr[k].drop(columns=[c for c in drop if c in fr[k].columns])


def _write_consistency(
    city_dir: Path, h3_by_resolution: dict, census_by_level: Optional[dict], tol: float = 0.005, h3_tol: float = 0.001,
) -> None:
    """Check that one source's population total agrees across levels and H3 resolutions; writes `results/consistency.json`.

    Args:
        city_dir: City folder.
        h3_by_resolution: {resolution: grid}.
        census_by_level: {level: polygons}.
        tol: Allowed relative difference between levels.
        h3_tol: Allowed relative difference of H3 grids.
    """
    import json

    levels = {k: f for k, f in (census_by_level or {}).items() if f is not None and len(f)}
    if not levels:
        return
    src = {k: _LAST_LEVEL_SOURCES.get(k, "single") for k in levels}
    flags, rep = [], {"levels": {}, "h3": {}, "flags": None}
    rep["flags"] = flags
    col_of: dict = {}
    for g in sorted(set(src.values())):
        members = [k for k in levels if src[k] == g]
        col = _source_population_column([levels[k] for k in members])
        finest = max(members, key=lambda k: len(levels[k]))
        for k in members:
            col_of[k] = col
            t = float(pd.to_numeric(levels[k][col], errors="coerce").sum()) if col else float("nan")
            rep["levels"][k] = {"source": g, "pop_column": col, "rows": int(len(levels[k])), "total": t}
        if not col:
            continue
        ft = rep["levels"][finest]["total"]
        for k in members:
            off = rep["levels"][k]["total"] / max(ft, 1e-9) - 1
            rep["levels"][k]["vs_finest_of_source"] = off
            if k != finest and abs(off) > tol:
                flags.append(f"{k}: {col} {off:+.2%} against {finest} (same source {g}: the AOI crop changed the source's total)")
    built = [lv for _, lv, _ in _H3_POP_LEVELS if lv in levels and col_of.get(lv)]
    finest_all = built[-1] if built else max((k for k in levels if col_of.get(k)), key=lambda k: len(levels[k]), default=None)
    rep["finest_level"] = finest_all
    if finest_all:
        col = col_of[finest_all]; ref = rep["levels"][finest_all]["total"]
        for r, f in (h3_by_resolution or {}).items():
            hc = col if col in f.columns else ("census_residents" if "census_residents" in f.columns else None)   # H3 may only keep census_residents
            if f is None or not len(f) or hc is None:
                continue
            t = float(pd.to_numeric(f[hc], errors="coerce").sum()); off = t / max(ref, 1e-9) - 1
            rep["h3"][str(r)] = {"pop_column": hc, "total": t, "vs_finest_level": off}
            if abs(off) > h3_tol:
                flags.append(f"h3 res {r}: {col} {off:+.2%} against {finest_all} (the level the cells were built from)")
    for fl in flags:
        print(f"[pipeline] WARNING consistency: {fl}")
    out = Path(city_dir) / "results" / "consistency.json"
    try:
        out.write_text(json.dumps(rep, indent=1))
    except OSError:
        pass


def _fix_part_columns(city_dir: Path, h3_by_resolution: dict, census_by_level: Optional[dict]) -> None:
    """Part/whole fixes applied before the downloads are written, so downloads and map agree."""
    for k, f in list((census_by_level or {}).items()):   # one row per unit (the AOI clip may cut it)
        if f is not None and "GEOID" in f.columns and f["GEOID"].duplicated().any():
            print(f"[pipeline] {k}: {int(f['GEOID'].duplicated().sum())} duplicate GEOID row(s) dropped")
            census_by_level[k] = f.drop_duplicates("GEOID", keep="first").reset_index(drop=True)
    for frames in (h3_by_resolution, census_by_level or {}):
        _population_follows_census(frames, Path(city_dir).name)
        _clip_worldpop_parts(frames)
        _sexes_from_ratio(frames)
        _clip_parts_to_wholes(frames)
    _drop_empty_columns(h3_by_resolution, census_by_level)
    try:
        _write_consistency(city_dir, h3_by_resolution, census_by_level)
    except Exception as exc:  # noqa: BLE001 -- the report must never stop a run
        print(f"[pipeline] consistency report failed: {type(exc).__name__}: {exc}")


def _drop_repeated_elections(groups: dict, stats_grid: Optional[gpd.GeoDataFrame]) -> Optional[gpd.GeoDataFrame]:
    """Drop repeated election columns from the grouped frames and the statistics grid."""
    # Hide repeated election columns when the dated elec_<scope>_<year>_* one exists.
    def _elec_dups(cols: Iterable) -> set:
        """Undated or MEDSL-style election columns that repeat a dated one."""
        import re
        cols = set(map(str, cols)); out = set()
        for c in cols:
            m = re.match(r"^elec_(national|state|municipal)_((?:left|right|other|democrat|republican)_share|turnout_rate|total_votes)$", c)
            if m and any(re.match(rf"^elec_{m.group(1)}_\d{{4}}(_party)?_{m.group(2)}$", d) for d in cols):
                out.add(c)
            m = re.match(r"^(\d{4})_(president|senate)_(.+)$", c)
            if m and any(d.startswith(f"elec_{'national' if m.group(2) == 'president' else 'state'}_{m.group(1)}_") for d in cols):
                out.add(c)
        return out
    for frames in groups.values():
        for k, v in list(frames.items()):
            if hasattr(v, "columns"):
                dd = _elec_dups(v.columns)
                if dd:
                    frames[k] = v.drop(columns=list(dd))
    if stats_grid is not None:
        dd = _elec_dups(stats_grid.columns)
        if dd:
            stats_grid = stats_grid.drop(columns=list(dd))
    return stats_grid


def _native_level(col: str) -> str:
    """Native unit of a source column, by its prefix ("" if not stated)."""
    from transitlos.map.build.sources import _metadata_source_for

    from .column_origins import LOADER_COLUMNS

    return next((o[1] for p, o in LOADER_COLUMNS.items() if col.startswith(p)), "") or _metadata_source_for(col)[1]


def _combined_allowed(gdf: pd.DataFrame, labels: dict) -> bool:
    """Whether the map may show people + workplaces: both counted at high resolution (``geohierarchy.resolution``)."""
    from geohierarchy.resolution import HIGH
    from pycensus.derived_columns import WORKPLACES_SOURCES
    from transitlos.map.build.native_resolution import label_of

    found = next((c for c in gdf.columns if isinstance(c, str) and c.endswith(tuple(f"_{s}" for s in WORKPLACES_SOURCES)) and _native_level(c)), None)
    people = next((c for c in gdf.columns if isinstance(c, str) and c != "population" and c.endswith("_population") and not c.startswith(("worldpop_", "gba_")) and _native_level(c)), None)
    of_people = HIGH if people is None else label_of([_native_level(people)], labels)   # without a census count: the 100 m grid
    of_workplaces = label_of([_native_level(found)], labels) if found else None
    if of_workplaces is None or of_people is None:   # no polygons to judge by
        return fine_workplaces_column(gdf) is not None
    return of_workplaces == HIGH and of_people == HIGH


def _drop_coarse_combined(gdf: Optional[pd.DataFrame], allowed: bool) -> None:
    """Remove people + workplaces columns, in place, unless `allowed`."""
    if gdf is not None and not allowed:
        combined = (POP_WORKPLACES_TOTAL_COLUMN, POP_WORKPLACES_DENSITY_COLUMN, GLOBAL_POP_AND_WORKPLACES_COLUMN, "workplaces_and_population_density")
        gdf.drop(columns=[c for c in combined if c in gdf.columns], inplace=True)


def relabel_cells(frames: dict, census_by_level: Optional[dict]) -> None:
    """Write `<prefix>_resolution` of every grid again from the polygons of the source's native level, in place.

    Grids stored before 2026-12-30 added the labels up from cell to cell. A label whose level has no polygons is dropped if it is not one.
    """
    from geohierarchy.resolution import NAMES
    from transitlos.map.build.native_resolution import INSIDE, cell_labels, match

    polygons = {k: v for k, v in (census_by_level or {}).items() if "geometry" in getattr(v, "columns", ())}
    for frame in frames.values():
        done: dict = {}
        for col in [c for c in getattr(frame, "columns", ()) if isinstance(c, str) and c.endswith("_resolution")]:
            level = _native_level(col.removesuffix("resolution") + "population")
            found = match(level, polygons) if level else None
            if found is None:   # a unit without polygons takes the larger one around it
                found = match(INSIDE.get(level.replace(" ", ""), ""), polygons)
            if found is not None and "h3_cell" in frame.columns:
                if level not in done:
                    done[level] = cell_labels(frame["h3_cell"].astype(str).tolist(), found)
                frame[col] = done[level]
            elif not frame[col].dropna().round(6).isin([-1, *NAMES]).all():
                frame.drop(columns=[col], inplace=True)


def filter_map_columns(
    city_dir: Path, h3_by_resolution: dict, census_by_level: Optional[dict], stats_grid: Optional[gpd.GeoDataFrame],
) -> Optional[gpd.GeoDataFrame]:
    """Drop historic and duplicate columns from the frames handed to the map (stored parquet keeps all).

    Writes `results/map_columns_dropped.json`.

    Args:
        city_dir: City folder.
        h3_by_resolution: {resolution: grid}, changed in place.
        census_by_level: {level: polygons}, changed in place.
        stats_grid: Grid of the statistics panel.

    Returns:
        The filtered statistics grid.
    """
    from pycensus.latest_columns import filter_map_frames, latest_column_filter

    from pycensus.global_names import add_global_names

    for frames in (h3_by_resolution, census_by_level or {}):
        for k, v in list(frames.items()):
            frames[k] = _add_gba_vs_census(v)
    stats_grid = _add_gba_vs_census(stats_grid)
    groups = {"h3": h3_by_resolution}
    if census_by_level:
        groups["census"] = census_by_level
    from transitlos.map.build.native_resolution import level_labels

    finest = max((v for v in h3_by_resolution.values() if hasattr(v, "columns")), key=lambda v: len(v.columns), default=stats_grid)
    combined = finest is not None and _combined_allowed(finest, level_labels(census_by_level))
    for frames in groups.values():   # grids from older checkpoints
        for k, v in list(frames.items()):
            frames[k] = add_global_names(v)
            _drop_coarse_combined(frames[k], combined)
    if stats_grid is not None:
        stats_grid = add_global_names(stats_grid)
        _drop_coarse_combined(stats_grid, combined)
        relabel_cells({0: stats_grid}, census_by_level)
    _population_follows_census(h3_by_resolution, Path(city_dir).name)
    if census_by_level:
        _population_follows_census(census_by_level, Path(city_dir).name)
    _sg0 = {"g": stats_grid} if stats_grid is not None else {}
    _population_follows_census(_sg0, Path(city_dir).name)
    stats_grid = _sg0.get("g", stats_grid)
    stats_grid = _compare_worldpop_with_census(city_dir, h3_by_resolution, census_by_level, stats_grid)
    _exclude_worldpop_twins(h3_by_resolution)   # after the comparison: a census copy is no twin
    _clip_worldpop_parts(h3_by_resolution)
    _sexes_from_ratio(h3_by_resolution)
    if census_by_level:
        _clip_worldpop_parts(census_by_level)
        _sexes_from_ratio(census_by_level)
    if stats_grid is not None:
        _sg1 = {"g": stats_grid}
        _clip_worldpop_parts(_sg1)
        _sexes_from_ratio(_sg1)
        stats_grid = _sg1["g"]
    # Hamburg: census_residents is named only above, so compare again where missing.
    for frames in (h3_by_resolution, census_by_level or {}):
        for k, v in list(frames.items()):
            if v is not None and GBA_VS_CENSUS_COLUMNS[0] not in v.columns:
                frames[k] = _add_gba_vs_census(v)
    if stats_grid is not None and GBA_VS_CENSUS_COLUMNS[0] not in stats_grid.columns:
        stats_grid = _add_gba_vs_census(stats_grid)
    _zero_fill_worldpop_differences(h3_by_resolution)
    if census_by_level:
        _zero_fill_worldpop_differences(census_by_level)
    if stats_grid is not None:
        _sg0 = {"g": stats_grid}
        _zero_fill_worldpop_differences(_sg0)
        stats_grid = _sg0["g"]
    _OLD_SHARE = {"population_overestimation_vs_census_share": "worldpop_overestimation_share", "population_underestimation_vs_census_share": "worldpop_underestimation_share"}
    for frames in groups.values():   # old share names
        for k, v in list(frames.items()):
            if any(c in v.columns for c in _OLD_SHARE):
                frames[k] = v.drop(columns=[o for o, n in _OLD_SHARE.items() if o in v.columns and n in v.columns]).rename(columns=_OLD_SHARE)
    if stats_grid is not None and any(c in stats_grid.columns for c in _OLD_SHARE):
        stats_grid = stats_grid.drop(columns=[o for o, n in _OLD_SHARE.items() if o in stats_grid.columns and n in stats_grid.columns]).rename(columns=_OLD_SHARE)
    from pycensus.latest_columns import minor_party_columns

    _all = [df for fr in groups.values() for df in fr.values() if hasattr(df, "columns")]
    _party_frames = [df for df in _all if any("_party_" in str(c) for c in df.columns)]
    _minor = minor_party_columns(max(_party_frames, key=len)) if _party_frames else set()
    if stats_grid is not None and _minor:
        stats_grid = stats_grid.drop(columns=[c for c in stats_grid.columns if c in _minor])
    filter_map_frames(groups, report_path=Path(city_dir) / "results" / "map_columns_dropped.json")
    stats_grid = _drop_repeated_elections(groups, stats_grid)
    force_development_resolution(h3_by_resolution)
    if stats_grid is not None:
        from pycensus.year_built import drop_intermediate_bands

        _, dropped = latest_column_filter(stats_grid.columns)
        stats_grid = drop_intermediate_bands(stats_grid)
        if dropped:
            stats_grid = stats_grid.drop(columns=[c for c in dropped if c in stats_grid.columns])
    from transitlos.web.mode_columns import page_columns

    for frames in groups.values():   # one transit share (motorized), walking apart
        for k, v in list(frames.items()):
            frames[k] = page_columns(v)
    return None if stats_grid is None else page_columns(stats_grid)


# Selectors list numeric columns in column order; `area_m2` is bookkeeping; congregations are not residents, so no share of them.
MAP_FIELD_EXCLUDE = frozenset({"area_m2", "usrc_congregations_share"})


def _map_field_rank(col: str) -> int:
    """Sort rank of a column in the map selectors (lower = offered first)."""
    if col == POP_WORKPLACES_DENSITY_COLUMN:
        # Residents + workplaces density outranks `pop_density`.
        return 0
    if col == "pop_density":
        return 1
    if col.endswith(("_share", "_rate")) or col.endswith("_density"):
        return 2
    if _is_rate_col(col):  # income/rent medians and means
        return 3
    return 4  # absolute counts


def _order_map_fields(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Order columns so relative variables come first; `transitlos.map.build` derives its selectors and defaults from column order.

    Non-numeric and excluded columns stay in front.
    """
    cols = list(gdf.columns)

    def _is_offered(col: str) -> bool:
        """Whether the column is offered in the selectors."""
        if col in MAP_FIELD_EXCLUDE:
            return False
        try:
            # As `build._numeric_field_candidates`: pandas extension dtypes raise in `np.issubdtype`.
            return bool(np.issubdtype(gdf[col].dtype, np.number))
        except TypeError:
            return False

    ordered = sorted(
        cols,
        key=lambda c: ((_map_field_rank(c), cols.index(c)) if _is_offered(c) else (-1, cols.index(c))),
    )
    return gdf[ordered]


def _apply_map_field_policy() -> None:
    """Keep `MAP_FIELD_EXCLUDE` out of the map selectors and prefer pop+workplaces density for circle size.

    Idempotent monkeypatch of `transitlos.map.build`.
    """
    from transitlos.map import build as _map_build

    _map_build._FIELD_EXCLUDE.update(MAP_FIELD_EXCLUDE)   # in place: every module of the build holds this set

    # Circle size default is hard-coded in `build.py`: wrap the two emitters to prefer `pop_workplaces_density`.
    _original_control_panel_html = _map_build._control_panel_html
    _original_control_panel_js = _map_build._control_panel_js
    _preferred: dict[str, Optional[str]] = {"circle_field": None}

    def _control_panel_html_preferring_pop_workplaces(
        circle_fields: list, opacity_fields: list, default_circle_field: Optional[str] = None,
    ) -> str:
        # The default stays the one of the build (population).
        """Record the default circle field and call the original."""
        _preferred["circle_field"] = default_circle_field
        return _original_control_panel_html(circle_fields, opacity_fields, default_circle_field)

    def _control_panel_js_preferring_pop_workplaces(
        map_var: str, default_circle_field: Optional[str], *args: Any, **kwargs: Any,
    ) -> str:
        # Runs after the html call above.
        """Call the original with the recorded default circle field."""
        if _preferred["circle_field"] is not None:
            default_circle_field = _preferred["circle_field"]
        return _original_control_panel_js(map_var, default_circle_field, *args, **kwargs)

    _map_build._control_panel_html = _control_panel_html_preferring_pop_workplaces
    _map_build._control_panel_js = _control_panel_js_preferring_pop_workplaces


def _ensure_worldpop_shares(h3_by_resolution: dict) -> list:
    """Add missing `worldpop_*_share` columns in place; returns the names added."""
    added = set()
    for res, gdf in (h3_by_resolution or {}).items():
        for share, candidates in SHARE_COLUMNS.items():
            if not share.startswith("worldpop_") or share in gdf.columns:
                continue
            for num, den in candidates:
                if num in gdf.columns and den in gdf.columns:
                    d = pd.to_numeric(gdf[den], errors="coerce").to_numpy(dtype=float)
                    n = pd.to_numeric(gdf[num], errors="coerce").to_numpy(dtype=float)
                    gdf[share] = np.where(d > 0, n / np.where(d > 0, d, 1.0), np.nan)
                    added.add(share)
                    break
    return sorted(added)


def _exclude_worldpop_twins(h3_by_resolution: dict) -> set:
    """Hide bare columns identical to their `worldpop_` twin from the map; returns their names."""
    from transitlos.map import build as _map_build

    if not h3_by_resolution:
        return set()
    grid = h3_by_resolution[max(h3_by_resolution)]
    cols = set(grid.columns)
    dropped = set()
    for twin in [c for c in cols if c.startswith("worldpop_")]:
        bare = twin[len("worldpop_"):]
        candidates = [bare] + (["pop_density"] if bare == "population_density" else [])
        for name in candidates:
            if name in cols and name != twin:
                try:
                    a = np.asarray(grid[name], dtype=float)
                    b = np.asarray(grid[twin], dtype=float)
                    same = a.shape == b.shape and np.allclose(a, b, rtol=1e-6, atol=1e-9, equal_nan=True)
                except Exception:  # noqa: BLE001 -- non-numeric columns are never twins
                    same = False
                if same:
                    dropped.add(name)
    _map_build._FIELD_EXCLUDE = set(_map_build._FIELD_EXCLUDE) | dropped
    return dropped


def _order_map_fields_polars(df: pl.DataFrame) -> pl.DataFrame:
    """Polars version of `_order_map_fields`."""
    cols = list(df.columns)

    def _is_offered(col: str) -> bool:
        """Whether the column is offered in the selectors."""
        return col not in MAP_FIELD_EXCLUDE and df.schema[col].is_numeric()

    ordered = sorted(
        cols,
        key=lambda c: ((_map_field_rank(c), cols.index(c)) if _is_offered(c) else (-1, cols.index(c))),
    )
    return df.select(ordered)
