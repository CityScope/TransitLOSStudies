"""One page over all city maps: each city's `map.html` in an iframe, with a city selector,
a cross-city stats panel and downloads.

    uv run python code/combined_map.py     # from city_science_network/

Writes `combined_map.html` (and `<city>/combined_map.html`), `world_quantiles*.json`, `scoring_all.json`, `corr_all.json`, `pot_all.json`.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # city_science_network/

try:
    from code.city_config import CITY_CONFIGS
except ImportError:
    # Bare script: the stdlib `code` module shadows this package until ROOT leads sys.path.
    sys.modules.pop("code", None)
    sys.path.insert(0, str(ROOT))
    from code.city_config import CITY_CONFIGS

from transitlos.map import build_download_panel_block
# The per-city stats panel's parts, re-pointed at the selected city's data.
from transitlos.map.build import _stats_panel_helper_js
from transitlos.map.build import _stats_panel_html
from transitlos.map.build import _stats_panel_js
from fancymaps.map.maplibre import _custom_select_js
from fancymaps.panels.shared import SHARED

# (key, display name, city folder); `_available_cities` drops the cities without a built `map.html`.
COMBINED_NAMES = {"gipuzkoa": "Gipuzkoa/Donostia"}
CITY_MANIFEST = tuple(
    (key, COMBINED_NAMES.get(key, cfg.display_name), key) for key, cfg in CITY_CONFIGS.items()
)


# Weight / count columns of the stats panel; keep in step with `studytools.pipeline.WEIGHT_COLUMN_CANDIDATES`.
WEIGHT_COLUMN_CANDIDATES = (
    # Global-schema names, comparable between cities.
    ("population", "Population"),
    ("households", "Households"),
    ("adultPopulation", "Adult population"),
    ("femalePopulation", "Female population"),
    ("malePopulation", "Male population"),
    ("under18Population", "Population under 18"),
    ("over65Population", "Population over 65"),
    ("urbanPopulation", "Urban population"),
    ("cars", "Cars"),
    ("educationPrimaryOrLessPopulation", "Population, primary education or less"),
    ("educationSecondaryPopulation", "Population, secondary education"),
    ("educationUniversityPopulation", "Population, university education"),
    ("educationOtherTertiaryPopulation", "Population, other tertiary education"),
    ("laborForce", "Labor force"),
    ("employedResidents", "Employed residents"),
    ("unemployedResidents", "Unemployed residents"),
    ("workplaces", "Workplaces"),
    ("carCommuters", "Car commuters"),
    ("publicTransportCommuters", "Public transport commuters"),
    ("walkCommuters", "Walk commuters"),
    ("bikeCommuters", "Bike commuters"),
    ("motorcycleCommuters", "Motorcycle commuters"),
    ("motorcycleHouseholds", "Motorcycle households"),
    ("bicycleHouseholds", "Bicycle households"),
    ("carHouseholds", "Car households"),
    ("twoCarHouseholds", "Two-car households"),
    ("povertyPopulation", "Poverty population"),
    ("foreignBornPopulation", "Foreign-born population"),
    ("ethnoculturalMinority", "Minority-ethnicity population"),
    ("religiousPopulation", "Religious population"),
    ("minorityReligionPopulation", "Minority-religion population"),
    ("populationAndWorkplaces", "Population and workplaces"),
    ("worldpop_malePopulation", "Male population (WorldPop)"),
    ("worldpop_femalePopulation", "Female population (WorldPop)"),
    ("worldpop_under18Population", "Population under 18 (WorldPop)"),
    ("worldpop_over65Population", "Population over 65 (WorldPop)"),
    ("worldpop_adultPopulation", "Adult population (WorldPop)"),
    ("worldpop_urbanPopulation", "Urban population (WorldPop)"),
    ("worldpop_residents", "Residents (WorldPop)"),
)


# Initial Regression/ANOVA columns; the page replaces them with the keys of the selected city's data.
ANOVA_REGRESSION_COLUMNS = (
    ("pop_density", "Population density"),
    ("pop_workplaces_density", "Population + workplaces density"),
    ("population_density", "Population density (census)"),
    ("worldpop_population_density", "Population density (WorldPop)"),
    ("workplaces_density", "Workplaces density"),
    ("workplaces_and_population_density", "Workplaces + population density"),
    ("workplaces_share", "Workplaces share"),
)


#: Scoring tab of the overview (no city chosen).
_FRONT = Path(__file__).resolve().parents[3] / "transitLOS" / "src" / "transitlos" / "web" / "frontend"
_SCORING_TAB_JS = "<script>" + (_FRONT / "modesplit.js").read_text() + "</script>\n<script>" + (_FRONT / "score_donut.js").read_text() + "</script>\n<script>" + (_FRONT / "score_money.js").read_text() + "</script>\n<script>" + (_FRONT / "score_rank.js").read_text() + "</script>\n<script>" + (_FRONT / "dotcard.js").read_text() + "</script>\n<script>" + (_FRONT / "share_curves.js").read_text() + "</script>\n<script>" + (_FRONT / "share_response.js").read_text() + "</script>\n<script>" + (_FRONT / "score.js").read_text() + "</script>\n<script>" + (_FRONT / "score_config.js").read_text() + "</script>\n" + (Path(__file__).parent / "globe_scoring.js").read_text()


def _read_summary(city_dir: Path) -> dict:
    """Medians, column stats and marker position of a city's `results/summary.json`."""
    metro_median = None
    core_median = None
    metro_median_by_weight: dict = {}
    core_median_by_weight: dict = {}
    column_stats = {"metro": {}, "core": {}}
    aoi_center = None
    summary_path = city_dir / "results" / "summary.json"
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text())
            metro_median = summary.get("metro_median_access")
            core_median = summary.get("core_median_access")
            metro_median_by_weight = summary.get("metro_median_access_by_weight", {}) or {}
            core_median_by_weight = summary.get("core_median_access_by_weight", {}) or {}
            column_stats = summary.get("column_stats", column_stats)
            # [lon, lat] of the overview marker; None = no marker.
            aoi_center = summary.get("aoi_center")
        except (json.JSONDecodeError, OSError):
            pass
    # Older summaries lack the by-weight dicts: fill "population" from the plain medians.
    if "population" not in metro_median_by_weight and metro_median is not None:
        metro_median_by_weight = {**metro_median_by_weight, "population": metro_median}
    if "population" not in core_median_by_weight and core_median is not None:
        core_median_by_weight = {**core_median_by_weight, "population": core_median}
    return {
        "center": aoi_center,
        "metro_median_access": metro_median,
        "core_median_access": core_median,
        "metro_median_access_by_weight": metro_median_by_weight,
        "core_median_access_by_weight": core_median_by_weight,
        "column_stats": column_stats,
    }


def _metro_population(city_dir: Path) -> float | None:
    """Metro population: sum of the per-cell `population` of `results/stats_data.json`."""
    metro_total_population = None
    stats_data_path = city_dir / "results" / "stats_data.json"
    if stats_data_path.exists():
        try:
            stats_data = json.loads(stats_data_path.read_text())
            pop_arr = (stats_data.get("metro") or {}).get("population")
            if pop_arr:
                metro_total_population = float(sum(v for v in pop_arr if v is not None))
        except (json.JSONDecodeError, OSError, TypeError):
            pass
    return metro_total_population


def _downloads_manifest(city_dir: Path) -> dict | None:
    """The city's `results/downloads_manifest.json`, None without downloads."""
    downloads_manifest = None
    downloads_manifest_path = city_dir / "results" / "downloads_manifest.json"
    if downloads_manifest_path.exists():
        try:
            downloads_manifest = json.loads(downloads_manifest_path.read_text())
        except (json.JSONDecodeError, OSError):
            pass
    return downloads_manifest


def _map_zooms(map_path: Path) -> tuple[int | None, int | None]:
    """Initial zoom and overview-exit zoom read from a built `map.html` (None if absent)."""
    city_switch_zoom = None
    city_overview_exit_zoom = None
    try:
        html_text = map_path.read_text(encoding="utf-8", errors="ignore")
        _m = re.search(r"zoom:\s*(\d+)", html_text)
        if _m:
            city_switch_zoom = int(_m.group(1))
        # Much lower than the switch zoom (`fancymaps.map.maplibre._bbox_fit_zoom`).
        _m2 = re.search(r"__overviewExitZoom\s*=\s*(\d+)", html_text)
        if _m2:
            city_overview_exit_zoom = int(_m2.group(1))
    except OSError:
        pass
    return city_switch_zoom, city_overview_exit_zoom


def _available_cities() -> list[dict]:
    """Cities from `CITY_MANIFEST` whose `map.html` actually exists on disk."""
    out = []
    for key, fallback_name, rel_dir in CITY_MANIFEST:
        city_dir = (ROOT / rel_dir).resolve()
        map_path = city_dir / "map.html"
        if not map_path.exists():
            continue
        # The name comes from `CITY_MANIFEST`, never from `summary.json`.
        display_name = fallback_name
        summary = _read_summary(city_dir)
        metro_total_population = _metro_population(city_dir)
        downloads_manifest = _downloads_manifest(city_dir)
        city_switch_zoom, city_overview_exit_zoom = _map_zooms(map_path)
        out.append(
            {
                "key": key,
                "display_name": display_name,
                # Paths are relative to ROOT, where combined_map.html lives.
                "map_src": f"{rel_dir}/map.html",
                "switch_zoom": city_switch_zoom,
                "overview_exit_zoom": city_overview_exit_zoom,
                "downloads_base_path": f"{rel_dir}/results",
                "downloads_manifest": downloads_manifest,
                "center": summary["center"],
                "metro_total_population": metro_total_population,
                **{k: v for k, v in summary.items() if k != "center"},
            }
        )
    return out


_PAGE_TEMPLATE = (Path(__file__).resolve().parent / "combined_map_page.html").read_text(encoding="utf-8")


def build_world_quantiles(root: Path | None = None) -> Path:
    """Write `world_quantiles.json`: 101 quantiles per statistic over the res-7 cells of all cities.

    Also writes `world_quantiles9.json` from the res-9 popup cells.
    """
    import json

    import numpy as np

    root = Path(root) if root else Path(__file__).resolve().parent.parent
    columns: dict = {}
    for f in sorted(root.glob("*/results/stats_data.json")):
        try:
            metro = json.loads(f.read_text(encoding="utf-8")).get("metro") or {}
        except Exception:  # noqa: BLE001 -- results being written: skip
            continue
        for k, v in metro.items():
            if k != "h3_cell" and isinstance(v, list):
                columns.setdefault(k, []).append(np.array([np.nan if x is None else x for x in v], dtype="float64"))
    table = {}
    for k, parts in columns.items():
        arr = np.concatenate(parts)
        arr = arr[np.isfinite(arr)]
        if len(arr) > 1:
            table[k] = [float(f"{x:.5g}") for x in np.percentile(arr, np.arange(101))]
    out = root / "world_quantiles.json"
    out.write_text(json.dumps(table, separators=(",", ":")))
    try:   # res-9 popups' "All places" table
        import pandas as pd

        from transitlos.map.popup_cells import world_quantiles

        frames = [pd.read_parquet(f) for f in sorted(root.glob("*/results/map_inputs_checkpoint/popup9_cells.parquet"))]
        if frames:
            world_quantiles(frames, str(root / "world_quantiles9.json"))
    except Exception as exc:  # noqa: BLE001
        print(f"[combined] world_quantiles9 skipped: {exc!r}", flush=True)
    return out


_WRAPPER_URL = (Path(__file__).resolve().parent / "wrapper_url.js").read_text(encoding="utf-8")   # URL follows the open city
_LOOK = "".join("<script>" + (_FRONT / f).read_text(encoding="utf-8") + "</script>\n" for f in ("statsui.js", "cliptext.js"))   # look of the city maps
_WRAPPER_AREA_SYNC = (Path(__file__).resolve().parent / "wrapper_area_sync.js").read_text(encoding="utf-8")


def _write_overview_tables() -> None:
    """Write `scoring_all.json`, `corr_all.json` and `pot_all.json` next to the combined map."""
    # ranking/ comes from scoring/build_ranking.py; the scoring table is written here.
    sys.path.insert(0, str(ROOT / "scoring"))
    import map_data as _md

    _tab = _md.table(json.loads((_md.RESULTS / "share_r2.json").read_text()), _md._published())
    (ROOT / "scoring_all.json").write_text(json.dumps({"table": _tab, "presets": json.loads((ROOT / "scoring" / "presets" / "city_score.json").read_text())}))
    import pooled_stats as _ps

    _cities = [p.name for p in sorted(ROOT.iterdir()) if (p / "results" / "stats_data.json").is_file()]
    _ps.write(_cities, {r["city"]: r.get("name", r["city"]) for r in json.loads((ROOT / "scoring_all.json").read_text())["table"]})


def _stats_block(cities: list[dict]) -> str:
    """Stats panel of the combined page; also writes its two tables."""
    from transitlos.map.place_ranking import place_ranking_script

    # Ranking compares the cities; the other tabs use the selected city's cells (`fetch_prefix=""`).
    import transitlos.map.build as _build_mod
    _build_mod._ACTIVE_AREAS[:] = ["metro", "core", "official", "municipality"]
    place_rank_manifest = [{"key": c["key"], "label": c["display_name"]} for c in cities]
    count_fields = [key for key, _label in WEIGHT_COLUMN_CANDIDATES]
    regression_fields = [key for key, _label in ANOVA_REGRESSION_COLUMNS]
    stats_panel_html = _stats_panel_html(
        regression_fields, count_fields,
        enable_place_comparison=True, has_multi_area=True,
        # [] renders the empty Metadata table; the page fills it (`__renderMetadataTab`).
        metadata_rows=[],
        place_manifest=place_rank_manifest,
    )
    stats_panel_js = _stats_panel_js(
        regression_fields, is_us=False, region="global",
        enable_place_comparison=True, has_multi_area=True,
        place_rank_fetch_prefix="",
        place_manifest=place_rank_manifest,
    )
    _write_overview_tables()
    stats_panel_block_html = (
        # The helpers the panel script needs, which a city map gets from other scripts.
        _stats_panel_helper_js()
        + __import__("transitlos.map.col_select", fromlist=["world_tier_script"]).world_tier_script()   # global column names only
        + stats_panel_html
        + "<script>\nwindow.addEventListener('load', function() {\n"
        + stats_panel_js
        + "\n});\n</script>\n"
        + place_ranking_script("ranking") + _SCORING_TAB_JS
    )
    return stats_panel_block_html


def _download_panel(cities: list[dict]) -> str:
    """Download panel for the cities with a downloads manifest; empty string if none."""
    download_cities = [c for c in cities if c["downloads_manifest"]]
    download_panel_html = ""
    if download_cities:
        download_place_options = [
            {"value": c["key"], "label": c["display_name"], "base_path": c["downloads_base_path"]}
            for c in download_cities
        ]
        download_manifests_json = json.dumps({c["key"]: c["downloads_manifest"] for c in download_cities})
        download_panel_html = build_download_panel_block(
            download_manifests_json, place_options=download_place_options,
        )
    return download_panel_html


def build_combined_map(out_path: Path | None = None) -> Path:
    """Write the combined map from the cities that have a `map.html`; returns its path.

    Raises RuntimeError if no city map exists.
    """
    cities = _available_cities()
    if not cities:
        raise RuntimeError("No city map.html found under CITY_MANIFEST -- nothing to combine.")
    build_world_quantiles()   # "All places" percentiles of the city popups
    # Best first: the default city is the best-scoring one.
    cities.sort(
        key=lambda c: (c["metro_median_access"] is None, -(c["metro_median_access"] or 0))
    )

    dropdown_options = "".join(
        f'<div class="opt{" active" if i == 0 else ""}" data-key="{c["key"]}">{c["display_name"]}</div>'
        for i, c in enumerate(cities)
    )
    stats_panel_block_html = _stats_block(cities)
    download_panel_html = _download_panel(cities)
    html = _PAGE_TEMPLATE.format(
        initial_src=cities[0]["map_src"],
        initial_key_json=json.dumps(cities[0]["key"]),
        dropdown_options=dropdown_options,
        cities_json=json.dumps(cities),
    )
    # Not through `.format()`: these blocks contain braces.
    html = html.replace("<!--STATS_PANEL-->", stats_panel_block_html)
    html = html.replace("<!--DOWNLOAD_PANEL-->", download_panel_html)
    html = html.replace("<!--CUSTOM_SELECT_JS-->", _custom_select_js() + "<script>" + (SHARED / "selects.js").read_text(encoding="utf-8") + "</script>\n")
    html = html.replace("fetch(\"\" + placeKey + '/results/stats_data.json')", "Promise.resolve({ok: false})")   # other places' full data is not published
    out_path = out_path or (ROOT / "combined_map.html")
    from transitlos.map.col_info import col_info_script
    _i = html.rfind('</body>')
    html = html[:_i] + col_info_script([], None) + _WRAPPER_AREA_SYNC + _WRAPPER_URL + _LOOK + html[_i:]
    from transitlos.map.buildstamp import write_stamped
    write_stamped(out_path, html)
    for c in cities:   # /<city>/ opens the same page on that city
        d = out_path.parent / c["key"]
        if d.is_dir():
            (d / "combined_map.html").write_text(out_path.read_text(encoding="utf-8").replace("<head>", '<head><base href="../">', 1), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    path = build_combined_map()
    print(f"[combined_map] wrote {path}")
