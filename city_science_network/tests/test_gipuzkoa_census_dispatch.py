"""Census routing: Gipuzkoa uses the generic Spain/INE join (INE has sections, Eustat only municipalities).
"""

from __future__ import annotations

from code.city_config import CITY_CONFIGS, _census_supported
from studytools import pipeline as P
from conftest import patch_everywhere


def test_gipuzkoa_routes_to_generic_spain():
    """No census override."""
    gipuzkoa = CITY_CONFIGS["gipuzkoa"]
    assert gipuzkoa.country == "ESP"
    assert gipuzkoa.census_module is None
    assert gipuzkoa.uses_census is True


def test_census_module_override_beats_country_mapping():
    # Without an override, country="ESP" resolves to pycensus.clients.ine.
    """An override wins."""
    assert _census_supported("ESP", census_module=None) is True  # pycensus.spain exists
    assert _census_supported("ESP", census_module="euskadi") is True  # overridden, pycensus.euskadi exists
    assert _census_supported("ESP", census_module="does_not_exist") is False


def test_census_module_defaults_to_none_for_every_city():
    """No city has an override."""
    for key, config in CITY_CONFIGS.items():
        assert config.census_module is None, f"{key} unexpectedly has census_module={config.census_module!r}"


def test_join_census_dispatches_generic_spain_for_gipuzkoa(monkeypatch, capsys):
    """Spain join, "ine_" prefix."""
    calls = {}

    def fake_join_polygon_stats(h3_grid, aoi, states, levels, cache_dir, loader, keep_columns, prefix):
        # keep the first call with a prefix: the census join
        """Records the arguments."""
        calls.setdefault("all", []).append(prefix)
        if "prefix" not in calls and prefix:
            calls["prefix"] = prefix
            calls["keep_columns"] = keep_columns
            calls["levels"] = levels
        return h3_grid

    patch_everywhere(monkeypatch, P, "_join_polygon_stats", fake_join_polygon_stats)
    monkeypatch.setattr("studytools.pipeline.spain_modes.join_mode_shares", lambda grid, cache_dir: grid)

    gipuzkoa = CITY_CONFIGS["gipuzkoa"]
    result = P._join_census(
        h3_grid="fake_h3_grid",
        aoi="fake_aoi",
        states=None,
        census_levels=("blockgroup",),
        cache_dir="fake_cache_dir",
        country=gipuzkoa.country,
        census_module=gipuzkoa.census_module,
    )

    assert result == "fake_h3_grid"
    assert calls["prefix"] == "ine_"
    assert calls["keep_columns"] == P.SPAIN_KEEP_COLUMNS
    assert calls["levels"] == P.SPAIN_LEVELS
    captured = capsys.readouterr()
    assert "not yet supported" not in captured.out


def test_join_census_still_dispatches_euskadi_when_explicitly_requested(monkeypatch, capsys):
    """Euskadi by override."""
    calls = {}

    def fake_join_polygon_stats(h3_grid, aoi, states, levels, cache_dir, loader, keep_columns, prefix):
        """Records the arguments."""
        calls["prefix"] = prefix
        calls["keep_columns"] = keep_columns
        return h3_grid

    patch_everywhere(monkeypatch, P, "_join_polygon_stats", fake_join_polygon_stats)

    result = P._join_census(
        h3_grid="fake_h3_grid",
        aoi="fake_aoi",
        states=None,
        census_levels=("blockgroup",),
        cache_dir="fake_cache_dir",
        country="ESP",
        census_module="euskadi",
    )

    assert result == "fake_h3_grid"
    assert calls["prefix"] == "eustat_"
    assert calls["keep_columns"] == P.EUSKADI_KEEP_COLUMNS
    captured = capsys.readouterr()
    assert "not yet supported" not in captured.out


def test_join_census_dispatches_germany(monkeypatch, capsys):
    """Germany uses Destatis."""
    calls = {}

    def fake_join_polygon_stats(h3_grid, aoi, states, levels, cache_dir, loader, keep_columns, prefix):
        # keep the first call with a prefix: the census join
        """Records the arguments."""
        calls.setdefault("all", []).append(prefix)
        if "prefix" not in calls and prefix:
            calls["prefix"] = prefix
            calls["keep_columns"] = keep_columns
            calls["levels"] = levels
        return h3_grid

    patch_everywhere(monkeypatch, P, "_join_polygon_stats", fake_join_polygon_stats)
    patch_everywhere(monkeypatch, P, "_join_zensus_grid_population", lambda grid, *args, **kwargs: grid)      # would download

    result = P._join_census(
        h3_grid="fake_h3_grid",
        aoi="fake_aoi",
        states=None,
        census_levels=("blockgroup",),
        cache_dir="fake_cache_dir",
        country="DEU",
        census_module=None,
    )

    assert result == "fake_h3_grid"
    assert calls["prefix"] == "destatis_"
    assert calls["keep_columns"] == P.GERMANY_KEEP_COLUMNS
    # "grid" is joined separately
    assert calls["levels"] == P.GERMANY_ADMIN_LEVELS
    captured = capsys.readouterr()
    assert "not yet supported" not in captured.out
