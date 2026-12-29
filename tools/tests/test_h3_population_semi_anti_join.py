"""The semi/anti join split of `population_and_access_to_h3` gives the kept and dropped cells of an `on_street` flag filter.
"""

import polars as pl


def _old_kept_dropped(pop_h3: pl.DataFrame, access_h3: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Reference: join an `on_street` flag, then filter."""
    joined = pop_h3.join(
        access_h3.select("h3_cell").unique().with_columns(pl.lit(True).alias("on_street")),
        on="h3_cell",
        how="left",
    ).with_columns(pl.col("on_street").fill_null(False))
    kept = joined.filter(pl.col("on_street")).drop("on_street")
    dropped = joined.filter(~pl.col("on_street") & (pl.col("population") > 0)).drop("on_street")
    return kept, dropped


def _new_kept_dropped(pop_h3: pl.DataFrame, access_h3: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Semi/anti join, as in `population_and_access_to_h3`."""
    touching = access_h3.select("h3_cell").unique()
    kept = pop_h3.join(touching, on="h3_cell", how="semi")
    dropped = pop_h3.join(touching, on="h3_cell", how="anti").filter(pl.col("population") > 0)
    return kept, dropped


def _make_frames():
    """Population and access tables."""
    pop_h3 = pl.DataFrame(
        {
            "h3_cell": ["a", "b", "c", "d", "e", "f"],
            "population": [10.0, 20.0, 0.0, 5.0, 0.0, 30.0],
        }
    )
    # "b" is repeated; "c", "e": no street, no people; "d", "f": no street, people; "g": no population row
    access_h3 = pl.DataFrame(
        {
            "h3_cell": ["a", "b", "b", "g"],
            "level_of_service": [1.0, 2.0, 2.0, 3.0],
        }
    )
    return pop_h3, access_h3


def test_semi_anti_join_matches_old_on_street_filter():
    """Both ways give the same rows."""
    pop_h3, access_h3 = _make_frames()

    old_kept, old_dropped = _old_kept_dropped(pop_h3, access_h3)
    new_kept, new_dropped = _new_kept_dropped(pop_h3, access_h3)

    assert set(old_kept["h3_cell"].to_list()) == set(new_kept["h3_cell"].to_list()) == {"a", "b"}
    assert set(old_dropped["h3_cell"].to_list()) == set(new_dropped["h3_cell"].to_list()) == {"d", "f"}

    assert old_kept.sort("h3_cell")["population"].to_list() == new_kept.sort("h3_cell")["population"].to_list()
    assert (
        old_dropped.sort("h3_cell")["population"].to_list()
        == new_dropped.sort("h3_cell")["population"].to_list()
    )


def test_semi_anti_join_excludes_zero_population_roadless_cells():
    """Empty roadless cells are not dropped rows."""
    pop_h3, access_h3 = _make_frames()
    _, new_dropped = _new_kept_dropped(pop_h3, access_h3)
    assert "c" not in new_dropped["h3_cell"].to_list()


def test_semi_join_ignores_access_h3_cells_absent_from_pop_h3():
    """No row is made for access-only cells."""
    pop_h3, access_h3 = _make_frames()
    new_kept = pop_h3.join(access_h3.select("h3_cell").unique(), on="h3_cell", how="semi")
    assert "g" not in new_kept["h3_cell"].to_list()
