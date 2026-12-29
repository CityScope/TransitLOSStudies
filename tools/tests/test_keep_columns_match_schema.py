"""Every name of the pipeline's `*_KEEP_COLUMNS` sets is produced by the pyCensus schema: a renamed column would otherwise drop silently from the census join.
"""

from studytools import pipeline as P

from pycensus.clients.us_census.acs5.schema import SCHEMA as ACS5_SCHEMA
from pycensus.clients.us_census.dhc.schema import SCHEMA as DHC_SCHEMA
from pycensus.economy.employment.regions.usa.lodes_wac.schema import SCHEMA as LODES_WAC_SCHEMA
from pycensus.economy.employment.regions.germany.ba.schema import SCHEMA as GERMANY_BA_SCHEMA
from pycensus.clients.inegi.inegi.schema import SCHEMA as INEGI_SCHEMA
from pycensus.clients.eustat.eustat.schema import SCHEMA as EUSKADI_SCHEMA
from pycensus.clients.ine.ine.schema import SCHEMA as SPAIN_SCHEMA
from pycensus.clients.ine.censo2021.schema import SCHEMA as SPAIN_CENSO2021_SCHEMA
from pycensus.clients.cbs.cbs.schema import SCHEMA as ISRAEL_SCHEMA
from pycensus.clients.moi.moi.schema import SCHEMA as TAIWAN_MOI_SCHEMA
from pycensus.clients.ine_chile.ine.schema import SCHEMA as CHILE_INE_SCHEMA
from pycensus.economy.poverty.regions.chile.casen.schema import SCHEMA as CHILE_CASEN_SCHEMA
from pycensus.clients.statcan.statcan.schema import SCHEMA as CANADA_SCHEMA
from pycensus.clients.estadisticaad.estadisticaad.schema import SCHEMA as ANDORRA_SCHEMA


def _all_prefixed_columns(schema) -> set[str]:
    """All column names of a schema."""
    return {schema.prefixed(name) for name in schema.columns}


def test_acs_keep_columns_match_current_acs5_schema():
    """ACS names exist in the schema."""
    valid = _all_prefixed_columns(ACS5_SCHEMA)
    stale = P.ACS_KEEP_COLUMNS - valid
    assert not stale, (
        f"ACS_KEEP_COLUMNS contains columns not produced by the current acs5 "
        f"schema (stale after a pyCensus rename?): {sorted(stale)}"
    )


def test_dhc_keep_columns_match_current_dhc_schema():
    """DHC names exist in the schema."""
    valid = _all_prefixed_columns(DHC_SCHEMA)
    stale = P.DHC_KEEP_COLUMNS - valid
    assert not stale, (
        f"DHC_KEEP_COLUMNS contains columns not produced by the current dhc "
        f"schema (stale after a pyCensus rename?): {sorted(stale)}"
    )


def test_lodes_keep_columns_match_current_lodes_wac_schema():
    """LODES names exist in the schema."""
    valid = _all_prefixed_columns(LODES_WAC_SCHEMA)
    stale = P.LODES_KEEP_COLUMNS - valid
    assert not stale, (
        f"LODES_KEEP_COLUMNS contains columns not produced by the current "
        f"lodes_wac schema (stale after a pyCensus rename?): {sorted(stale)}"
    )


def test_germany_ba_keep_columns_match_current_ba_schema():
    """GERMANY_BA names exist in the schema."""
    valid = _all_prefixed_columns(GERMANY_BA_SCHEMA)
    stale = P.GERMANY_BA_KEEP_COLUMNS - valid
    assert not stale, (
        f"GERMANY_BA_KEEP_COLUMNS contains columns not produced by the current "
        f"germany.ba schema (stale after a pyCensus rename?): {sorted(stale)}"
    )


def test_inegi_keep_columns_match_current_inegi_schema():
    """INEGI names exist in the schema."""
    valid = _all_prefixed_columns(INEGI_SCHEMA)
    stale = P.INEGI_KEEP_COLUMNS - valid
    assert not stale, (
        f"INEGI_KEEP_COLUMNS contains columns not produced by the current "
        f"inegi schema (stale after a pyCensus rename?): {sorted(stale)}"
    )


def test_euskadi_keep_columns_match_current_euskadi_schema():
    """EUSKADI names exist in the schema."""
    valid = _all_prefixed_columns(EUSKADI_SCHEMA)
    stale = P.EUSKADI_KEEP_COLUMNS - valid
    assert not stale, (
        f"EUSKADI_KEEP_COLUMNS contains columns not produced by the current "
        f"euskadi eustat schema (stale after a pyCensus rename?): {sorted(stale)}"
    )


def test_spain_keep_columns_match_current_spain_schemas():
    """Spain merges `ine` and `censo2021`; any name of either is valid with the `ine_` prefix."""
    # censo2021 columns are also kept under their own prefix
    valid = {f"ine_{name}" for name in SPAIN_SCHEMA.columns} | {
        f"{pre}{name}" for name in SPAIN_CENSO2021_SCHEMA.columns for pre in ("ine_", "censo2021_")
    }
    valid |= set(P._schema_columns("spain", "adrh", "ine_"))   # the ADRH income atlas, kept under "ine_" too
    stale = P.SPAIN_KEEP_COLUMNS - valid
    assert not stale, (
        f"SPAIN_KEEP_COLUMNS contains columns not produced by the current "
        f"spain ine/censo2021 schemas (stale after a pyCensus rename?): {sorted(stale)}"
    )


def test_israel_keep_columns_match_current_israel_cbs_schema():
    """ISRAEL names exist in the schema."""
    valid = _all_prefixed_columns(ISRAEL_SCHEMA)
    stale = P.ISRAEL_KEEP_COLUMNS - valid
    assert not stale, (
        f"ISRAEL_KEEP_COLUMNS contains columns not produced by the current "
        f"israel cbs schema (stale after a pyCensus rename?): {sorted(stale)}"
    )


def test_taiwan_keep_columns_match_current_moi_schema():
    """Age brackets from MOI RIS ODRP014."""
    valid = _all_prefixed_columns(TAIWAN_MOI_SCHEMA)
    stale = P.TAIWAN_KEEP_COLUMNS - valid
    assert not stale, (
        f"TAIWAN_KEEP_COLUMNS contains columns not produced by the current "
        f"taiwan moi schema (stale after a pyCensus rename?): {sorted(stale)}"
    )


def test_chile_ine_keep_columns_match_current_ine_schema():
    """Chile INE names exist in the schema."""
    valid = _all_prefixed_columns(CHILE_INE_SCHEMA)
    stale = P.CHILE_KEEP_COLUMNS - valid
    assert not stale, (
        f"CHILE_KEEP_COLUMNS contains columns not produced by the current "
        f"chile ine schema (stale after a pyCensus rename?): {sorted(stale)}"
    )


def test_chile_casen_keep_columns_match_current_casen_schema():
    """Casen SAE communal poverty."""
    valid = _all_prefixed_columns(CHILE_CASEN_SCHEMA)
    stale = P.CHILE_CASEN_KEEP_COLUMNS - valid
    assert not stale, (
        f"CHILE_CASEN_KEEP_COLUMNS contains columns not produced by the current "
        f"chile casen schema (stale after a pyCensus rename?): {sorted(stale)}"
    )


def test_canada_keep_columns_match_current_statcan_schema():
    """Census 98-401-X2021006, dissemination areas, Ontario."""
    valid = _all_prefixed_columns(CANADA_SCHEMA)
    stale = P.CANADA_KEEP_COLUMNS - valid
    assert not stale, (
        f"CANADA_KEEP_COLUMNS contains columns not produced by the current "
        f"statcan schema (stale after a pyCensus rename?): {sorted(stale)}"
    )


def test_acs_interpolated_keep_columns_match_current_acs5_schema():
    """`<acs5_field>_interpolated` names have a real base field."""
    valid = _all_prefixed_columns(ACS5_SCHEMA)
    bases = {c.removesuffix("_interpolated") for c in P.ACS_INTERPOLATED_KEEP_COLUMNS}
    stale = bases - valid
    assert not stale, (
        f"ACS_INTERPOLATED_KEEP_COLUMNS contains base fields not produced by the "
        f"current acs5 schema (stale after a pyCensus rename?): {sorted(stale)}"
    )
    assert P.ACS_COUNT_FIELDS_FOR_INTERPOLATION == bases


def test_andorra_keep_columns_match_current_estadisticaad_schema():
    """foreignBornPopulation by parish."""
    valid = _all_prefixed_columns(ANDORRA_SCHEMA)
    stale = P.ANDORRA_KEEP_COLUMNS - valid
    assert not stale, (
        f"ANDORRA_KEEP_COLUMNS contains columns not produced by the current "
        f"andorra estadisticaad schema (stale after a pyCensus rename?): {sorted(stale)}"
    )


def test_join_prefix_args_match_keep_columns_prefix():
    """Every kept name starts with the prefix its join is called with."""
    for keep_columns, prefix, label in [
        (P.ACS_KEEP_COLUMNS, "acs5_", "ACS"),
        (P.DHC_KEEP_COLUMNS, "dhc_", "DHC"),
        (P.LODES_KEEP_COLUMNS, "lodes_wac_", "LODES"),
        (P.INEGI_KEEP_COLUMNS, "inegi_", "INEGI"),
        (P.EUSKADI_KEEP_COLUMNS, "eustat_", "EUSKADI"),
        (P.SPAIN_KEEP_COLUMNS, "ine_", "SPAIN"),
        (P.ISRAEL_KEEP_COLUMNS, "cbs_", "ISRAEL"),
        (P.CHILE_KEEP_COLUMNS, "ine_cl_", "CHILE"),
        (P.CHILE_CASEN_KEEP_COLUMNS, "casen_cl_", "CHILE_CASEN"),
        (P.CANADA_KEEP_COLUMNS, "statcan_", "CANADA"),
        (P.ANDORRA_KEEP_COLUMNS, "estadisticaad_", "ANDORRA"),
    ]:
        allowed = (prefix, "censo2021_") if label == "SPAIN" else (prefix,)   # Spain also keeps censo2021's own names
        mismatched = {c for c in keep_columns if not c.startswith(allowed)}
        assert not mismatched, f"{label}_KEEP_COLUMNS has entries not matching prefix {prefix!r}: {sorted(mismatched)}"
