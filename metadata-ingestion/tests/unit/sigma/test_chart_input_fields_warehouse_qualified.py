"""Unit tests for T4.C — workbook-lineage warehouse table index for chart formula
resolution.

Coverage:
  - _build_workbook_warehouse_table_index: happy path, /lineage failure, /files failure,
    path unparseable, unknown connection, is_mappable=False, skip type variants,
    cache reuse with T4.B DM path
  - _merge_warehouse_table_indices: new keys, conflict resolution, empty inputs
  - _build_element_input_fields: warehouse-qualified counter, via_workbook_index
    counter, per-element wins on conflict
  - test_urn_identity_with_t4b: T4.C and T4.B produce byte-equal Dataset URNs for
    the same fixture inode (critical guard against orphan schemaField URNs)

Counters verified:
  chart_input_fields_warehouse_qualified
  chart_input_fields_warehouse_qualified_via_workbook_index
  chart_input_fields_warehouse_qualified_index_built
  chart_input_fields_warehouse_index_lookup_failed
  chart_input_fields_warehouse_table_lookup_failed
  chart_input_fields_warehouse_path_unparseable
  chart_input_fields_warehouse_unknown_connection
  chart_input_fields_warehouse_skipped_legacy_sd
  chart_input_fields_warehouse_skipped_customsql
  chart_input_fields_warehouse_skipped_other_type
"""

from typing import Any, Dict, List, Optional
from unittest.mock import patch

from datahub.ingestion.api.common import PipelineContext
from datahub.ingestion.source.sigma.config import (
    SigmaSourceConfig,
)
from datahub.ingestion.source.sigma.connection_registry import (
    SigmaConnectionRecord,
    SigmaConnectionRegistry,
)
from datahub.ingestion.source.sigma.data_classes import (
    Element,
    SigmaDataModel,
    Workbook,
)
from datahub.ingestion.source.sigma.sigma import (
    SigmaSource,
)
from datahub.ingestion.source.sigma.sigma_api import SigmaAPI

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

_SNOWFLAKE_CONN_ID = "conn-sf-t4c"
_SNOWFLAKE_CONN_RECORD = SigmaConnectionRecord(
    connection_id=_SNOWFLAKE_CONN_ID,
    name="Prod Snowflake (T4.C fixture)",
    sigma_type="snowflake",
    datahub_platform="snowflake",
    host="acme.snowflakecomputing.com",
    account="acme",
    is_mappable=True,
)
_UNMAPPABLE_CONN_ID = "conn-oracle-t4c"
_UNMAPPABLE_CONN_RECORD = SigmaConnectionRecord(
    connection_id=_UNMAPPABLE_CONN_ID,
    name="Oracle (unmappable)",
    sigma_type="oracle",
    datahub_platform="",
    is_mappable=False,
)

_INODE_ID = "f09fe362-828a-42e6-9f8f-3f0feeb2fb3e"
_URL_ID = "7k3e6T4RK9oix71Nm2umE6"
_TABLE_NAME = "FIVETRAN_LOG__CONNECTOR_STATUS"
_DB = "APPLICATIONS"
_SCHEMA = "FIVETRAN_LOG"

_GOOD_FILES_RESPONSE: Dict[str, Any] = {
    "id": _INODE_ID,
    "urlId": _URL_ID,
    "name": _TABLE_NAME,
    "type": "table",
    "path": f"Connection Root/{_DB}/{_SCHEMA}",
}

_EXPECTED_WAREHOUSE_URN = (
    "urn:li:dataset:(urn:li:dataPlatform:snowflake,"
    f"{_DB.lower()}.{_SCHEMA.lower()}.{_TABLE_NAME.lower()},PROD)"
)

_WB_LINEAGE_TYPE_TABLE_ENTRY: Dict[str, Any] = {
    "connectionId": _SNOWFLAKE_CONN_ID,
    "name": _TABLE_NAME,
    "type": "table",
    "inodeId": _INODE_ID,
}


def _make_source(
    extra_registry_records: Optional[List[SigmaConnectionRecord]] = None,
) -> SigmaSource:
    config = SigmaSourceConfig.model_validate(
        {"client_id": "test", "client_secret": "test"}
    )
    ctx = PipelineContext(run_id="t4c-unit")
    with patch.object(SigmaAPI, "_generate_token"):
        source = SigmaSource(config=config, ctx=ctx)

    records = [_SNOWFLAKE_CONN_RECORD, _UNMAPPABLE_CONN_RECORD]
    if extra_registry_records:
        records.extend(extra_registry_records)
    source.connection_registry = SigmaConnectionRegistry(
        by_id={r.connection_id: r for r in records}
    )
    return source


def _make_workbook(workbook_id: str = "wb-test-uuid") -> Workbook:
    return Workbook(
        workbookId=workbook_id,
        name="Test Workbook",
        ownerId="owner-1",
        createdBy="owner-1",
        updatedBy="owner-1",
        createdAt="2024-01-01T00:00:00Z",
        updatedAt="2024-01-01T00:00:00Z",
        url="https://app.sigmacomputing.com/test/workbook/wb-test-uuid",
        path="Test Workspace",
        latestVersion=1,
    )


def _make_element_with_formula(
    element_id: str,
    column: str,
    formula: str,
    name: str = "Test Element",
) -> Element:
    return Element(
        elementId=element_id,
        name=name,
        url="https://app.sigmacomputing.com/test/element/" + element_id,
        type="table",
        columns=[{"name": column, "formula": formula}],
    )


# ---------------------------------------------------------------------------
# Tests: _build_workbook_warehouse_table_index
# ---------------------------------------------------------------------------


class TestBuildWorkbookWarehouseTableIndex:
    def test_happy_path_snowflake(self):
        """type=table entry resolves to Snowflake warehouse Dataset URN."""
        source = _make_source()
        wb = _make_workbook()
        with (
            patch.object(
                source.sigma_api,
                "get_workbook_lineage",
                return_value=[_WB_LINEAGE_TYPE_TABLE_ENTRY],
            ),
            patch.object(
                source.sigma_api,
                "get_file_metadata",
                return_value=_GOOD_FILES_RESPONSE,
            ),
        ):
            result = source._build_workbook_warehouse_table_index(wb)

        assert _TABLE_NAME.upper() in result
        assert result[_TABLE_NAME.upper()] == [_EXPECTED_WAREHOUSE_URN]
        assert source.reporter.chart_input_fields_warehouse_qualified_index_built == 1
        assert source.reporter.chart_input_fields_warehouse_index_lookup_failed == 0
        assert source.reporter.chart_input_fields_warehouse_unknown_connection == 0

    def test_lineage_fetch_returns_none_increments_counter(self):
        """get_workbook_lineage returning None → index_lookup_failed bump, empty result."""
        source = _make_source()
        wb = _make_workbook()
        with patch.object(source.sigma_api, "get_workbook_lineage", return_value=None):
            result = source._build_workbook_warehouse_table_index(wb)

        assert result == {}
        assert source.reporter.chart_input_fields_warehouse_index_lookup_failed == 1
        assert source.reporter.chart_input_fields_warehouse_qualified_index_built == 0

    def test_empty_lineage_returns_empty_index(self):
        """Empty entries list → no index entries, no counter bumps."""
        source = _make_source()
        wb = _make_workbook()
        with patch.object(source.sigma_api, "get_workbook_lineage", return_value=[]):
            result = source._build_workbook_warehouse_table_index(wb)

        assert result == {}
        assert source.reporter.chart_input_fields_warehouse_index_lookup_failed == 0
        assert source.reporter.chart_input_fields_warehouse_qualified_index_built == 0

    def test_files_lookup_failure_increments_counter(self):
        """/files returns None → table_lookup_failed bump, entry excluded from index."""
        source = _make_source()
        wb = _make_workbook()
        with (
            patch.object(
                source.sigma_api,
                "get_workbook_lineage",
                return_value=[_WB_LINEAGE_TYPE_TABLE_ENTRY],
            ),
            patch.object(source.sigma_api, "get_file_metadata", return_value=None),
        ):
            result = source._build_workbook_warehouse_table_index(wb)

        assert result == {}
        assert source.reporter.chart_input_fields_warehouse_table_lookup_failed == 1

    def test_files_lookup_failure_not_double_counted_via_cache(self):
        """An inode that fails /files and is shared across calls must bump once."""
        source = _make_source()
        wb1 = _make_workbook("wb-1")
        wb2 = _make_workbook("wb-2")
        with (
            patch.object(
                source.sigma_api,
                "get_workbook_lineage",
                return_value=[_WB_LINEAGE_TYPE_TABLE_ENTRY],
            ),
            patch.object(source.sigma_api, "get_file_metadata", return_value=None),
        ):
            source._build_workbook_warehouse_table_index(wb1)
            source._build_workbook_warehouse_table_index(wb2)

        assert source.reporter.chart_input_fields_warehouse_table_lookup_failed == 1

    def test_path_unparseable_fewer_than_3_segments(self):
        source = _make_source()
        wb = _make_workbook()
        bad_files = {**_GOOD_FILES_RESPONSE, "path": "Smoke Test Workspace"}
        with (
            patch.object(
                source.sigma_api,
                "get_workbook_lineage",
                return_value=[_WB_LINEAGE_TYPE_TABLE_ENTRY],
            ),
            patch.object(source.sigma_api, "get_file_metadata", return_value=bad_files),
        ):
            result = source._build_workbook_warehouse_table_index(wb)

        assert result == {}
        assert source.reporter.chart_input_fields_warehouse_path_unparseable == 1

    def test_path_unparseable_deduped_across_workbooks(self):
        """The same unparseable inode shared across workbooks warns only once."""
        source = _make_source()
        bad_files = {**_GOOD_FILES_RESPONSE, "path": "Smoke Test Workspace"}
        with (
            patch.object(
                source.sigma_api,
                "get_workbook_lineage",
                return_value=[_WB_LINEAGE_TYPE_TABLE_ENTRY],
            ),
            patch.object(source.sigma_api, "get_file_metadata", return_value=bad_files),
        ):
            source._build_workbook_warehouse_table_index(_make_workbook("wb-1"))
            source._build_workbook_warehouse_table_index(_make_workbook("wb-2"))

        assert source.reporter.chart_input_fields_warehouse_path_unparseable == 1

    def test_unexpected_root_segment_counts_as_unparseable(self):
        source = _make_source()
        bad_files = {**_GOOD_FILES_RESPONSE, "path": "Connexion racine/DB/SCHEMA"}
        with (
            patch.object(
                source.sigma_api,
                "get_workbook_lineage",
                return_value=[_WB_LINEAGE_TYPE_TABLE_ENTRY],
            ),
            patch.object(source.sigma_api, "get_file_metadata", return_value=bad_files),
        ):
            result = source._build_workbook_warehouse_table_index(_make_workbook())

        assert result == {}
        assert source.reporter.chart_input_fields_warehouse_path_unparseable == 1

    def test_unknown_connection_increments_counter(self):
        """Connection ID not in registry → warehouse_unknown_connection bump."""
        source = _make_source()
        wb = _make_workbook()
        entry_unknown_conn = {
            **_WB_LINEAGE_TYPE_TABLE_ENTRY,
            "connectionId": "conn-unknown",
        }
        with (
            patch.object(
                source.sigma_api,
                "get_workbook_lineage",
                return_value=[entry_unknown_conn],
            ),
            patch.object(
                source.sigma_api,
                "get_file_metadata",
                return_value=_GOOD_FILES_RESPONSE,
            ),
        ):
            result = source._build_workbook_warehouse_table_index(wb)

        assert result == {}
        assert source.reporter.chart_input_fields_warehouse_unknown_connection == 1
        assert source.reporter.chart_input_fields_warehouse_qualified_index_built == 0

    def test_is_mappable_false_increments_unknown_connection(self):
        """is_mappable=False connection → warehouse_unknown_connection bump."""
        source = _make_source()
        wb = _make_workbook()
        entry_unmappable = {
            **_WB_LINEAGE_TYPE_TABLE_ENTRY,
            "connectionId": _UNMAPPABLE_CONN_ID,
        }
        with (
            patch.object(
                source.sigma_api,
                "get_workbook_lineage",
                return_value=[entry_unmappable],
            ),
            patch.object(
                source.sigma_api,
                "get_file_metadata",
                return_value=_GOOD_FILES_RESPONSE,
            ),
        ):
            result = source._build_workbook_warehouse_table_index(wb)

        assert result == {}
        assert source.reporter.chart_input_fields_warehouse_unknown_connection == 1

    def test_skip_legacy_sd_type_dataset(self):
        source = _make_source()
        wb = _make_workbook()
        with patch.object(
            source.sigma_api,
            "get_workbook_lineage",
            return_value=[{"type": "dataset", "name": "PETS", "inodeId": "inode-1"}],
        ):
            result = source._build_workbook_warehouse_table_index(wb)

        assert result == {}
        assert source.reporter.chart_input_fields_warehouse_skipped_legacy_sd == 1
        assert source.reporter.chart_input_fields_warehouse_skipped_customsql == 0
        assert source.reporter.chart_input_fields_warehouse_skipped_other_type == 0

    def test_skip_customsql_type(self):
        source = _make_source()
        wb = _make_workbook()
        with patch.object(
            source.sigma_api,
            "get_workbook_lineage",
            return_value=[
                {"type": "customSQL", "name": "CUSTOM_OUT", "inodeId": "inode-1"}
            ],
        ):
            result = source._build_workbook_warehouse_table_index(wb)

        assert result == {}
        assert source.reporter.chart_input_fields_warehouse_skipped_customsql == 1

    def test_skip_element_type(self):
        source = _make_source()
        wb = _make_workbook()
        with patch.object(
            source.sigma_api,
            "get_workbook_lineage",
            return_value=[{"type": "element", "elementId": "elem-1"}],
        ):
            result = source._build_workbook_warehouse_table_index(wb)

        assert result == {}
        assert source.reporter.chart_input_fields_warehouse_skipped_other_type == 1

    def test_skip_data_model_type(self):
        source = _make_source()
        wb = _make_workbook()
        with patch.object(
            source.sigma_api,
            "get_workbook_lineage",
            return_value=[{"type": "data-model", "name": "Some DM"}],
        ):
            result = source._build_workbook_warehouse_table_index(wb)

        assert result == {}
        assert source.reporter.chart_input_fields_warehouse_skipped_other_type == 1

    def test_skip_entry_missing_inode_id(self):
        source = _make_source()
        wb = _make_workbook()
        entry_no_inode = {
            "type": "table",
            "name": _TABLE_NAME,
            "connectionId": _SNOWFLAKE_CONN_ID,
        }
        with patch.object(
            source.sigma_api, "get_workbook_lineage", return_value=[entry_no_inode]
        ):
            result = source._build_workbook_warehouse_table_index(wb)

        assert result == {}
        assert source.reporter.chart_input_fields_warehouse_skipped_other_type == 1

    def test_cache_reuse_with_t4b_dm_path(self):
        """An inode already populated by T4.B (DM lineage) is reused by T4.C
        without an extra /files call."""
        source = _make_source()
        dm = SigmaDataModel(
            dataModelId="dm-test-uuid",
            name="Test DM",
            createdAt="2024-01-01T00:00:00Z",
            updatedAt="2024-01-01T00:00:00Z",
            warehouse_inodes_by_inode_id={
                _INODE_ID: {"connectionId": _SNOWFLAKE_CONN_ID}
            },
        )
        wb = _make_workbook()
        with patch.object(
            source.sigma_api,
            "get_file_metadata",
            return_value=_GOOD_FILES_RESPONSE,
        ) as mock_get:
            # T4.B path: populate the cache via _build_dm_warehouse_url_id_map
            source._build_dm_warehouse_url_id_map(dm)
            assert _INODE_ID in source._files_cache
            # T4.C path: reuses the cache
            with patch.object(
                source.sigma_api,
                "get_workbook_lineage",
                return_value=[_WB_LINEAGE_TYPE_TABLE_ENTRY],
            ):
                result = source._build_workbook_warehouse_table_index(wb)
            # /files should have been called only once (the DM path populated the cache)
            mock_get.assert_called_once()

        assert _TABLE_NAME.upper() in result


# ---------------------------------------------------------------------------
# Tests: _merge_warehouse_table_indices
# ---------------------------------------------------------------------------


class TestMergeWarehouseTableIndices:
    def test_supplementary_contributes_new_key(self):
        primary = {"TABLE_A": ["urn:A"]}
        supplementary = {"TABLE_B": ["urn:B"]}
        result = SigmaSource._merge_warehouse_table_indices(primary, supplementary)
        assert result == {"TABLE_A": ["urn:A"], "TABLE_B": ["urn:B"]}

    def test_primary_wins_on_conflict(self):
        primary = {"TABLE_A": ["urn:A-primary"]}
        supplementary = {"TABLE_A": ["urn:A-supplementary"]}
        result = SigmaSource._merge_warehouse_table_indices(primary, supplementary)
        assert result == {"TABLE_A": ["urn:A-primary"]}

    def test_empty_supplementary_returns_primary_unchanged(self):
        primary = {"TABLE_A": ["urn:A"]}
        result = SigmaSource._merge_warehouse_table_indices(primary, {})
        assert result is primary  # same object, no copy needed

    def test_empty_primary_gets_all_supplementary_keys(self):
        supplementary = {"TABLE_B": ["urn:B"], "TABLE_C": ["urn:C"]}
        result = SigmaSource._merge_warehouse_table_indices({}, supplementary)
        assert "TABLE_B" in result
        assert "TABLE_C" in result

    def test_no_urn_concat_on_conflict(self):
        """Conflict must NOT concat URN lists — only primary URN is used."""
        primary = {"TABLE_A": ["urn:A1"]}
        supplementary = {"TABLE_A": ["urn:A2"]}
        result = SigmaSource._merge_warehouse_table_indices(primary, supplementary)
        assert result["TABLE_A"] == ["urn:A1"]
        assert "urn:A2" not in result["TABLE_A"]


# ---------------------------------------------------------------------------
# Tests: _build_element_input_fields warehouse counter tracking
# ---------------------------------------------------------------------------


class TestBuildElementInputFieldsWarehouseCounters:
    def _call_build(
        self,
        source: SigmaSource,
        element: Element,
        element_warehouse_table_index: Dict[str, List[str]],
        wb_only_warehouse_keys: set,
    ):
        import datahub.emitter.mce_builder as builder

        chart_urn = builder.make_chart_urn(
            platform="sigma",
            platform_instance=None,
            name=element.elementId,
        )
        return source._build_element_input_fields(
            element=element,
            chart_urn=chart_urn,
            chart_upstream_eids=set(),
            dm_upstream_urn_by_element_name={},
            wb_element_index={},
            element_warehouse_table_index=element_warehouse_table_index,
            elementId_to_chart_urn={},
            wb_only_warehouse_keys=wb_only_warehouse_keys,
        )

    def test_warehouse_qualified_via_workbook_index(self):
        """formula ref resolved via workbook-only key bumps both _qualified and
        _qualified_via_workbook_index."""
        source = _make_source()
        element = _make_element_with_formula(
            "elem-1",
            "last_sync",
            f"[{_TABLE_NAME}/last_sync]",
        )
        merged_index = {_TABLE_NAME: [_EXPECTED_WAREHOUSE_URN]}
        wb_only = {_TABLE_NAME}  # this key came from workbook index

        self._call_build(source, element, merged_index, wb_only)

        assert source.reporter.chart_input_fields_warehouse_qualified == 1
        assert (
            source.reporter.chart_input_fields_warehouse_qualified_via_workbook_index
            == 1
        )
        assert source.reporter.chart_input_fields_resolved == 1
        assert source.reporter.chart_input_fields_self_ref_fallback == 0

    def test_warehouse_qualified_via_per_element_index(self):
        """formula ref resolved via per-element index bumps _qualified but NOT
        _via_workbook_index."""
        source = _make_source()
        element = _make_element_with_formula(
            "elem-1",
            "last_sync",
            f"[{_TABLE_NAME}/last_sync]",
        )
        merged_index = {_TABLE_NAME: [_EXPECTED_WAREHOUSE_URN]}
        wb_only: set = set()  # key came from per-element index

        self._call_build(source, element, merged_index, wb_only)

        assert source.reporter.chart_input_fields_warehouse_qualified == 1
        assert (
            source.reporter.chart_input_fields_warehouse_qualified_via_workbook_index
            == 0
        )
        assert source.reporter.chart_input_fields_resolved == 1

    def test_per_element_wins_on_conflict_via_workbook_index_not_bumped(self):
        """When both indices have the same key, per-element URN is used and
        _via_workbook_index is NOT bumped (since the key is not workbook-only)."""
        source = _make_source()
        element = _make_element_with_formula(
            "elem-1",
            "col",
            f"[{_TABLE_NAME}/col]",
        )
        per_element_urn = "urn:li:dataset:(urn:li:dataPlatform:snowflake,a.b.c,PROD)"
        # Merged index uses per-element URN for the conflicting key
        merged_index = {_TABLE_NAME: [per_element_urn]}
        wb_only: set = set()  # KEY is in both → workbook-only set is empty

        self._call_build(source, element, merged_index, wb_only)

        assert source.reporter.chart_input_fields_warehouse_qualified == 1
        assert (
            source.reporter.chart_input_fields_warehouse_qualified_via_workbook_index
            == 0
        )

    def test_no_match_falls_through_to_self_ref(self):
        """formula ref with no warehouse match → self_ref_fallback, counters stay 0."""
        source = _make_source()
        element = _make_element_with_formula(
            "elem-1",
            "col",
            "[UNKNOWN_TABLE/col]",
        )
        merged_index: Dict[str, List[str]] = {}

        self._call_build(source, element, merged_index, set())

        assert source.reporter.chart_input_fields_warehouse_qualified == 0
        assert (
            source.reporter.chart_input_fields_warehouse_qualified_via_workbook_index
            == 0
        )
        assert source.reporter.chart_input_fields_self_ref_fallback == 1

    def test_ambiguous_warehouse_candidates_not_qualified(self):
        """Two candidates for the same short name → resolver returns None, no qualified bump."""
        source = _make_source()
        element = _make_element_with_formula(
            "elem-1",
            "col",
            f"[{_TABLE_NAME}/col]",
        )
        merged_index = {_TABLE_NAME: ["urn:A", "urn:B"]}  # ambiguous

        self._call_build(source, element, merged_index, {_TABLE_NAME})

        assert source.reporter.chart_input_fields_warehouse_qualified == 0
        assert source.reporter.chart_input_fields_self_ref_fallback == 1


# ---------------------------------------------------------------------------
# Tests: URN identity between T4.B and T4.C (CRITICAL)
# ---------------------------------------------------------------------------


class TestUrnIdentityWithT4B:
    def test_urn_identity_with_t4b(self):
        """T4.C's warehouse Dataset URN must equal T4.B's entity-level URN for
        the same fixture inode. Mismatched URN bases produce orphan schemaField
        URNs (V3 schemaFieldExists gate; T1.9 lesson).
        """
        source = _make_source()

        # T4.B path: build the url_id → _WarehouseTableRef map from DM lineage
        # then resolve to a Dataset URN.
        dm = SigmaDataModel(
            dataModelId="dm-identity-test",
            name="Identity DM",
            createdAt="2024-01-01T00:00:00Z",
            updatedAt="2024-01-01T00:00:00Z",
            warehouse_inodes_by_inode_id={
                _INODE_ID: {"connectionId": _SNOWFLAKE_CONN_ID}
            },
        )
        wb = _make_workbook()

        with patch.object(
            source.sigma_api,
            "get_file_metadata",
            return_value=_GOOD_FILES_RESPONSE,
        ):
            # T4.B
            url_id_map = source._build_dm_warehouse_url_id_map(dm)
            t4b_urn = source._resolve_dm_element_warehouse_upstream(
                url_id_suffix=_URL_ID,
                warehouse_map=url_id_map,
            )
            # T4.C (cache already populated by T4.B call above)
            with patch.object(
                source.sigma_api,
                "get_workbook_lineage",
                return_value=[_WB_LINEAGE_TYPE_TABLE_ENTRY],
            ):
                t4c_index = source._build_workbook_warehouse_table_index(wb)

        assert t4b_urn is not None, "T4.B must produce a non-None URN for this fixture"
        t4c_urn = (t4c_index.get(_TABLE_NAME.upper()) or [None])[0]
        assert t4c_urn is not None, "T4.C must produce a non-None URN for this fixture"
        assert t4b_urn == t4c_urn, (
            f"URN identity broken: T4.B produced {t4b_urn!r} but T4.C produced {t4c_urn!r}. "
            "Mismatched URN bases cause orphan schemaField URNs under the V3 schemaFieldExists gate."
        )

    def test_urn_identity_with_connection_override(self):
        """URN identity holds even when connection_to_platform_map overrides are
        configured (custom env / platform_instance)."""
        config = SigmaSourceConfig.model_validate(
            {
                "client_id": "test",
                "client_secret": "test",
                "connection_to_platform_map": {
                    _SNOWFLAKE_CONN_ID: {
                        "env": "STG",
                        "convert_urns_to_lowercase": True,
                    }
                },
            }
        )
        ctx = PipelineContext(run_id="t4c-unit-override")
        with patch.object(SigmaAPI, "_generate_token"):
            source = SigmaSource(config=config, ctx=ctx)
        source.connection_registry = SigmaConnectionRegistry(
            by_id={_SNOWFLAKE_CONN_ID: _SNOWFLAKE_CONN_RECORD}
        )

        dm = SigmaDataModel(
            dataModelId="dm-identity-override",
            name="Override DM",
            createdAt="2024-01-01T00:00:00Z",
            updatedAt="2024-01-01T00:00:00Z",
            warehouse_inodes_by_inode_id={
                _INODE_ID: {"connectionId": _SNOWFLAKE_CONN_ID}
            },
        )
        wb = _make_workbook()

        with patch.object(
            source.sigma_api,
            "get_file_metadata",
            return_value=_GOOD_FILES_RESPONSE,
        ):
            url_id_map = source._build_dm_warehouse_url_id_map(dm)
            t4b_urn = source._resolve_dm_element_warehouse_upstream(
                url_id_suffix=_URL_ID,
                warehouse_map=url_id_map,
            )
            with patch.object(
                source.sigma_api,
                "get_workbook_lineage",
                return_value=[_WB_LINEAGE_TYPE_TABLE_ENTRY],
            ):
                t4c_index = source._build_workbook_warehouse_table_index(wb)

        assert t4b_urn is not None
        t4c_urn = (t4c_index.get(_TABLE_NAME.upper()) or [None])[0]
        assert t4c_urn is not None
        assert t4b_urn == t4c_urn
