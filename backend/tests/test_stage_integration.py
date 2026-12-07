"""Verify the default stage judge uses captured producer telemetry end to end."""

import json
from dataclasses import replace

from conftest import FakeClient
from test_telemetry_integration import indexed_pipeline  # noqa: F401

from rag_diagnostic.config import DiagnosticConfig
from rag_diagnostic.diagnostic_engine import DiagnosticEngine
from rag_diagnostic.ingestion import TelemetryIngestor
from rag_diagnostic.judge import LLMJudge
from rag_diagnostic.mechanisms import MECHANISM_STAGE
from rag_diagnostic.stage_diagnosis import unknown
from rag_diagnostic.telemetry import load_execution
from rag_otel_adapter import normalize
from rag_pipeline.telemetry import otlp_json


def test_emission_to_stage_report(indexed_pipeline, tmp_path):  # noqa: F811
    pipeline = indexed_pipeline
    pipeline.ask("Return only valid JSON.", failure_reason="format review")
    trace = load_execution(pipeline.last_trace_path)
    chunks = trace["stages"]["chunking"]["output_data"]
    assert all(c["start_offset"] >= 0 and c["end_offset"] > c["start_offset"] for c in chunks)
    assert trace["stages"]["indexing"]["output_data"]["complete"] is True
    assert set(trace["stages"]["indexing"]["output_data"]["indexed_ids"]) == {
        c["chunk_id"] for c in chunks
    }
    actual = trace["stages"]["generation"]["input_data"]
    assert actual["prompt"] == pipeline._inference._client.requests[0]["contents"]
    assert actual["delivered_context"] in actual["prompt"]
    assert trace["stages"]["selection"]["output_data"]["complete"] is True

    def judge_response(request):
        payload = json.loads(request["contents"])
        assert payload["taxonomy"]["chunking"] == ["CHUNK_FRAGMENTATION"]
        assert request["config"]["temperature"] == 0.1
        rows = [unknown(m, "insufficient evidence") for m in MECHANISM_STAGE]
        row = next(r for r in rows if r["mechanism"] == "OUTPUT_FORMAT_VIOLATION")
        row.update(
            status="FAULT",
            designation="primary",
            confidence=0.95,
            evidence=[{"artifact_id": key, "span_id": 0} for key in ("query", "generation.answer")],
            unresolved_questions=[],
        )
        return json.dumps({"evaluations": rows})

    config = DiagnosticConfig(
        runs_dir=str(tmp_path / "runs"), judge_cache=str(tmp_path / "cache.json")
    )
    client = FakeClient(judge_response)
    engine = DiagnosticEngine(config, LLMJudge(config.judge_model, config.judge_cache, client))
    ingestor = TelemetryIngestor(engine)
    report, destination = ingestor.ingest(pipeline.last_trace_path)
    assert report.root_cause["mechanism"] == "OUTPUT_FORMAT_VIOLATION"
    assert destination.exists()
    assert pipeline._inference._client.calls == 1
    ingestor.ingest(pipeline.last_trace_path)
    assert client.calls == 1


def test_index_and_query_boundaries_survive_otlp_export(
    indexed_pipeline,  # noqa: F811
    spans,
    monkeypatch,
):
    monkeypatch.setenv("RAG_TRACE_CONTENT", "1")
    pipeline = indexed_pipeline
    pipeline.ask("Who built the tower?", failure_reason="Review answer")
    [record] = normalize(otlp_json(spans.get_finished_spans()))
    assert record["corpus"]["complete"] is True
    assert record["stages"]["parsing"]["recorded_at"] == "index_build"
    assert record["stages"]["parsing"]["complete"] is True
    assert record["stages"]["chunking"]["output_data"][0]["metadata"]["start_offset"] >= 0
    assert record["stages"]["indexing"]["output_data"]["complete"] is True
    assert record["stages"]["document_embedding"]["configuration"]["model"] == (
        pipeline.settings.embedding_model
    )
    assert record["stages"]["query_embedding"]["configuration"]["model"] == (
        pipeline.settings.embedding_model
    )
    assert record["stages"]["selection"]["output_data"]["complete"] is True
    assert record["stages"]["generation"]["input_data"]["delivered_context"] in (
        record["stages"]["generation"]["input_data"]["prompt"]
    )
    assert record["stages"]["reranking"]["status"] == "not_used"


def test_index_snapshot_survives_query_log_directory_change(
    indexed_pipeline, spans, monkeypatch, tmp_path,  # noqa: F811
):
    monkeypatch.setenv("RAG_TRACE_CONTENT", "1")
    indexed_pipeline.settings = replace(
        indexed_pipeline.settings, diagnostics_dir=tmp_path / "new-query-logs"
    )
    indexed_pipeline.ask("Who built the tower?")
    [record] = normalize(otlp_json(spans.get_finished_spans()))
    assert record["corpus"]["complete"] is True
    assert record["stages"]["chunking"]["output_data"]
    context = record["stages"]["context_assembly"]
    assert context["pre_truncation"] == context["post_truncation"] == context["output_data"]["text"]


def test_missing_index_snapshot_is_explained(indexed_pipeline, spans, monkeypatch):  # noqa: F811
    from rag_pipeline.index_telemetry import locator

    monkeypatch.setenv("RAG_TRACE_CONTENT", "1")
    locator(indexed_pipeline.settings).unlink()
    indexed_pipeline.ask("Who built the tower?")
    [record] = normalize(otlp_json(spans.get_finished_spans()))
    assert "chunking" not in record["stages"]
    assert any("no saved build snapshot" in note for note in record["inspection_errors"])
