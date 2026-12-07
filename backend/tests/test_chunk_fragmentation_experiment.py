"""Exercise a real index split and the reference query path without model APIs."""

from pathlib import Path

from conftest import FakeClient

from gemini_client import GeminiInferenceEngine
from rag_diagnostic.stage_diagnosis import reconstruct
from rag_diagnostic.telemetry import load_execution
from rag_pipeline.chunk_fragmentation_demo import build_experiment, run_experiment
from rag_pipeline.config import Settings
from rag_pipeline.pipeline import RAGPipeline


def test_experiment_runs_reference_pipeline_with_observed_fragmentation(tmp_path, monkeypatch):
    manifest = Path(__file__).resolve().parents[2] / "manifests" / "chunk-fragmentation.yaml"
    client = FakeClient("See the supplied context.")
    monkeypatch.setattr(GeminiInferenceEngine, "_get_client", lambda _: client)
    monkeypatch.setattr(
        RAGPipeline, "_embed",
        lambda _, texts: [[1.0, 0.0] if "cistern" in text else [0.0, 1.0] for text in texts],
    )
    baseline, split, query = build_experiment(
        manifest, tmp_path / "experiment", Settings.from_env()
    )
    run_experiment(baseline, split, query)

    intact, broken = (load_execution(pipeline.last_trace_path) for pipeline in (baseline, split))
    assert intact["failure_signal"]["flagged"] is False
    assert broken["failure_signal"]["flagged"] is True
    assert intact["corpus"] == broken["corpus"]
    assert client.calls == 2
    assert "42 kilopascals" in client.requests[0]["contents"]
    assert "42 kilopascals" not in client.requests[1]["contents"]
    assert "north cistern" in client.requests[1]["contents"]

    artifacts, _ = reconstruct(broken)
    assert "north cistern" in artifacts["chunking.chunk.0"]["text"]
    assert "42 kilopascals" in artifacts["chunking.chunk.1"]["text"]
    assert "42 kilopascals" not in artifacts["generation.delivered_context"]["text"]
