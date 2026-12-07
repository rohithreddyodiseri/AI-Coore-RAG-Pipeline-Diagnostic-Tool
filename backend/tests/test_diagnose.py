"""Stage-based LLM attribution, evidence guards, and recorded replay."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
from conftest import FACT, FakeClient, RecordedTarget, judge_reply

from rag_diagnostic.config import DiagnosticConfig
from rag_diagnostic.diagnose import Diagnoser
from rag_diagnostic.diagnostic_engine import DiagnosticEngine
from rag_diagnostic.judge import LLMJudge, UnavailableJudge


@pytest.mark.parametrize(
    "reply", ["not json", "{}", "[]", '{"confidence":true}', '{"evaluations":[null]}']
)
def test_malformed_reply_abstains_and_is_preserved(make_engine, trace, reply):
    engine, _ = make_engine(reply)
    verdict = engine.diagnose(trace)
    assert verdict.status == "abstained"
    assert verdict.observations["judge_response"]["raw_output"] == reply


def test_duplicate_mechanisms_abstain(make_engine, trace):
    reply = judge_reply()
    reply["evaluations"][6] = deepcopy(reply["evaluations"][0])
    engine, _ = make_engine(reply)
    assert engine.diagnose(trace).status == "abstained"


def test_same_trace_reuses_llm_result_and_logs_each_run(make_engine, trace):
    engine, client = make_engine(judge_reply())
    first, second = engine.diagnose(trace), engine.diagnose(trace)
    assert client.calls == 1
    assert first.to_dict(False) == second.to_dict(False)
    log_path = Path(engine.config.runs_dir) / "diagnoses.jsonl"
    rows = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert len(rows) == 2
    assert all(row["run"]["code_revision"]["commit"] for row in rows)
    assert rows[0]["observations"]["input"]["source_sha256"]
    reloaded = DiagnosticEngine(
        engine.config,
        LLMJudge(
            engine.config.judge_model,
            engine.config.judge_cache,
            FakeClient("must not be called"),
        ),
    )
    assert reloaded.diagnose(trace).to_dict(False) == first.to_dict(False)


def test_changed_artifacts_invalidate_cache(make_engine, trace):
    engine, client = make_engine(judge_reply())
    engine.diagnose(trace)
    trace["final_answer"] = "A different recorded output."
    engine.diagnose(trace)
    assert client.calls == 2


def test_input_budget_abstains_without_silent_truncation(make_engine, trace):
    engine, client = make_engine(judge_reply(), max_judge_input_chars=10)
    verdict = engine.diagnose(trace)
    assert verdict.status == "abstained"
    assert client.calls == 0
    assert verdict.evaluations[0]["rationale"] == "max_judge_input_chars exceeded"


def test_incomplete_llm_response_abstains(make_engine, trace):
    engine, client = make_engine(judge_reply())
    client.status = "incomplete"
    assert engine.diagnose(trace).status == "abstained"


def test_pipeline_adapter_uses_trace_judge_without_corpus_or_gold(tmp_path):
    class TraceOnlyPipeline(RecordedTarget):
        def snapshot_id(self):
            raise AssertionError("Corpus snapshot not needed for format judgments")

        def document_ids(self):
            raise AssertionError("Corpus inspection was not configured")

    config = DiagnosticConfig(
        runs_dir=str(tmp_path / "runs"),
        judge_cache=str(tmp_path / "judge.json"),
        inspect_corpus=False,
    )

    def reply(_):
        return judge_reply("OUTPUT_FORMAT_VIOLATION", "query", "generation.answer")

    client = FakeClient(reply)
    diagnoser = Diagnoser(
        config,
        LLMJudge(config.judge_model, config.judge_cache, client),
    )
    query = "Who built the tower? Return JSON."
    verdict = diagnoser.diagnose(query, TraceOnlyPipeline())
    assert verdict.root_cause["mechanism"] == "OUTPUT_FORMAT_VIOLATION"
    assert "deep.manifest" in verdict.observations["input"]["artifacts"]


def test_unavailable_judge_abstains(tmp_path, trace):
    engine = DiagnosticEngine(DiagnosticConfig(runs_dir=str(tmp_path)), UnavailableJudge())
    assert engine.diagnose(trace).status == "abstained"


def test_pipeline_capture_failure_is_recorded(tmp_path):
    class Broken(RecordedTarget):
        def run(self, query):
            raise RuntimeError("pipeline unavailable")

    config = DiagnosticConfig(runs_dir=str(tmp_path))
    with pytest.raises(RuntimeError, match="pipeline unavailable"):
        Diagnoser(config, UnavailableJudge()).diagnose("Why?", Broken())
    record = json.loads((tmp_path / "diagnoses.jsonl").read_text())
    assert record["status"] == "error"
    assert record["run"]["code_revision"]


def test_api_failure_is_recorded_as_operational_error(make_engine, trace):
    def failure(request):
        raise RuntimeError("mock API unavailable")

    engine, _ = make_engine(failure)
    with pytest.raises(RuntimeError, match="Gemini request failed"):
        engine.diagnose(trace)
    record = json.loads((Path(engine.config.runs_dir) / "diagnoses.jsonl").read_text())
    assert record["status"] == "error"
    assert record["trace"] == trace


def test_real_adapter_corpus_inspection_declares_scope(tmp_path):
    config = DiagnosticConfig(
        inspect_corpus=True,
        runs_dir=str(tmp_path / "runs"),
        judge_cache=str(tmp_path / "judge.json"),
    )
    observed = []

    def reply(request):
        artifacts = json.loads(request["contents"])["artifacts"]
        observed.append(artifacts)
        return judge_reply("MISSING_SOURCE_INFORMATION", "query", "corpus.manifest")

    client = FakeClient(reply)
    diagnoser = Diagnoser(
        config,
        LLMJudge(config.judge_model, config.judge_cache, client),
    )
    verdict = diagnoser.diagnose("When did the ferry first sail?", RecordedTarget())
    assert verdict.root_cause["mechanism"] == "MISSING_SOURCE_INFORMATION"
    assert observed[0]["corpus.manifest"]["complete"] is True


def test_large_corpus_is_retained_but_partial_view_cannot_prove_absence(make_engine, trace):
    trace["corpus"] = {
        "documents": [
            {"doc_id": "a", "text": "Unrelated text. " * 100},
            {"doc_id": "d", "text": FACT},
        ],
        "complete": True,
        "snapshot_id": "full-source-v1",
        "scope": "complete test corpus",
    }
    # The judge proposes corpus absence on a bounded view; validation must reject it.
    reply = judge_reply("MISSING_SOURCE_INFORMATION", "query", "corpus.manifest")
    engine, _ = make_engine(reply, corpus_budget_chars=len(FACT) + 10)
    verdict = engine.diagnose(trace)
    assert verdict.status == "abstained"
    original = verdict.observations["trace"]["corpus"]
    assert original["complete"] is True and len(original["documents"][0]["text"]) > 1000
    artifacts = verdict.observations["input"]["artifacts"]
    assert artifacts["corpus.manifest"]["complete"] is False
    assert artifacts["corpus.manifest"]["total_documents"] == 2
    assert artifacts["corpus.document.0"]["doc_id"] == "d"
    assert artifacts["corpus.manifest"]["truncated_document_ids"] == ["a"]


def test_stage_inputs_and_unused_stages_are_visible_to_judge(make_engine, trace):
    trace["stages"]["retrieval"]["input_data"] = {"query": trace["query"], "k": 1}
    trace["stages"]["reranking"] = {"status": "not_used"}
    trace["stages"]["generation"] = {"input_data": {"prompt": "Exact generation prompt."}}
    engine, _ = make_engine(judge_reply())
    verdict = engine.diagnose(trace)
    artifacts = verdict.observations["input"]["artifacts"]
    assert artifacts["generation.prompt"]["text"] == "Exact generation prompt."
    assert "retrieval.input" in artifacts
    assert artifacts["reranking.status"]["status"] == "not_used"
    assert "reranking.manifest" not in artifacts
