"""Judge payloads bound every source alias and retain resolvable citations."""

import copy
import json

from conftest import judge_reply, sample_trace

from rag_diagnostic.judge import citation_spans, judge_prompt
from rag_diagnostic.stage_diagnosis import reconstruct


def test_corpus_span_cannot_bypass_budget(make_engine):
    trace = sample_trace()
    source = "source words " * 20000 + "UNBOUNDED_SOURCE_TAIL"
    trace["corpus"] = {
        "documents": [{"doc_id": "d", "text": source}],
        "complete": True, "snapshot_id": "snapshot", "scope": "all sources",
    }
    trace["stages"]["corpus"] = {"status": "completed", "output_data": trace["corpus"]}
    trace["stages"]["parsing"] = {
        "complete": True,
        "output_data": [{"text": source, "metadata": {"doc_id": "d"}}],
    }
    original = copy.deepcopy(trace)
    engine, client = make_engine(judge_reply(), corpus_budget_chars=300)
    view = engine._judge_view(trace)
    assert view["stages"]["corpus"]["output_data"] == view["corpus"]
    assert view["corpus"]["complete"] is False
    verdict = engine.diagnose(trace)
    assert client.calls == 1
    prompt = client.requests[0]["contents"]
    assert "UNBOUNDED_SOURCE_TAIL" not in prompt
    assert len(prompt) <= engine.config.max_judge_input_chars
    assert trace == original == verdict.observations["trace"]


def test_stage_only_corpus_is_bounded_and_distinct_snapshots_stay_distinct(make_engine):
    engine, _ = make_engine(judge_reply(), corpus_budget_chars=100)
    trace = sample_trace()
    trace["stages"]["corpus"] = {"output_data": {
        "documents": [{"doc_id": "d", "text": "A" * 1000}], "complete": False,
    }}
    view = engine._judge_view(trace)
    assert len(view["corpus"]["documents"][0]["text"]) <= 100
    trace["corpus"] = {
        "documents": [{"doc_id": "other", "text": "B" * 1000}], "complete": False,
    }
    view = engine._judge_view(trace)
    a = view["stages"]["corpus"]["output_data"]["documents"][0]
    b = view["corpus"]["documents"][0]
    assert a["doc_id"] == "d" and b["doc_id"] == "other"
    assert len(a["text"]) + len(b["text"]) <= 100


def test_repeated_boundaries_and_text_use_resolvable_references():
    trace = sample_trace()
    text = "Unique evidence passage. " * 40
    trace["stages"]["generation"] = {"input_data": {
        "prompt": text, "delivered_context": text,
    }, "output_data": trace["final_answer"]}
    artifacts, boundaries = reconstruct(trace)
    payload = {"artifacts": artifacts, "boundaries": boundaries}
    encoded = judge_prompt(payload)
    wire = json.loads(encoded)
    assert all(set(ref) == {"artifact_id"} for ref in wire["boundaries"].values())
    boundary = json.loads(artifacts["boundary.generation"]["text"])
    assert boundary["input_data"] == {"artifact_id": "generation.input"}
    assert text not in artifacts["generation.input"]["text"]
    aliases = {k: a for k, a in wire["artifacts"].items() if "text_ref" in a}
    assert aliases
    for key, alias in aliases.items():
        target = alias["text_ref"]
        assert "text_ref" not in wire["artifacts"][target]
        assert citation_spans(artifacts[key]) == citation_spans(artifacts[target])
    assert artifacts["generation.prompt"]["text"] == text
