"""Controlled boundary interventions; labels are never part of execution telemetry."""

import json
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from importlib.resources import files
from pathlib import Path

import yaml

from rag_diagnostic.mechanisms import MECHANISM_STAGE


@dataclass(frozen=True)
class Scenario:
    id: str
    query: str
    fact: str
    limitation: str
    distractor: str
    incorrect_answer: str
    specific_query: str
    vague_answer: str | None = None  # Legacy custom manifests may supply a captured answer.
    embedding_field: str = "model"
    embedding_value: str | int = "encoder-b"
    format_variant: str = "fenced"

    @property
    def source(self):
        return f"{self.fact} {self.limitation}"


def _base(scenario):
    docs = [{"doc_id": "d1", "text": scenario.source},
            {"doc_id": "d2", "text": scenario.distractor}]
    chunks = [
        dict(
            chunk_id=f"c{i}",
            doc_id=d["doc_id"],
            text=d["text"],
            metadata=dict(section=0, chunk=0, start_offset=0, end_offset=len(d["text"])),
        )
        for i, d in enumerate(docs, 1)
    ]
    configuration = dict(
        model="encoder-a", revision="r1", dimension=2, preprocessing="identity", normalized=True
    )
    return dict(
        schema_version="1.0",
        query=scenario.query,
        execution_status="completed",
        failure_signal={"flagged": True, "reason": "quality review"},
        corpus=dict(
            complete=True,
            snapshot_id=f"{scenario.id}-v1",
            scope="Two captured source records",
            documents=docs,
        ),
        generation_instructions=(
            "Use only the supplied context. State uncertainty if facts are absent."
        ),
        stages={
            "parsing": dict(
                status="completed",
                complete=True,
                output_data=[
                    dict(text=d["text"], metadata=dict(doc_id=d["doc_id"], section=0)) for d in docs
                ],
            ),
            "chunking": dict(status="completed", complete=True, output_data=chunks),
            "document_embedding": dict(
                status="completed",
                configuration=configuration,
                output_data=[dict(chunk_id=c["chunk_id"], vector=[1.0, 0.0]) for c in chunks],
            ),
            "query_embedding": dict(
                status="completed", configuration=deepcopy(configuration), output_data=[[1.0, 0.0]]
            ),
            "indexing": dict(
                status="completed", output_data=dict(complete=True, indexed_ids=["c1", "c2"])
            ),
            "reranking": dict(status="not_used"),
        },
    )


def _finish(trace, retrieved, selected, assembled, delivered, answer):
    stages = trace["stages"]
    stages["retrieval"] = dict(
        status="completed", k=len(retrieved) or 1, output_data=deepcopy(retrieved)
    )
    selected = retrieved if selected is None else selected
    stages["selection"] = dict(
        status="completed",
        output_data=dict(
            complete=True,
            decisions=[
                dict(
                    chunk_id=c["chunk_id"],
                    selected=c in selected,
                    score=c["score"],
                    reason="included" if c in selected else "unspecified",
                )
                for c in retrieved
            ],
        ),
    )
    text = "\n\n".join(c["text"] for c in selected) if assembled is None else assembled
    stages["context_assembly"] = dict(
        status="completed",
        pre_truncation=text,
        post_truncation=text,
        output_data=dict(text=text, chunk_ids=[c["chunk_id"] for c in selected]),
    )
    delivered = text if delivered is None else delivered
    stages["generation"] = dict(
        status="completed",
        input_data=dict(
            prompt=f"Question:\n{trace['query']}\n\nContext:\n{delivered}",
            delivered_context=delivered,
            system_instruction=trace["generation_instructions"],
            model="captured-generator",
        ),
    )
    trace["final_answer"] = answer


def _candidate(chunk, rank=1, score=0.9):
    return dict(
        chunk_id=chunk["chunk_id"],
        doc_id=chunk["doc_id"],
        text=chunk["text"],
        rank=rank,
        score=score,
    )


def _case(mechanism, scenario):
    source, fact = scenario.source, scenario.fact
    t = _base(scenario)
    s = t["stages"]
    target, noise = [
        _candidate(c, i, 0.9 if i == 1 else 0.3)
        for i, c in enumerate(s["chunking"]["output_data"], 1)
    ]
    retrieved, selected, assembled, delivered, answer = [target], None, None, None, source
    no_evidence = "The supplied records do not answer the question."
    if mechanism == "MISSING_SOURCE_INFORMATION":
        t["corpus"]["documents"][0]["text"] = noise["text"]
        s["parsing"]["output_data"][0]["text"] = noise["text"]
        s["chunking"]["output_data"][0].update(text=noise["text"])
        s["chunking"]["output_data"][0]["metadata"]["end_offset"] = len(noise["text"])
        retrieved, answer = [noise], no_evidence
    elif mechanism == "EXTRACTION_LOSS":
        s["parsing"]["output_data"][0]["text"] = fact
        s["chunking"]["output_data"][0]["text"] = fact
        s["chunking"]["output_data"][0]["metadata"]["end_offset"] = len(fact)
        target["text"] = fact
        answer = fact + " The limitation is not available in context."
    elif mechanism == "CHUNK_FRAGMENTATION":
        split = len(fact) + 1 + scenario.limitation.index(" but ")
        pieces = [source[:split], source[split:]]
        chunks = []
        start = 0
        for i, text in enumerate(pieces):
            chunks.append(
                dict(
                    chunk_id=f"part{i}",
                    doc_id="d1",
                    text=text,
                    metadata=dict(
                        section=0, chunk=i, start_offset=start, end_offset=start + len(text)
                    ),
                )
            )
            start += len(text)
        all_chunks = [*chunks, s["chunking"]["output_data"][1]]
        s["chunking"]["output_data"] = all_chunks
        s["document_embedding"]["output_data"] = [
            dict(chunk_id=c["chunk_id"], vector=[1.0, 0.0]) for c in all_chunks
        ]
        s["indexing"]["output_data"]["indexed_ids"] = [c["chunk_id"] for c in all_chunks]
        retrieved = [_candidate(c, i + 1) for i, c in enumerate(chunks)]
        selected = retrieved[:1]
        answer = pieces[0] + "."
    elif mechanism == "EMBEDDING_MISMATCH":
        s["query_embedding"]["configuration"][scenario.embedding_field] = scenario.embedding_value
        if scenario.embedding_field == "dimension":
            s["query_embedding"]["output_data"] = [
                [1.0] + [0.0] * (scenario.embedding_value - 1)
            ]
        retrieved, answer = [noise], no_evidence
    elif mechanism == "INDEXING_FAILURE":
        s["indexing"]["output_data"]["indexed_ids"] = ["c2"]
        retrieved, answer = [noise], "No study evidence was retrieved."
    elif mechanism == "TOP_K_EXCLUSION":
        noise.update(rank=1, score=0.95)
        target.update(rank=2, score=0.85)
        t["deep_retrieval"] = [noise, target]
        t["deep_k"] = 2
        retrieved, answer = [noise], no_evidence
    elif mechanism == "RERANKING_DEGRADATION":
        retrieved, selected, answer = (
            [target, noise],
            [noise],
            no_evidence,
        )
        s["reranking"] = dict(
            status="completed", input_data=deepcopy(retrieved), output_data=[dict(noise, rank=1)]
        )
    elif mechanism in ("SIMILARITY_CUTOFF_EXCLUSION", "TOKEN_BUDGET_EXCLUSION"):
        target["score"] = 0.61
        noise.update(score=0.9, rank=1)
        target["rank"] = 2
        retrieved, selected, answer = (
            [noise, target],
            [noise],
            "No study evidence appears in context.",
        )
    elif mechanism == "CONTEXT_TRUNCATION":
        assembled, answer = fact, fact + " The limitation is not available in context."
    elif mechanism == "CONTEXT_DELIVERY_LOSS":
        delivered, answer = noise["text"], no_evidence
    elif mechanism == "INCORRECT_EVIDENCE_EXTRACTION":
        answer = scenario.incorrect_answer
    elif mechanism == "PARTIAL_EVIDENCE_EXTRACTION":
        answer = fact
    elif mechanism == "OUTPUT_FORMAT_VIOLATION":
        t["query"] += '\nReturn only valid JSON with a single key "answer".'
        answer = {
            "fenced": "```json\n" + json.dumps({"answer": source}) + "\n```",
            "extra_key": json.dumps({"answer": source, "notes": "See source"}),
            "prose": source,
            "array": json.dumps([source]),
        }[scenario.format_variant]
    elif mechanism == "SPECIFICITY_MISMATCH":
        t["query"] = scenario.specific_query
        # The complete factual answer includes accurate details outside the requested scope.
        answer = source if scenario.vague_answer is None else scenario.vague_answer
    _finish(t, retrieved, selected, assembled, delivered, answer)
    if mechanism in ("SIMILARITY_CUTOFF_EXCLUSION", "TOKEN_BUDGET_EXCLUSION"):
        decision = next(
            d for d in s["selection"]["output_data"]["decisions"] if d["chunk_id"] == "c1"
        )
        if mechanism.startswith("SIMILARITY"):
            decision.update(reason="similarity_threshold", threshold=0.7)
        else:
            decision.update(reason="token_budget", token_count=60, used_tokens=70, budget=100)
    if mechanism == "CONTEXT_TRUNCATION":
        s["context_assembly"]["pre_truncation"] = source
    if mechanism == "UNCLASSIFIED_OPERATIONAL_FAILURE":
        s["generation"] = dict(
            status="failed",
            input_data=s["generation"]["input_data"],
            error=dict(type="TransportError", message="Generator connection closed"),
        )
        t.pop("final_answer")
        t["execution_status"] = "failed"
    return t


def build_cases(manifest_path=None):
    """Return reproducible observations and separate evaluation-only expectations."""
    manifest = (
        Path(manifest_path) if manifest_path else files("rag_diagnostic") / "mechanism-cases.yaml"
    )
    spec = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    if spec["version"] != 1:
        raise ValueError("Unsupported mechanism case manifest version")
    scenarios = [Scenario(**entry) for entry in spec["scenarios"]]
    by_id = {scenario.id: scenario for scenario in scenarios}
    if len(by_id) != len(scenarios):
        raise ValueError("Duplicate scenario ID in mechanism case manifest")
    mechanisms = spec["mechanisms"]
    if len(mechanisms) != len(MECHANISM_STAGE) or set(mechanisms) != set(MECHANISM_STAGE):
        raise ValueError("Case manifest must list every mechanism exactly once")
    if len(scenarios) != 10:
        raise ValueError("Case manifest must provide ten distinct scenarios per mechanism")
    cases = []
    for mechanism in mechanisms:
        stage = MECHANISM_STAGE[mechanism]
        for scenario in scenarios:
            cases.append(
                dict(
                    trace=_case(mechanism, scenario),
                    kind="fault",
                    scenario_id=scenario.id,
                    description=f"{mechanism} / {scenario.id}",
                    expected_root=dict(
                        mechanism=mechanism,
                        technical_stage="generation" if stage == "operational" else stage,
                    ),
                    expected_faults=[mechanism],
                    target_statuses={mechanism: "FAULT"},
                )
            )
    supplemental = spec["supplemental"]
    scenario = by_id[supplemental["embedding_and_format"]]
    multi = _case("EMBEDDING_MISMATCH", scenario)
    multi["query"] += '\nReturn only valid JSON with a single key "answer".'
    multi["stages"]["generation"]["input_data"]["prompt"] = (
        f"Question:\n{multi['query']}\nContext:\n{scenario.distractor}"
    )
    cases.append(
        dict(
            trace=multi,
            kind="multi_fault",
            scenario_id=scenario.id,
            description="Embedding mismatch plus format violation",
            expected_root=dict(mechanism="EMBEDDING_MISMATCH", technical_stage="embedding"),
            expected_faults=["EMBEDDING_MISMATCH", "OUTPUT_FORMAT_VIOLATION"],
            target_statuses={"EMBEDDING_MISMATCH": "FAULT", "OUTPUT_FORMAT_VIOLATION": "FAULT"},
        )
    )
    scenario = by_id[supplemental["compliant_format"]]
    compliant = _case("OUTPUT_FORMAT_VIOLATION", scenario)
    compliant["final_answer"] = json.dumps({"answer": scenario.source})
    cases.append(
        dict(
            trace=compliant,
            kind="control",
            scenario_id=scenario.id,
            description="Compliant JSON response",
            expected_root=None,
            expected_faults=[],
            target_statuses={"OUTPUT_FORMAT_VIOLATION": "CLEAR"},
        )
    )
    scenario = by_id[supplemental["withheld_deep_retrieval"]]
    withheld = _case("TOP_K_EXCLUSION", scenario)
    withheld.pop("deep_retrieval")
    cases.append(
        dict(
            trace=withheld,
            kind="control",
            scenario_id=scenario.id,
            description="Unobserved deeper retrieval must abstain",
            expected_root=None,
            expected_faults=[],
            target_statuses={"TOP_K_EXCLUSION": "UNKNOWN"},
        )
    )
    for case in cases:
        # Opaque IDs prevent ground-truth labels leaking through telemetry identifiers.
        identity = sha256(
            f"mechanism-suite-v2:{case['kind']}:{case['description']}:{case['scenario_id']}".encode()
        ).hexdigest()[:24]
        case["trace"]["run_id"] = identity
    return cases
