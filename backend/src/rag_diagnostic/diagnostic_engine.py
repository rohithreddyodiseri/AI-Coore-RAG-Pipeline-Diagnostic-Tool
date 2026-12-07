"""Reconstruct and diagnose captured RAG traces without reference answers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from rag_diagnostic.config import DiagnosticConfig
from rag_diagnostic.judge import Judge, build_judge, citation_spans
from rag_diagnostic.runlog import RunRecord, append_jsonl
from rag_diagnostic.stage_diagnosis import StageVerdict, diagnose_stages

FORBIDDEN = {
    "reference_answer",
    "gold",
    "expected_answer",
    "gold_answer",
    "fault_type",
    "failure_mechanism",
    "expected_root",
    "expected_faults",
    "failure_category",
    "failure_categories",
}


def _reject_oracles(value):
    if isinstance(value, dict):
        if FORBIDDEN & value.keys():
            raise ValueError("Trace inputs must not contain reference answers or fault labels")
        for nested in value.values():
            _reject_oracles(nested)
    elif isinstance(value, list):
        for nested in value:
            _reject_oracles(nested)


def trace_artifacts(trace: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Normalize native QueryTrace dictionaries and the documented output_data format.

    Each citation names an artifact and a verbatim quote from that artifact's text.
    Missing stages stay missing; explicit empty outputs receive manifest artifacts.
    """
    _reject_oracles(trace)
    if (
        not isinstance(trace, dict)
        or not isinstance(trace.get("query"), str)
        or not trace["query"].strip()
    ):
        raise ValueError("trace.query must be a nonempty string")
    artifacts = {}
    observed_id_boundaries = set()

    def add(key, stage, kind, text, **metadata):
        if not isinstance(text, str):
            raise ValueError(f"{key} must contain text")
        artifacts[key] = {"stage": stage, "kind": kind, "text": text, **metadata}

    def manifest(key, stage, **data):
        add(key, stage, "manifest", json.dumps(data, sort_keys=True, allow_nan=False), **data)

    def chunks(prefix, stage, output, cutoff=None):
        if not isinstance(output, (list, tuple)):
            raise ValueError(f"{prefix} output_data must be an array")
        ids = []
        for i, item in enumerate(output):
            if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                raise ValueError(f"{prefix} chunks require a text string")
            chunk_id = str(item.get("chunk_id", item.get("id", f"{prefix}:{i}")))
            rank = item.get("rank", i + 1)
            if type(rank) is not int or rank < 1:
                raise ValueError("chunk ranks must be positive integers")
            ids.append(chunk_id)
            add(
                f"{prefix}.chunk.{i}",
                stage,
                "chunk",
                item["text"],
                chunk_id=chunk_id,
                doc_id=str(item.get("doc_id", "")),
                rank=rank,
                score=item.get("score"),
            )
        if cutoff is not None and (type(cutoff) is not int or cutoff < 1):
            raise ValueError("pipeline cutoffs must be positive integers")
        if len(ids) == len(set(ids)) and all(
            isinstance(item.get("chunk_id", item.get("id")), str)
            and item.get("chunk_id", item.get("id"))
            for item in output
        ):
            observed_id_boundaries.add(prefix)
        manifest(f"{prefix}.manifest", stage, chunk_ids=ids, count=len(ids), cutoff=cutoff)

    add("query", "generation", "query", trace["query"])
    stages = trace.get("stages", {})
    if not isinstance(stages, dict):
        raise ValueError("stages must be an object")
    for name, output_key in (("retrieval", "candidates"), ("reranking", "ranked")):
        stage = stages.get(name, {})
        if not isinstance(stage, dict):
            raise ValueError(f"stages.{name} must be an object")
        if "output_data" in stage:
            chunks(name, name, stage["output_data"], stage.get("k"))
        elif output_key in trace and (name != "reranking" or trace.get("reranker_used", True)):
            chunks(name, name, trace[output_key], trace.get(f"{name}_k"))
    context_stage = stages.get("context_assembly", {})
    if not isinstance(context_stage, dict):
        raise ValueError("stages.context_assembly must be an object")
    context = context_stage.get("output_data", trace.get("context"))
    if context is not None:
        text = context.get("text") if isinstance(context, dict) else context
        ids = context.get("chunk_ids") if isinstance(context, dict) else None
        add("context.text", "context_assembly", "context", text)
        manifest("context.manifest", "context_assembly", characters=len(text), chunk_ids=ids)
        upstream = "reranking" if "reranking.manifest" in artifacts else "retrieval"
        reranking_status = stages.get("reranking", {}).get("status")
        if (
            isinstance(ids, (list, tuple))
            and all(isinstance(chunk_id, str) and chunk_id for chunk_id in ids)
            and upstream in observed_id_boundaries
            and (
                upstream == "reranking"
                or (
                    reranking_status in (None, "not_used")
                    and trace.get("reranker_used") is not True
                )
            )
        ):
            included = set(ids)
            omitted = [
                {"artifact_id": key, "chunk_id": chunk["chunk_id"], "rank": chunk["rank"]}
                for key, chunk in artifacts.items()
                if key.startswith(f"{upstream}.chunk.") and chunk["chunk_id"] not in included
            ]
            manifest(
                "context.omissions", "context_assembly",
                input_boundary=upstream, omitted_chunks=omitted,
            )
    answer_key = "final_answer" if "final_answer" in trace else "answer"
    if answer_key in trace:
        add("generation.answer", "generation", "answer", trace[answer_key])
        manifest("generation.manifest", "generation", characters=len(trace[answer_key]))
    instructions = trace.get("generation_instructions")
    if instructions is not None:
        add("generation.instructions", "generation", "instructions", instructions)
    if "deep_retrieval" in trace:
        chunks("deep", "retrieval", trace["deep_retrieval"], trace.get("deep_k"))
    if "corpus" in trace:
        corpus = trace["corpus"]
        if not isinstance(corpus, dict) or not isinstance(corpus.get("documents"), list):
            raise ValueError("corpus requires a documents array")
        complete = corpus.get("complete", False)
        if type(complete) is not bool:
            raise ValueError("corpus.complete must be boolean")
        if complete and any(
            not isinstance(corpus.get(key), str) or not corpus[key].strip()
            for key in ("snapshot_id", "scope")
        ):
            raise ValueError("a complete corpus requires snapshot_id and scope")
        doc_ids = []
        for i, doc in enumerate(corpus["documents"]):
            if (
                not isinstance(doc, dict)
                or not isinstance(doc.get("doc_id"), str)
                or not doc["doc_id"].strip()
            ):
                raise ValueError("corpus documents require a doc_id string")
            doc_ids.append(doc["doc_id"])
            add(f"corpus.document.{i}", "corpus", "document", doc.get("text"), doc_id=doc["doc_id"])
        if len(doc_ids) != len(set(doc_ids)):
            raise ValueError("duplicate corpus document IDs")
        manifest(
            "corpus.manifest",
            "corpus",
            complete=complete,
            scope=corpus.get("scope"),
            snapshot_id=corpus.get("snapshot_id"),
            document_ids=doc_ids,
            total_documents=corpus.get("total_documents", len(doc_ids)),
            selection=corpus.get("selection", "all supplied documents"),
            truncated_document_ids=corpus.get("truncated_document_ids", []),
        )
    for name in ("retrieval", "reranking", "context_assembly", "generation"):
        stage = stages.get(name, {})
        if "input_data" in stage:
            add(
                f"{name}.input",
                name,
                "stage_input",
                json.dumps(stage["input_data"], sort_keys=True, allow_nan=False),
            )
        if stage.get("status") == "not_used":
            manifest(f"{name}.status", name, status="not_used")
    for name in ("parsing", "chunking", "document_embedding", "indexing", "query_embedding"):
        stage = stages.get(name, {})
        if not isinstance(stage, dict):
            raise ValueError(f"stages.{name} must be an object")
        if "input_data" in stage:
            add(
                f"{name}.input",
                name,
                "stage_input",
                json.dumps(stage["input_data"], sort_keys=True),
            )
        if "output_data" in stage:
            output = stage["output_data"]
            if name == "chunking":
                chunks(name, name, output)
                observed = artifacts[f"{name}.manifest"]
                manifest(
                    f"{name}.manifest",
                    name,
                    chunk_ids=observed["chunk_ids"],
                    count=observed["count"],
                    complete=stage.get("complete", True),
                    total_records=stage.get("total_records", len(output)),
                )
            elif name == "parsing":
                for i, document in enumerate(output):
                    add(
                        f"parsing.document.{i}",
                        name,
                        "document",
                        document["text"],
                        doc_id=str(document.get("metadata", {}).get("doc_id", "")),
                    )
                manifest(
                    "parsing.manifest",
                    name,
                    count=len(output),
                    complete=stage.get("complete", True),
                )
            elif name in ("document_embedding", "query_embedding"):
                vectors = [item["vector"] if isinstance(item, dict) else item for item in output]
                manifest(
                    f"{name}.manifest",
                    name,
                    count=len(vectors),
                    dimensions=sorted({len(vector) for vector in vectors}),
                    vectors_sha256=hashlib.sha256(json.dumps(vectors).encode()).hexdigest(),
                )
            else:
                manifest(f"{name}.manifest", name, **output)
        if stage.get("status"):
            manifest(
                f"{name}.status",
                name,
                status=stage["status"],
                recorded_at=stage.get("recorded_at"),
                error=stage.get("error"),
            )
    generation_input = stages.get("generation", {}).get("input_data", {})
    if isinstance(generation_input, dict) and "prompt" in generation_input:
        add("generation.prompt", "generation", "prompt", generation_input["prompt"])
    if trace.get("inspection_errors"):
        add(
            "inspection.errors",
            "retrieval",
            "inspection_note",
            json.dumps(trace["inspection_errors"], sort_keys=True),
        )
    return artifacts


def _citations(evidence, artifacts):
    if not isinstance(evidence, list) or not evidence:
        raise ValueError("non-unknown evaluations require artifact citations")
    resolved = []
    for citation in evidence:
        if not isinstance(citation, dict) or set(citation) not in (
            {"artifact_id", "quote"}, {"artifact_id", "span_id"},
        ):
            raise ValueError("invalid citation schema")
        artifact_id = citation["artifact_id"]
        if not isinstance(artifact_id, str) or artifact_id not in artifacts:
            raise ValueError("citation must reference a known artifact")
        artifact = artifacts[artifact_id]
        if "span_id" in citation:
            span_id = citation["span_id"]
            spans = citation_spans(artifact)
            if type(span_id) is not int or not 0 <= span_id < len(spans):
                raise ValueError("citation must reference an existing span of its artifact")
            quote = spans[span_id]
        else:
            quote = citation["quote"]
        if (
            not isinstance(quote, str)
            or not quote.strip()
            or quote not in artifact["text"]
        ):
            raise ValueError("citation must reference a nonempty verbatim artifact quote")
        resolved.append({"artifact_id": artifact_id, "quote": quote})
    return resolved


class DiagnosticEngine:
    """Public entry point for saved traces from arbitrary RAG systems."""

    def __init__(self, config: DiagnosticConfig | None = None, judge: Judge | None = None):
        self.config = config or DiagnosticConfig()
        self.judge = judge or build_judge(self.config)

    def diagnose(
        self,
        trace: dict,
        run_id: str | None = None,
        pipeline: dict | None = None,
        run: RunRecord | None = None,
    ) -> StageVerdict:
        return diagnose_stages(self, trace, run_id, pipeline, run)

    def _judge_view(self, trace):
        # Corpus spans and the envelope may carry the same snapshot. Bound it once
        # and use the same view at both boundaries; never leave an unbounded alias.
        stages = trace.get("stages", {})
        corpus_stage = stages.get("corpus", {})
        stage_corpus = corpus_stage.get("output_data")
        corpus = trace.get("corpus", stage_corpus)
        same_snapshot = isinstance(stage_corpus, dict) and stage_corpus == corpus
        separate_snapshot = isinstance(stage_corpus, dict) and not same_snapshot
        budget = self.config.corpus_budget_chars
        if separate_snapshot:
            # Distinct snapshots must not be silently substituted for each other.
            budget //= 2
        view = self._bounded_judge_view(
            {**trace, **({"corpus": corpus} if corpus is not None else {})}, budget
        )
        if isinstance(stage_corpus, dict):
            bounded_corpus = view["corpus"] if same_snapshot else self._bounded_judge_view(
                {"corpus": stage_corpus, "stages": {}}, budget
            )["corpus"]
            view = {
                **view,
                "stages": {
                    **view.get("stages", {}),
                    "corpus": {**corpus_stage, "output_data": bounded_corpus},
                },
            }
        return view

    def _bounded_judge_view(self, trace, budget):
        """Bound only corpus text sent to the LLM; preserve full original trace in the report.

        Source selection is inspection scoping, never a correctness or fault decision.
        Any omitted or shortened corpus content makes completeness false.
        """
        stages = trace.get("stages", {})
        bounded_stages = dict(stages)
        views = 1 + sum(
            isinstance(stages.get(name, {}).get("output_data"), list)
            for name in ("parsing", "chunking")
        )
        text_budget = budget // views
        retrieved = stages.get("retrieval", {}).get("output_data", trace.get("candidates", []))
        relevant = [*retrieved, *trace.get("deep_retrieval", [])]
        doc_ids = {row.get("doc_id") for row in relevant}
        chunk_ids = {row.get("chunk_id") for row in relevant}
        changed = False
        for name in ("parsing", "chunking"):
            stage = stages.get(name, {})
            output = stage.get("output_data")
            if (
                not isinstance(output, list)
                or sum(len(row.get("text", "")) for row in output) <= text_budget
            ):
                continue
            remaining, selected = text_budget, []
            ordered = sorted(
                output,
                key=lambda row: (
                    row.get("chunk_id") not in chunk_ids,
                    row.get("doc_id", row.get("metadata", {}).get("doc_id")) not in doc_ids,
                    row.get("chunk_id", row.get("metadata", {}).get("doc_id", "")),
                ),
            )
            for row in ordered:
                if remaining <= 0:
                    break
                text = row.get("text", "")[:remaining]
                selected.append({**row, "text": text})
                remaining -= len(text)
            bounded_stages[name] = {
                **stage,
                "output_data": selected,
                "complete": False,
                "total_records": len(output),
            }
            changed = True
        if changed:
            trace = {**trace, "stages": bounded_stages}
        corpus = trace.get("corpus") if isinstance(trace, dict) else None
        if not isinstance(corpus, dict) or not isinstance(corpus.get("documents"), list):
            return trace
        docs = corpus["documents"]
        if sum(len(doc.get("text", "")) for doc in docs) <= text_budget:
            return trace
        stages = trace.get("stages", {})
        retrieved = stages.get("retrieval", {}).get("output_data", trace.get("candidates", []))
        priority = {doc.get("doc_id") for doc in [*retrieved, *trace.get("deep_retrieval", [])]}
        remaining, selected, truncated = text_budget, [], []
        for doc in sorted(
            docs, key=lambda d: (d.get("doc_id") not in priority, d.get("doc_id", ""))
        ):
            if remaining <= 0:
                break
            text = doc["text"][:remaining]
            selected.append({**doc, "text": text})
            if len(text) < len(doc["text"]):
                truncated.append(doc["doc_id"])
            remaining -= len(text)
        return {
            **trace,
            "corpus": {
                **corpus,
                "documents": selected,
                "complete": False,
                "total_documents": len(docs),
                "truncated_document_ids": truncated,
                "selection": "Bounded corpus view: retrieval/deep-search document IDs first, "
                "then stable document order; full corpus retained in recorded trace.",
            },
        }

    def record_error(self, trace, run, error, run_id=None):
        append_jsonl(
            Path(self.config.runs_dir) / "diagnoses.jsonl",
            {
                "run_id": run_id,
                "status": "error",
                "trace": trace,
                "error": str(error),
                "run": run.to_dict(),
            },
        )
