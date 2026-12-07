"""Build paired reference RAG indexes to reproduce a chunk fragmentation fault."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import yaml

from rag_diagnostic.telemetry import load_execution
from rag_pipeline.config import Settings
from rag_pipeline.corpus import OpenRAGBenchLoader
from rag_pipeline.pipeline import RAGPipeline
from rag_pipeline.telemetry import setup_tracing


def build_experiment(manifest: Path, output: Path, settings: Settings):
    spec = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    fields = {"document_id", "title", "passage", "split_before", "query"}
    if (
        not isinstance(spec, dict)
        or set(spec) != fields | {"version"}
        or type(spec["version"]) is not int
        or spec["version"] != 1
        or any(not isinstance(spec[key], str) or not spec[key].strip() for key in fields)
    ):
        raise ValueError("Expected a version 1 manifest with document_id, title, passage, "
                         "split_before and query")
    passage = spec["passage"].strip()
    marker = spec["split_before"]
    local_offset = passage.find(marker)
    if local_offset <= 0 or passage.find(marker, local_offset + 1) != -1:
        raise ValueError("split_before must occur exactly once inside the passage")

    # Create a fresh experiment directory to prevent mixing old and new chunks.
    output = output.resolve()
    output.mkdir(parents=True)
    corpus = output / "corpus"
    corpus.mkdir()
    (corpus / "source.json").write_text(json.dumps({
        "id": spec["document_id"],
        "title": spec["title"],
        "sections": [{"text": passage}],
    }), encoding="utf-8")
    [document] = OpenRAGBenchLoader(corpus).load()
    if not document.text.endswith(passage):
        raise ValueError("The parser did not preserve the configured passage as a section")
    offset = len(document.text) - len(passage) + local_offset

    shared = replace(
        settings,
        corpus_dir=corpus,
        chroma_dir=output / "chroma",
        diagnostics_dir=output / "telemetry",
        chunk_size=len(document.text),
        chunk_overlap=0,
        top_k=1,
    )
    baseline = RAGPipeline(replace(shared, collection="variant_a"))
    fragmented = RAGPipeline(replace(shared, collection="variant_b"))
    if baseline.index([document]) != 1 or fragmented.index(
        [document], split_offset=lambda _: offset
    ) != 2:
        raise RuntimeError("Expected one intact chunk and two split chunks")
    (output / "experiment.json").write_text(json.dumps({
        **spec,
        "normalized_split_offset": offset,
        "embedding_model": settings.embedding_model,
        "top_k": shared.top_k,
        "baseline_collection": baseline.settings.collection,
        "fragmented_collection": fragmented.settings.collection,
    }, indent=2) + "\n", encoding="utf-8")
    return baseline, fragmented, spec["query"]


def _verify_trace(path: Path, expected_chunks: int):
    """Check the intervention against observed telemetry, without scoring the answer."""
    trace = load_execution(path)
    stages = trace["stages"]
    [document] = stages["parsing"]["output_data"]
    chunks = stages["chunking"]["output_data"]
    index = stages["indexing"]["output_data"]
    if (
        len(chunks) != expected_chunks
        or index.get("complete") is not True
        or set(index["indexed_ids"]) != {chunk["chunk_id"] for chunk in chunks}
    ):
        raise RuntimeError("The trace does not confirm the expected indexed chunks")

    position = 0
    for number, chunk in enumerate(chunks):
        meta = chunk["metadata"]
        end = position + len(chunk["text"])
        if (
            chunk["doc_id"] != document["metadata"]["doc_id"]
            or meta["section"] != document["metadata"]["section"]
            or meta["chunk"] != number
            or (meta["start_offset"], meta["end_offset"]) != (position, end)
            or document["text"][position:end] != chunk["text"]
        ):
            raise RuntimeError("The trace does not confirm contiguous chunk lineage")
        position = end
    if position != len(document["text"]):
        raise RuntimeError("The indexed chunks do not preserve the full parsed passage")

    retrieval = stages["retrieval"]
    request = stages["generation"]["input_data"]
    candidates = retrieval["output_data"]
    if retrieval.get("k") != 1 or len(candidates) != 1:
        raise RuntimeError("Expected top-1 retrieval in both variants")
    [candidate] = candidates
    context = request["delivered_context"]
    context_ids = stages["context_assembly"]["output_data"]["chunk_ids"]
    if (
        context_ids != [candidate["chunk_id"]]
        or context != f"[1] {candidate['text']}"
        or context not in request["prompt"]
        or not any(
            chunk["chunk_id"] == candidate["chunk_id"] and chunk["text"] == candidate["text"]
            for chunk in chunks
        )
    ):
        raise RuntimeError("The actual generation request did not receive the selected chunk")
    return document["text"], candidate


def run_experiment(baseline: RAGPipeline, fragmented: RAGPipeline, query: str) -> None:
    """Execute both variants through normal generation and check the recorded traces."""
    normalized_text = []
    for pipeline, reason, expected_chunks in (
        (baseline, None, 1),
        (fragmented, "Review answer coverage", 2),
    ):
        answer, _ = pipeline.ask(query, failure_reason=reason)
        path = pipeline.last_trace_path
        if path is None:
            raise RuntimeError("The reference pipeline did not save a query trace")
        document, candidate = _verify_trace(path, expected_chunks)
        normalized_text.append(document)
        print(f"\n{pipeline.settings.collection}: {answer}")
        print(f"Trace: {path}")
        print(f"Trace verified: {expected_chunks} indexed chunk(s), one delivered to generation")
        print(f"Delivered chunk: {candidate['chunk_id']}")
    if normalized_text[0] != normalized_text[1]:
        raise RuntimeError("The baseline and split traces used different normalized text")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path, help="New experiment directory")
    parser.add_argument(
        "--ask", action="store_true", help="Run both variants and flag the split run for diagnosis",
    )
    args = parser.parse_args(argv)
    try:
        baseline, fragmented, query = build_experiment(
            args.manifest, args.output_dir, Settings.from_env()
        )
        print(f"Built variant_a (one chunk) and variant_b (two chunks) in {args.output_dir}")
        print(f"Query: {query}")
        if args.ask:
            provider = setup_tracing()
            try:
                run_experiment(baseline, fragmented, query)
            finally:
                if provider is not None:
                    provider.shutdown()
    except (OSError, RuntimeError, ValueError, yaml.YAMLError) as error:
        parser.exit(1, f"Experiment failed. {error}\n")


if __name__ == "__main__":
    main()
