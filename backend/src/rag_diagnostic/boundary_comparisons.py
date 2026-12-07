"""Compute observable differences before asking the judge about relevance."""

import json
import re
from collections import defaultdict
from difflib import SequenceMatcher

EMBEDDING_FIELDS = ("model", "revision", "dimension", "preprocessing", "normalized")


def embedding_comparison(stages):
    doc = stages.get("document_embedding", {}).get("configuration", {})
    query = stages.get("query_embedding", {}).get("configuration", {})
    doc = doc if isinstance(doc, dict) else {}
    query = query if isinstance(query, dict) else {}
    comparable = [
        key for key in EMBEDDING_FIELDS if doc.get(key) is not None and query.get(key) is not None
    ]
    return {
        "differences": {
            key: {"document": doc[key], "query": query[key]}
            for key in comparable if doc[key] != query[key]
        },
        "unobserved_fields": [key for key in EMBEDDING_FIELDS if key not in comparable],
    }


def index_comparison(stages):
    index = stages.get("indexing", {}).get("output_data") or {}
    indexed = index.get("indexed_ids")
    chunks = stages.get("chunking", {}).get("output_data")
    embeddings = stages.get("document_embedding", {}).get("output_data")
    if index.get("complete") is not True or not all(
        isinstance(value, list) for value in (indexed, chunks, embeddings)
    ):
        return None
    chunk_ids = [row.get("chunk_id") if isinstance(row, dict) else None for row in chunks]
    embedded_ids = [row.get("chunk_id") if isinstance(row, dict) else None for row in embeddings]
    for ids in (indexed, chunk_ids, embedded_ids):
        if any(not isinstance(value, str) or not value for value in ids):
            return None
        if len(ids) != len(set(ids)):
            return None
    generated, embedded, acknowledged = map(set, (chunk_ids, embedded_ids, indexed))
    return {
        "generated_count": len(generated),
        "embedded_count": len(embedded),
        "indexed_count": len(acknowledged),
        "generated_view_complete": stages["chunking"].get("complete") is not False,
        "unembedded": generated - embedded,
        "missing": (generated & embedded) - acknowledged,
    }


def reranking_comparison(stages, artifacts):
    if not {"retrieval.manifest", "reranking.manifest"} <= artifacts.keys():
        return None
    inputs = stages.get("reranking", {}).get("input_data")
    if isinstance(inputs, dict):
        inputs = inputs.get("candidates")
    after = {
        a["chunk_id"]: a["rank"]
        for key, a in artifacts.items() if key.startswith("reranking.chunk.")
    }
    before = {
        a["chunk_id"]: (key, a["rank"])
        for key, a in artifacts.items() if key.startswith("retrieval.chunk.")
    }
    if len(before) != artifacts["retrieval.manifest"]["count"] or (
        len(after) != artifacts["reranking.manifest"]["count"]
    ):
        return None
    if isinstance(inputs, list):
        if any(not isinstance(row, dict) or not isinstance(row.get("chunk_id"), str)
               for row in inputs):
            return None
        if len({row["chunk_id"] for row in inputs}) != len(inputs):
            return None
        before = {
            row["chunk_id"]: (before[row["chunk_id"]][0], row.get("rank", position))
            for position, row in enumerate(inputs, 1) if row["chunk_id"] in before
        }
    return [
        {"candidate_artifact": key, "chunk_id": chunk_id, "before_rank": rank,
         "after_rank": after.get(chunk_id)}
        for chunk_id, (key, rank) in before.items()
        if type(rank) is int and rank > 0 and (chunk_id not in after or after[chunk_id] > rank)
    ]


def truncation_comparison(stages):
    context = stages.get("context_assembly", {})
    pre, post = context.get("pre_truncation"), context.get("post_truncation")
    if not isinstance(pre, str) or not isinstance(post, str):
        return None
    if pre == post:
        return {"changed": False, "removed": [], "before_chars": len(pre), "after_chars": len(post)}
    offset = pre.find(post)
    if offset < 0:
        return None
    removed = [piece for piece in (pre[:offset], pre[offset + len(post):]) if piece.strip()]
    return {
        "changed": True, "removed": removed, "before_chars": len(pre), "after_chars": len(post),
    }


def normalized_documents(stages):
    parsing = stages.get("parsing", {})
    if parsing.get("complete") is not True or not isinstance(parsing.get("output_data"), list):
        return {}
    grouped = defaultdict(list)
    for record in parsing["output_data"]:
        key = record.get("doc_id", record.get("metadata", {}).get("doc_id"))
        if isinstance(key, str) and key:
            grouped[key].append(record["text"])
    return {key: "\n".join(parts) for key, parts in grouped.items()}


def removed_source_passages(original, normalized):
    """Return original excerpts that were deleted or replaced, ignoring whitespace."""
    words = list(re.finditer(r"\S+", original))
    source_tokens = [word.group() for word in words]
    normalized_tokens = normalized.split()
    if source_tokens == normalized_tokens:
        return []
    # SequenceMatcher's default autojunk heuristic bounds work on repetitive
    # text. Treat a deleted phrase that reappears intact as preserved.
    matcher = SequenceMatcher(None, source_tokens, normalized_tokens)
    normalized_text = " " + " ".join(normalized_tokens) + " "
    return [
        original[words[start].start():words[end - 1].end()]
        for op, start, end, _, _ in matcher.get_opcodes()
        if op in ("delete", "replace")
        and (" " + " ".join(source_tokens[start:end]) + " ") not in normalized_text
    ]


def comparison_artifacts(trace, artifacts, *, recorded_stages):
    stages = trace.get("stages", {})
    comparisons = {}

    def add(key, stage, data):
        comparisons[key] = {
            "stage": stage, "kind": "comparison",
            "text": json.dumps(data, sort_keys=True, allow_nan=False),
        }

    if "document_embedding" in stages and "query_embedding" in stages:
        add("comparison.embedding", "embedding", embedding_comparison(stages))
    index = index_comparison(recorded_stages)
    if index is not None:
        missing = sorted(index.pop("missing"))
        unembedded = sorted(index.pop("unembedded"))
        missing_ids = set(missing)
        references = {
            a["chunk_id"]: key for key, a in artifacts.items()
            if key.startswith("chunking.chunk.") and a["chunk_id"] in missing_ids
        }
        prioritized = sorted(missing, key=lambda key: (key not in references, key))
        add("comparison.indexing", "indexing", {
            **index,
            "missing_count": len(missing),
            "missing_ids_sample": prioritized[:20],
            "unembedded_count": len(unembedded), "unembedded_ids_sample": unembedded[:20],
            "missing_chunk_artifacts": dict(list(references.items())[:20]),
        })
    reranking = reranking_comparison(stages, artifacts)
    if reranking is not None:
        add("comparison.reranking", "reranking", {
            "changed_count": len(reranking), "removed_or_demoted_sample": reranking[:20],
        })
    truncation = truncation_comparison(stages)
    if truncation is not None:
        excerpts = truncation.pop("removed")
        add("comparison.truncation", "context_assembly", {
            **truncation, "removed_passages": [text[:1600] for text in excerpts],
            "excerpts_complete": all(len(text) <= 1600 for text in excerpts),
        })
    parsed = normalized_documents(recorded_stages)
    if parsed:
        remaining = 4000
        for key, original in artifacts.items():
            if not key.startswith("corpus.document.") or original["doc_id"] not in parsed:
                continue
            removed = removed_source_passages(original["text"], parsed[original["doc_id"]])
            if not removed:
                continue
            excerpts = []
            for passage in removed:
                if not remaining or len(excerpts) == 10:
                    break
                excerpt = passage[:min(remaining, 1200)]
                excerpts.append(excerpt)
                remaining -= len(excerpt)
            add(f"comparison.extraction.{key.rsplit('.', 1)[-1]}", "parsing", {
                "source_artifact": key, "doc_id": original["doc_id"],
                "removed_passage_count": len(removed), "removed_passages": excerpts,
            })
            if not remaining:
                break
    return comparisons
