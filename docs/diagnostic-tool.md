# Execution telemetry and RAG failure attribution

`rag_pipeline` emits execution records. `rag_diagnostic` consumes those records,
inspects stage boundaries and captured corpus evidence, and returns a structured
stage-based technical root-cause attribution using the Gemini LLM judge. See
[Stage-based diagnosis](stage-diagnosis.md) for the current 15-mechanism taxonomy,
operational fallback, validation rules and schema-v2 report. The ingestion path does not import
or execute the reference pipeline. No reference answer or known answer location
is required or accepted.

```mermaid
flowchart LR
    Index[Index build] --> Artifacts[Immutable parsing, chunks, vectors and corpus artifacts]
    Pipeline[RAG query execution] --> Events[PipelineTrace JSONL events]
    Artifacts --> Events
    Flag[Failure signal] --> Events
    Events --> Consumer[Diagnostic ingestion / watcher]
    Consumer --> Judge[Gemini trace judge]
    Judge --> Report[Attributed JSON verdict and evidence]
```

## Capture, flag, and diagnose

Activate the project environment, install the project with `python -m pip install
-e '.[dev]'`, and set `GEMINI_API_KEY` in the ignored `.env` file. Both generation
and judging default to `gemini-3.5-flash-lite`.

Indexing automatically captures its build artifacts:

```bash
rag-pipeline index
```

Every query automatically produces a structured JSONL trace in
`RAG_DIAGNOSTICS_DIR` (default `data/diagnostics`). The pipeline prints its path:

```bash
rag-pipeline ask "What methods improve retrieval quality?"
```

After an engineer or an application flags the returned response as failing:

```bash
rag-diagnose flag --trace /path/to/execution.jsonl --reason "Response omitted requested details"
```

Consume that captured execution and emit the structured verdict:

```bash
rag-diagnose ingest --trace /path/to/execution.jsonl --json --report-out runs/report.json
```

The query, retrieval, and generation are **not rerun**. The only inference is the
judge's assessment of captured observations. A producer can already know the run
should be reviewed and attach the signal during execution:

```bash
rag-pipeline ask "What methods improve retrieval quality?" --failure-reason "Flagged by response monitoring"
```

For automatic asynchronous consumption, run the local file-store watcher:

```bash
rag-diagnose watch --trace-dir data/diagnostics --config configs/diagnostic.json --json
```

Only terminal executions with `failure_signal.flagged: true` are processed.
Operational query failures are published and flagged automatically. Use `--once`
for a single poll or a scheduled job; `--poll-interval` controls the continuous
consumer. The worker is intentionally started separately from the RAG application.
Unflagged runs incur no judge call. Stop the worker with Ctrl-C.

The watcher persists processed input/configuration identities in
`runs/ingestion.json`, writes JSON reports under `runs/reports`, and preserves the
producer's `run_id`. Repeated deliveries and clean worker restarts skip processed
inputs. A crash before checkpointing can repeat a report write; the judge cache
prevents another model call for identical observed inputs. Provider errors leave
the run unacknowledged. Continuous `watch` retries Gemini 429/500/502/503/504
failures with exponential backoff capped at 60 seconds; `watch --once` and manual
`ingest` return an error so a scheduler or caller can observe the failed attempt.

## Python interfaces

The producer can call `pipeline.ask(query)` or `pipeline.run_with_trace(query)`.
Both call the same execution function and automatically publish the same stage
telemetry. `pipeline.flag_last_run(reason)` appends a failure signal for the most
recent execution. `PipelineTrace.flag(path, reason)` flags a published log directly.

The consumer accepts the producer's log or a standalone JSON envelope:

```python
from pathlib import Path
from rag_diagnostic.config import DiagnosticConfig
from rag_diagnostic.diagnostic_engine import DiagnosticEngine
from rag_diagnostic.ingestion import TelemetryIngestor

consumer = TelemetryIngestor(DiagnosticEngine(DiagnosticConfig()))
verdict, report_path = consumer.ingest(Path("data/diagnostics/execution.jsonl"))
print(verdict.to_dict())
```

Services with telemetry already loaded from a database, message queue, or trace
collector can pass the execution dictionary directly to
`DiagnosticEngine(config).diagnose(payload)`. The local watcher implements a file
store transport; no OpenTelemetry collector, HTTP endpoint, or database deployment
is required or configured by this change.

## Standard producer contract

[telemetry.schema.json](telemetry.schema.json) defines the v1 envelope. Its fields
are `schema_version: "1.0"`, a stable `run_id`, `query`, `execution_status`
(`completed` or `failed`), `pipeline` settings/code identity, and `stages`.
`final_answer` is present only if generation actually returned an answer.
`failure_signal` contains a boolean `flagged` and an optional textual `reason`.
The failure reason routes the record; it is not treated as a trusted fault label.

Each observed stage records `status`, exact `input_data`, exact `output_data`, and
an error when execution failed. Omit unobserved output fields. An observed empty
array/string and a missing stage are different evidence states. `not_used` means
the producer deliberately bypassed a stage. The reference pipeline currently has
no reranker and records it as `not_used`; external systems should emit their real
reranking results.

| Stage              | Captured evidence                                                                            |
| ------------------ | -------------------------------------------------------------------------------------------- |
| Corpus             | Original source snapshot and its declared completeness, recorded during indexing.           |
| Parsing            | Parsed document/section text with source metadata, recorded during indexing.                 |
| Chunking           | Actual stable chunk IDs, source IDs, text, section/chunk metadata.                           |
| Document embedding | Chunk-to-vector mapping and configured embedding model.                                      |
| Indexing           | Build lineage, embedding model, collection and indexed chunk count.                          |
| Query embedding    | Actual model input and the query vector used for retrieval.                                  |
| Retrieval          | Requested cutoff and returned chunk IDs, text, source metadata, ranks and similarity scores. |
| Reranking          | Actual reordered outputs, or an explicit unused stage.                                       |
| Selection          | Candidate IDs, selected IDs, and recorded exclusion decisions.                               |
| Context assembly   | Selected chunk IDs and exact model context text.                                             |
| Generation         | Actual prompt, system instructions, model, temperature, and response.                        |

Retrieval/reranking outputs use arrays of objects with `chunk_id`, `doc_id`, `text`,
positive one-based `rank`, and `score`. Their `k` is the applicable selection
cutoff. Context output is the exact string or `{chunk_ids, text}`. A corpus snapshot
contains `{documents: [{doc_id, text}], snapshot_id, scope, complete}`. Declare
completeness only for the entire named snapshot; a bounded search, unreadable
source, sample, or truncated view is not complete.

Reference index builds persist artifacts under
`data/diagnostics/indexes/<index_run_id>/`. Query envelopes link their immutable
manifest via `pipeline.index_snapshot`. A locator under the Chroma directory
preserves this connection when the RAG process restarts. The consumer validates
manifest and artifact SHA-256 hashes before hydrating parsing, chunking, embedding,
and corpus data. These stages are marked `recorded_at: "index_build"`; they are not
misrepresented as having run anew on every query. A build reference describes the
recorded build, not unobserved changes made externally to the vector database.

Index-time corpus completeness is true only when every configured source JSON file
was represented and readable. Limited/partial builds remain incomplete. Source text
is captured at build time; ingestion does not silently substitute today's corpus
for historical evidence. Existing indexes built before telemetry was enabled
still support query diagnosis, but their unrecorded upstream evidence stays unknown.
A later deliberate index build will produce the additional artifacts. Ingestion
never resets or rebuilds the index.

For upstream evidence in OTLP query traces, restart the reference app with
`RAG_TRACE_CONTENT=1`. The exporter verifies artifacts using the build snapshot's
recorded artifact root, even if query logs now use another directory. Missing or
invalid snapshots and evidence exceeding the 256000-byte per-value export limit
are reported in `inspection_errors`. Historical traces are not backfilled.
If the collection has no saved snapshot, build it deliberately with
`rag-pipeline index` using the same corpus, Chroma directory and collection as
the UI server. The reference context builder also records equal before/after
truncation text because it currently applies no truncation.

Artifact paths must be relative to the authorized artifact root, normally the
trace file's directory. Checksums and path containment are enforced. If query logs
were moved or a separate diagnostics directory was used after indexing, pass
`--artifact-root /path/to/original/diagnostics` to ingestion/watching. Absolute paths
advertised by a producer are not automatically followed. Missing, damaged, or
inaccessible artifacts produce explicit inspection errors and cannot establish
corpus completeness. Self-contained external envelopes can supply stage outputs
and corpus documents directly without artifact files or an adapter.

JSONL transport uses `run_id`, `stage`, `status`, `inputs`, and `outputs` on each
event. A terminal `stage: "execution"` event carries the standard envelope in
`outputs`; `stage: "failure_flag"` signals review. Existing stage-only PipelineTrace
logs are also reconstructed when their query completion event is available.
In-progress records and partial trailing writes are retried. Multiple runs in a
file are processed independently; manual ingestion selects one using `--run-id`.
–

See [Diagnostic OTLP server](otlp-server.md) to start the receiver, register an
app, and obtain exporter settings.

## OpenTelemetry producer contract v1

The application exports standard OTLP spans with an OpenTelemetry SDK. The
diagnostic receiver assembles spans and writes one normalized JSON record per RAG
execution using [telemetry.schema.json](telemetry.schema.json). The schema also
covers the existing file-based execution envelope. The application can reuse
its current stage hooks and does not need a second exporter or a JSON file
writer for this integration. See the
[OTLP exporter configuration](https://opentelemetry.io/docs/languages/sdk-configuration/otlp-exporter/).

### What the reference app should emit

1. Configure an OTLP trace exporter and batch span processor at server startup.
   For OTLP/HTTP, set `OTEL_EXPORTER_OTLP_TRACES_PROTOCOL=http/protobuf` and
   set `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` to the onboarding URL including
   `/v1/traces`. Set `OTEL_SERVICE_NAME` to the registered name and
   `OTEL_EXPORTER_OTLP_TRACES_HEADERS` to the credential header from onboarding.
   Inject the credential into the server environment. Never put it in a span.
2. Open one execution span named `rag.query` around each user query. It may
   be a child of an existing HTTP span. Set the version when opening the span
   and the outcome before ending it. A runtime error is flagged automatically
   by the receiver. To flag a completed query for quality review, set the
   failure flag or send feedback separately after the span ends.
3. Wrap each observed logical stage with a descendant span and propagate the
   active context through async work. Add these attributes to existing spans
   where practical. Emit at most one tagged span per stage per execution.
   Keep retries and individual provider calls as ordinary descendants of that
   logical stage. The receiver identifies stages by attribute, so existing
   instrumentation can keep its span names. In the reference pipeline, tag
   the existing `prompt_construction` step as `context_assembly`.

| Location       | Attribute                                       | Type         | Requirement and meaning                                                                              |
| -------------- | ----------------------------------------------- | ------------ | ---------------------------------------------------------------------------------------------------- |
| Resource       | `service.name`                                  | string       | Required on the execution span's resource. Matches the registered service.                           |
| Execution span | `rag.telemetry.version`                         | string       | Required. Set to `1.0`.                                                                              |
| Execution span | `rag.execution.status`                          | string       | Required. `completed` or `failed`. Also set OpenTelemetry span status to ERROR for runtime failures. |
| Execution span | `rag.query.text`                                | string       | Optional. Actual nonblank query text, needed for engine diagnosis.                                   |
| Execution span | `rag.answer.text`                               | string       | Optional. Final answer actually returned to the caller.                                              |
| Execution span | `rag.generation.instructions`                   | string       | Optional. Actual generation instructions used.                                                       |
| Execution span | `rag.failure.flagged`                           | boolean      | Optional. True to request diagnosis of a completed query. Defaults to false for completed queries.   |
| Execution span | `rag.failure.reason`                            | string       | Optional. Sanitized reason for review.                                                               |
| Execution span | `rag.stages.not_used`                           | string array | Optional. Stages the application deliberately bypassed, such as reranking.                           |
| Stage span     | `rag.stage`                                     | string       | Required for stages in the table below. Use the canonical stage name.                                |
| Stage span     | `rag.stage.status`                              | string       | Required. `completed` or `failed`. Set span status to ERROR for a failed stage.                      |
| Stage span     | `rag.stage.k`                                   | integer      | Optional. Actual positive cutoff requested for retrieval or reranking.                               |
| Stage span     | `rag.stage.recorded_at`                         | string       | `index_build` for captured build artifacts attached to a query trace.                                |
| Stage span     | `rag.stage.complete`                            | boolean      | Optional. Whether the exported output fully covers the recorded stage scope. Omit with absent output. |
| Stage span     | `rag.stage.index_run_id`                        | string       | Index build run ID shared by the captured build artifacts.                                           |
| Stage span     | `rag.stage.input_json`, `rag.stage.output_json` | string       | Optional. Each string contains one complete JSON value using the shapes below.                       |
| Stage span     | `error.type`                                    | string       | Optional. A sanitized error category for a failed stage.                                             |

Capture metadata by default. Queries, prompts, retrieved passages, model
responses, and vectors are opt-in evidence. Apply redaction and size limits
before export. Omit an evidence attribute if policy or limits prevent sending a
whole meaningful value. Do not truncate the JSON string, substitute an empty
array for omitted results, or include credentials, reference answers, or
ground-truth labels. Apply the same content policy to auto-instrumented spans.

### Evidence shapes and receiver mapping

| Stage                    | Decoded `output_data` when available                                                                                                                                                                                       |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `corpus`                 | Source snapshot object with `documents`, `complete`, `scope`, and `snapshot_id`; also mapped to the envelope's `corpus` field.                                                                                            |
| `parsing`, `chunking`, `document_embedding`, `indexing` | Recorded build outputs with source and chunk lineage, embedding configuration, and indexed IDs.                                                                                                    |
| `query_embedding`        | Array of vectors, such as `[[0.1, 0.2]]`.                                                                                                                                                                                  |
| `retrieval`, `reranking` | Ordered array of objects with `chunk_id`, `text`, and one-based `rank`, plus `doc_id` and numerical `score` if available. Use `[]` only when the observed stage returned zero results.                                     |
| `selection`              | Candidate and selected IDs with exclusion reasons and filter status.                                                                                                                                                       |
| `context_assembly`       | Actual context string or `{"text":"…","chunk_ids":["c1"]}` in context order.                                                                                                                                               |
| `generation`             | Actual model output string. Optional `input_data` is an object with fields such as `prompt`, `model`, and `system_instruction`. Set `rag.answer.text` on the execution span when the final answer is available separately. |

The receiver uses the authenticated app and tenant as the storage scope. It
groups spans by trace ID, deduplicates by span ID, and assigns each tagged stage
to its nearest execution-span ancestor. Use OTLP timestamps to compute
`duration_ms`. A batch may carry parts of several traces, and the execution
span can arrive before a stage. Allow a bounded assembly window after the
execution span arrives, then emit the observed stages. Spans with missing
parentage or ambiguous duplicate stage tags must stay available for trace
inspection without being converted into diagnostic evidence. Record ambiguity,
invalid evidence, or known assembly gaps in `inspection_errors`. Keep
unsupported contract versions available for inspection without applying the v1
mapping.

Copy the resource name, trace ID, and execution span ID into `otel` using
lowercase hexadecimal IDs. Set `run_id` to `trace_id:execution_span_id` so
multiple executions under one request trace stay distinct. Copy the execution
status, query, answer, and instructions to their envelope fields. Set
`failure_signal.flagged` to true for a failed execution or an explicit quality
flag, and false otherwise. Copy the optional reason into `failure_signal.reason`.
Map each tagged span to `stages[rag.stage]`, copying its status, ID, duration,
and cutoff. Parse the optional JSON attributes and map `error.type` to
`error.type` in the stage record. Discard malformed evidence with an
inspection note and retain the valid stage metadata. Use `not_used` only for
stages explicitly declared bypassed. An absent span is missing evidence.

Validate the normalized record against the schema. Require a nonblank
`query` before passing a flagged record to `DiagnosticEngine.diagnose`.
If it is missing, retain the trace and report insufficient evidence without
invoking the engine. The existing file CLI expects query-bearing records.
Index-build artifacts and corpus snapshots are optional separate evidence.
Leave them out of the basic OTLP integration.

For example, on a completed `rag.query` span set
`rag.failure.flagged=true` and `rag.failure.reason="Empty retrieval"`.
On its retrieval span set `rag.stage="retrieval"`,
`rag.stage.status="completed"`, `rag.stage.k=5`, and
`rag.stage.output_json="[]"` (a string containing an empty JSON array).
With query capture enabled and reranking declared bypassed, the receiver
produces:

```json
{
  "schema_version": "1.0",
  "run_id": "aabbccddeeff00112233445566778899:1122334455667788",
  "otel": {
    "contract_version": "1.0",
    "trace_id": "aabbccddeeff00112233445566778899",
    "execution_span_id": "1122334455667788",
    "service_name": "reference-rag"
  },
  "query": "How are documents ranked?",
  "execution_status": "completed",
  "failure_signal": { "flagged": true, "reason": "Empty retrieval" },
  "stages": {
    "retrieval": {
      "status": "completed",
      "span_id": "2233445566778899",
      "duration_ms": 14,
      "k": 5,
      "output_data": []
    },
    "reranking": { "status": "not_used" }
  }
}
```

## Attribution and evidence limits

The judge evaluates the technical mechanisms in [Stage-based diagnosis](stage-diagnosis.md).
The report names the earliest supported root cause, independently supported
contributors, unresolved mechanism checks, and exact artifact citations.

External producers can include `deep_retrieval` results with `deep_k` to support
`TOP_K_EXCLUSION`. Live adapters can gather a deeper probe. Saved-trace ingestion
uses the supplied evidence. Recorded stage exceptions can support
`UNCLASSIFIED_OPERATIONAL_FAILURE` when their stage is known.

A report is `diagnosed` when a mechanism is supported, `abstained` when no fault
is supported and checks remain unresolved, or `no_failure` when all checks are
clear or inapplicable. `unresolved_issues` and `attribution_complete` show which
checks still need evidence. Confidence is an uncalibrated evidence score.

Full vectors and source observations remain in the original recorded payload.
The judge sees vector dimensions/hashes and bounded source/chunk text views;
shortened views are explicitly incomplete. `corpus_budget_chars` is shared across raw corpus, parsed documents and chunk
text views, including the corpus snapshot carried by a `corpus` stage. Matching
envelope/stage snapshots share one bounded view; distinct snapshots remain distinct
and share the budget. Shortening either representation never leaves a complete
corpus claim in the judge view.

Stage boundaries and nested repeated values use `{"artifact_id": "..."}` references
to citable artifacts. Identical artifact text with identical citation spans is
serialized once; aliases use `text_ref` and preserve their own artifact IDs and
the target's span numbering. The saved evidence retains the text used to resolve
citations, and the original trace remains unchanged. `max_judge_input_chars` caps
the serialized evidence payload actually sent to the judge, after deduplication
and citation span encoding (excluding the system instruction and output schema).
Over-budget requests abstain. Exact citation checks constrain provenance, not
semantic correctness.

Reports preserve the producer run ID, original telemetry, settings/revisions,
input fingerprints, actual judge prompt/schema, model reply and evidence findings.
They append to `runs/diagnoses.jsonl`. Cached replies are keyed by observed data,
settings, model, prompt/schema and code identity. Gemini requests use the shared
client and configurable pacing; no generation call occurs during ingestion.

## Optional direct execution

For interactive diagnosis, the prior connection remains available:

```bash
rag-diagnose "What methods improve retrieval quality?" --report-out runs/report.json --trace-out runs/trace.json
```

This mode deliberately executes the target once through `PipelineAdapter`; it is
separate from ingestion. The default adapter targets this repository's real
`RAGPipeline`. An external adapter can expose `run`, `describe`, `corpus_snapshot`,
optional deeper `retrieve`, and `generation_instructions`, but emitting standard
telemetry requires no adapter. Runtime inputs are queries and captured executions keyed by run ID.

Run verification with:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=backend/src python3 -m pytest
```

Tests exercise real emission, artifact lineage, corpus inspection, independent
consumption, flags, partial writes, duplicate delivery, CLI ingestion and mocked
LLM attribution. They do not establish semantic judge accuracy; assess that against
human-reviewed failures from the intended domain.
