"""Answer-agnostic LLM-as-a-Judge over the entire observed pipeline trace."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from gemini_client import GeminiInferenceEngine
from rag_diagnostic.judge_logging import log_judge_event
from rag_diagnostic.mechanisms import OUTPUT_SCHEMA, SYSTEM_PROMPT


@dataclass(frozen=True)
class JudgeResponse:
    raw_output: str
    cache_key: str
    response_id: str | None = None
    actual_model: str | None = None
    completion_status: str = "completed"
    request_instructions: str | None = None
    response_schema: dict | None = None


class Judge(Protocol):
    def describe(self) -> dict[str, Any]: ...
    def evaluate_trace(self, payload: dict[str, Any]) -> JudgeResponse: ...


class UnavailableJudge:
    def describe(self):
        return {"provider": "unavailable"}

    def evaluate_trace(self, payload):
        return JudgeResponse("", "unavailable")


def citation_spans(artifact):
    """Split long context into contiguous, verbatim spans whose IDs are array indices."""
    text = artifact["text"]
    if artifact["kind"] != "context" or len(text) <= 600:
        return [text]
    spans = []
    start = 0
    while len(text) - start > 600:
        end = text.rfind(" ", start + 300, start + 600)
        end = end + 1 if end != -1 else start + 600
        spans.append(text[start:end])
        start = end
    spans.append(text[start:])
    return spans


def judge_prompt(payload):
    """Serialize exactly the artifact view delivered to the model."""
    artifacts = {}
    seen_text = {}
    for artifact_id, artifact in payload.get("artifacts", {}).items():
        spans = citation_spans(artifact)
        signature = tuple(spans)
        if signature in seen_text:
            artifacts[artifact_id] = {
                **{key: value for key, value in artifact.items() if key != "text"},
                "text_ref": seen_text[signature],
            }
            continue
        seen_text[signature] = artifact_id
        artifacts[artifact_id] = (
            artifact
            if len(spans) == 1
            else {
                **{key: value for key, value in artifact.items() if key != "text"},
                "spans": spans,
            }
        )
    return json.dumps({**payload, "artifacts": artifacts}, sort_keys=True, allow_nan=False)


class LLMJudge:
    VERSION = 10

    def __init__(
        self, model, cache_path, client=None, max_output_tokens=6000, *,
        min_request_interval_seconds=None,
    ):
        self.model, self.cache_path = model, Path(cache_path)
        self._inference = GeminiInferenceEngine(
            model, client=client, min_request_interval_seconds=min_request_interval_seconds,
        )
        self.max_output_tokens = max_output_tokens
        self.schema, self.instructions = OUTPUT_SCHEMA, SYSTEM_PROMPT

    def describe(self):
        return {
            "provider": "gemini",
            "transport_version": GeminiInferenceEngine.VERSION,
            "model": self.model,
            "temperature": 0.1,
            "prompt_version": self.VERSION,
            "prompt_sha256": hashlib.sha256(self.instructions.encode()).hexdigest(),
            "schema_sha256": hashlib.sha256(
                json.dumps(self.schema, sort_keys=True).encode()
            ).hexdigest(),
            "max_output_tokens": self.max_output_tokens,
        }

    def evaluate_trace(self, payload):
        prompt = judge_prompt(payload)
        key = hashlib.sha256(
            json.dumps([self.describe(), prompt], sort_keys=True).encode()
        ).hexdigest()
        cache = json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}
        source = "cache (no API call)" if key in cache else "Gemini API"
        log_judge_event(
            "INPUT",
            source=source,
            cache_key=key,
            model=self.model,
            system_instruction=self.instructions,
            contents=prompt,
            temperature=0.1,
            max_output_tokens=self.max_output_tokens,
            response_mime_type="application/json",
            response_json_schema=self.schema,
        )
        if key not in cache:
            try:
                response = self._inference.judge_trace_result(
                    prompt=prompt,
                    system_instruction=self.instructions,
                    response_schema=self.schema,
                    max_output_tokens=self.max_output_tokens,
                )
            except Exception as error:
                log_judge_event(
                    "ERROR",
                    model=self.model,
                    cache_key=key,
                    error_type=type(error).__name__,
                    code=getattr(error, "code", None),
                )
                raise
            log_judge_event(
                "OUTPUT",
                source=source,
                cache_key=key,
                raw_output=response.text,
                completion_status=response.completion_status,
                actual_model=response.model_version,
                response_id=response.response_id,
            )
            # Preserve malformed/refused/truncated replies so replay still abstains.
            cache[key] = {
                "raw_output": response.text,
                "response_id": response.response_id,
                "actual_model": response.model_version,
                "completion_status": response.completion_status,
            }
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(cache, sort_keys=True))
        else:
            log_judge_event("OUTPUT", source=source, cache_key=key, **cache[key])
        return JudgeResponse(
            **cache[key],
            cache_key=key,
            request_instructions=self.instructions,
            response_schema=self.schema,
        )


def build_judge(config, *, min_request_interval_seconds=None) -> Judge:
    if config.judge == "unavailable":
        return UnavailableJudge()
    if config.judge != "llm":
        raise ValueError("judge must be llm or unavailable; production attribution uses an LLM")
    return LLMJudge(
        config.judge_model,
        config.judge_cache,
        max_output_tokens=config.judge_max_output_tokens,
        min_request_interval_seconds=min_request_interval_seconds,
    )
