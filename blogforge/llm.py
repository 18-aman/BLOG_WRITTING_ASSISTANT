"""LLM setup: two model tiers, the dev cache, and the structured-output helper."""
from __future__ import annotations

import json
import logging
import threading
import time
from typing import Optional

from langchain.chat_models import init_chat_model
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage
from pydantic import ValidationError

from blogforge import config

# Groq raises BadRequestError (HTTP 400) when structured output fails its
# server-side JSON-schema validation. Import it so we can retry.
try:
    from groq import BadRequestError as GroqBadRequestError  # type: ignore
except Exception:  # pragma: no cover - other providers
    GroqBadRequestError = Exception  # type: ignore

# Errors that mean "the model's structured output was malformed": worth a retry.
_RETRYABLE_STRUCTURED_ERRORS = (GroqBadRequestError, OutputParserException, ValidationError, ValueError)

logger = logging.getLogger("blogforge")


def _make_llm(model: str):
    kwargs: dict = {"max_retries": config.LLM_MAX_RETRIES}
    if config.REASONING_EFFORT:
        kwargs["reasoning_effort"] = config.REASONING_EFFORT
    return init_chat_model(model, model_provider=config.LLM_PROVIDER, **kwargs)


class _LazyLLM:
    """Builds the chat model on first use, so importing blogforge (tests, CI,
    the UI's first paint) needs no API key. Behaves like the model itself."""

    def __init__(self, model_setting: str):
        self._setting = model_setting
        self._llm = None
        self._lock = threading.Lock()

    def _get(self):
        if self._llm is None:
            with self._lock:
                if self._llm is None:
                    self._llm = _make_llm(getattr(config, self._setting))
        return self._llm

    def __getattr__(self, name):
        return getattr(self._get(), name)

    def __repr__(self) -> str:
        return f"<lazy {getattr(config, self._setting)}>"


# max_retries: on a 429 (tokens-per-minute limit) the SDK waits out the
# Retry-After and retries instead of crashing the run.
fast_llm = _LazyLLM("FAST_MODEL")    # router, research filter, image planning
smart_llm = _LazyLLM("SMART_MODEL")  # planner, section writers, rewrites

if config.DEV_CACHE:
    from langchain_core.globals import set_llm_cache
    from langchain_community.cache import SQLiteCache

    config.CACHE_DIR.mkdir(exist_ok=True)
    set_llm_cache(SQLiteCache(database_path=str(config.CACHE_DIR / "llm_cache.db")))
    logger.info("DEV_CACHE on: LLM responses are cached in %s", config.CACHE_DIR)


def unwrap_schema_echo(schema, raw):
    """gpt-oss sometimes answers in the *shape of the JSON schema*:
    {"description": "", "properties": {<the real object>}}. Those replies
    still validate, because every field has a default, but they come out empty.
    Detect the wrapper and validate what is inside it instead."""
    content = getattr(raw, "content", None)
    if not isinstance(content, str) or '"properties"' not in content:
        return None
    try:
        data = json.loads(content)
    except ValueError:
        return None
    inner = data.get("properties") if isinstance(data, dict) else None
    if not isinstance(inner, dict) or "properties" in schema.model_fields:
        return None
    try:
        result = schema.model_validate(inner)
    except ValidationError:
        return None
    logger.info("%s: unwrapped a schema-shaped reply", schema.__name__)
    return result


def invoke_structured(
    schema,
    messages,
    *,
    llm=None,
    nudge: Optional[str] = None,
    retries: int = 3,
):
    """
    Call llm.with_structured_output(schema), retrying when the output fails
    schema validation (Groq's server-side 400, or client-side parsing). On retry
    we append a corrective message that includes the actual error, so the model
    can fix the specific problem. (429 rate-limit retries are handled lower down
    by the SDK via max_retries.) Defaults to the fast model.
    """
    runner = (llm or fast_llm).with_structured_output(
        schema, method=config.STRUCTURED_METHOD, include_raw=True
    )
    base_messages = list(messages)
    last_err: Optional[Exception] = None

    for attempt in range(retries):
        msgs = base_messages
        if attempt > 0:
            fix = nudge or f"Your previous output was rejected. Return valid {schema.__name__} JSON."
            msgs = base_messages + [HumanMessage(content=f"{fix}\nError was: {str(last_err)[:400]}")]
        try:
            out = runner.invoke(msgs)
            result = unwrap_schema_echo(schema, out.get("raw")) or out.get("parsed")
            if result is None:  # parsing failed, or the provider returned nothing
                raise out.get("parsing_error") or ValueError("model returned no structured output")
            return result
        except _RETRYABLE_STRUCTURED_ERRORS as e:  # type: ignore
            last_err = e
            logger.warning("%s attempt %d failed: %s", schema.__name__, attempt + 1, str(e)[:200])
            time.sleep(0.5 * (attempt + 1))

    raise last_err if last_err else RuntimeError("structured call failed")
