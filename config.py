"""
Central configuration for BlogForge.

Every value can be overridden from .env, so switching models or providers
never needs a code change. See .env.example for the full list.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


# ---- LLM provider -------------------------------------------------------
# Any provider supported by LangChain's init_chat_model works here
# (groq, anthropic, openai, google_genai, ...). Install its langchain-* package
# and set the matching API key in .env.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")

# Two tiers:
#   FAST  -> router, research filter, image planning (short structured calls)
#   SMART -> planner and section writers (quality matters most here)
FAST_MODEL = os.getenv("FAST_MODEL", "openai/gpt-oss-20b")
SMART_MODEL = os.getenv("SMART_MODEL", "openai/gpt-oss-120b")

# gpt-oss models are reasoning models; "low" keeps latency and tokens down.
# Set to empty in .env for providers/models that don't accept this option.
REASONING_EFFORT = os.getenv("REASONING_EFFORT", "low")

LLM_MAX_RETRIES = _env_int("LLM_MAX_RETRIES", 6)

# How many section writers may run at once. Free tiers have tight
# tokens-per-minute limits: keep 1 there, raise to 3-4 on a paid plan.
MAX_CONCURRENCY = _env_int("MAX_CONCURRENCY", 1)

# ---- Development cache ----------------------------------------------------
# When on, identical LLM and Tavily calls are answered from a local cache
# instead of the API. Saves quota while you iterate on the UI or later
# pipeline stages. Turn it off for real runs (you'd get the same blog again).
DEV_CACHE = _env_bool("DEV_CACHE", False)
CACHE_DIR = PROJECT_ROOT / ".cache"

# ---- Output -------------------------------------------------------------
# Each generated blog gets its own folder: outputs/<slug>-<timestamp>/
#   blog.md
#   images/
OUTPUT_DIR = PROJECT_ROOT / os.getenv("OUTPUT_DIR", "outputs")
BLOG_FILENAME = "blog.md"
