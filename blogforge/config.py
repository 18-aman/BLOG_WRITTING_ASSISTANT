"""
Central configuration for BlogForge.

Every value can be overridden from .env, so switching models or providers
never needs a code change. See .env.example for the full list.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# blogforge/config.py -> the project folder is one level up
PROJECT_ROOT = Path(__file__).resolve().parent.parent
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

# How structured (JSON) output is requested. "json_schema" avoids tool-calling
# quirks seen with gpt-oss on Groq (misnamed tools, broken tool-call JSON).
# Other options: "function_calling", "json_mode".
STRUCTURED_METHOD = os.getenv(
    "STRUCTURED_METHOD", "json_schema" if LLM_PROVIDER == "groq" else "function_calling"
)

# How many section writers may run at once. Free tiers have tight
# tokens-per-minute limits: keep 1 there, raise to 3-4 on a paid plan.
MAX_CONCURRENCY = _env_int("MAX_CONCURRENCY", 1)

# ---- Critic loop ----------------------------------------------------------
# A judge scores every section 1-10; sections below the threshold are
# rewritten with the judge's notes, then scored again. 0 rounds = no critic.
CRITIC_MAX_ROUNDS = _env_int("CRITIC_MAX_ROUNDS", 1)
CRITIC_THRESHOLD = _env_int("CRITIC_THRESHOLD", 7)

# ---- Development cache ----------------------------------------------------
# When on, identical LLM and Tavily calls are answered from a local cache
# instead of the API. Saves quota while you iterate on the UI or later
# pipeline stages. Turn it off for real runs (you'd get the same blog again).
DEV_CACHE = _env_bool("DEV_CACHE", False)
CACHE_DIR = PROJECT_ROOT / ".cache"

# ---- Visuals --------------------------------------------------------------
# Diagrams are Mermaid code rendered by these free services (both can be
# self-hosted with Docker if you prefer: yuzutech/kroki, jihchi/mermaid.ink).
KROKI_URL = os.getenv("KROKI_URL", "https://kroki.io").rstrip("/")
MERMAID_INK_URL = os.getenv("MERMAID_INK_URL", "https://mermaid.ink").rstrip("/")
MAX_VISUALS = _env_int("MAX_VISUALS", 3)
# Decorative cover image at the top of the post: "none" or "pollinations".
COVER_IMAGE = os.getenv("COVER_IMAGE", "none").strip().lower()

# ---- Output -------------------------------------------------------------
# Each generated blog gets its own folder: outputs/<slug>-<timestamp>/
#   blog.md
#   images/
OUTPUT_DIR = PROJECT_ROOT / os.getenv("OUTPUT_DIR", "outputs")
BLOG_FILENAME = "blog.md"
# Index of generated blogs and every version of their text (rewrites, restores).
HISTORY_DB = Path(os.getenv("HISTORY_DB", str(OUTPUT_DIR / "history.sqlite")))

# ---- Deployment ----------------------------------------------------------
# Set APP_PASSWORD when the app is reachable by others, so strangers can't
# spend your API quota. Empty = no password (local use).
APP_PASSWORD = os.getenv("APP_PASSWORD", "")

_PROVIDER_KEYS = {"groq": "GROQ_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY",
                  "google_genai": "GOOGLE_API_KEY"}


def missing_keys() -> list:
    """API keys the pipeline needs that are not set."""
    needed = [_PROVIDER_KEYS.get(LLM_PROVIDER, ""), "TAVILY_API_KEY"]
    return [k for k in needed if k and not os.getenv(k)]


# ---- Publishing (optional) ---------------------------------------------
# Posts are created as drafts unless you choose otherwise in the UI.
DEVTO_API_KEY = os.getenv("DEVTO_API_KEY", "")
DEVTO_API_URL = os.getenv("DEVTO_API_URL", "https://dev.to/api").rstrip("/")
HASHNODE_TOKEN = os.getenv("HASHNODE_TOKEN", "")
HASHNODE_PUBLICATION_ID = os.getenv("HASHNODE_PUBLICATION_ID", "")
HASHNODE_API_URL = os.getenv("HASHNODE_API_URL", "https://gql.hashnode.com")
# Charts are local PNGs; set this to where you host the output folder's
# images/ (e.g. a GitHub raw URL) to keep them when publishing. Diagrams
# always work because they are re-linked to mermaid.ink.
PUBLIC_IMAGE_BASE_URL = os.getenv("PUBLIC_IMAGE_BASE_URL", "").rstrip("/")
