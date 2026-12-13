"""Paths and constants for v4 data generation. Never prints secrets."""
from __future__ import annotations

from pathlib import Path

REPO = Path("/workspace/halo-private")
LA = REPO / "projects/local-assistant"
WORK = Path("/workspace/local-assistant-work/v4")
V3_WORK = Path("/workspace/local-assistant-work/v3")
DATA = Path("/workspace/local-assistant-work/data")
V2_MIX = DATA / "sft_mix_v2.jsonl"

ACE_DIR = Path("/workspace/benchmark-research/ACEBench/data_all")
W2C_TEST_DIR = Path("/workspace/benchmark-research/When2Call/data/test")
OOD_PATH = LA / "ood" / "ood_test.jsonl"
BFCL_DIR = Path(
    "/workspace/local-assistant-work/.venv/lib/python3.12/site-packages/bfcl_eval/data"
)

S3_BUCKET = "gpu-workloads-256604024085-us-west-2"
S3_PREFIX = "local-assistant/v4"
AWS_REGION = "us-west-2"

# Open models hosted on Mistral only. Never submit Mistral-native or OpenAI models.
ALLOWED_MODELS = frozenset({
    "zai-glm-5-3-flash",
    "deepseek-v4-1-flash-1017",
    "zai-glm-5-3",  # allowed if needed for quality; much dearer
})
DEFAULT_GLM = "zai-glm-5-3-flash"
DEFAULT_DS = "deepseek-v4-1-flash-1017"
THINKING_MODELS = frozenset({"zai-glm-5-3-flash", "zai-glm-5-3"})

# Official Mistral list prices USD / 1M tokens: (input, output, cached_input)
# Batch is 50% off. Source: docs.mistral.ai + repo prices_extra.py (2026-12-02).
PRICES = {
    "zai-glm-5-3-flash": (0.15, 0.50, 0.03),
    "zai-glm-5-3": (1.40, 4.40, 0.14),
    "deepseek-v4-1-flash-1017": (0.30, 1.20, 0.007),
}
BATCH_DISCOUNT = 0.50
SPEND_CAP_USD = 25.0

# max_tokens: GLM thinks, so leave room; take text parts only.
MAX_TOKENS = {
    "zai-glm-5-3-flash": 4096,
    "zai-glm-5-3": 4096,
    "deepseek-v4-1-flash-1017": 2048,
}

# Kept-row targets from V4_DATA_PLAN.md
TARGET = {
    "v3_filtered": 2200,
    "user_adjust": 2200,
    "user_switch": 1800,
    "error_param": 2200,
    "parallel_clean": 1000,
    "v2_replay": 20244,
}
# Raw slots to generate (oversample)
RAW_SLOTS = {
    "user_adjust": 4000,
    "user_switch": 3200,
}
LANG_MIX = (("en", 0.55), ("zh", 0.25), ("mix", 0.20))
GLM_SHARE = 0.40  # rest DeepSeek Flash

POLL_SEC = 240  # long sleep; no tight polling
SEED = 20261202
EMBED_MODEL = "Qwen/Qwen3-Embedding-8B"
EMBED_PRICE_IN = 0.01  # Nebius, embeddings only, not training text

BASE = "https://api.mistral.ai"


def work(*parts) -> Path:
    p = WORK.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
