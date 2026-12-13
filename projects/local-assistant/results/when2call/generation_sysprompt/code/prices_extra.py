"""Official Mistral list prices (USD / million tokens) as of 2026-12-02.
Source: https://docs.mistral.ai/inference/pricing
tuple is (input, output, cached_input).
"""
PRICES = {
    "zai-glm-5-4": (1.40, 4.40, 0.14),
    "zai-glm-5-3": (1.40, 4.40, 0.14),
    "zai-glm-5-3-flash": (0.15, 0.50, 0.03),
    "deepseek-v4-1-flash-1017": (0.30, 1.20, 0.007),
}


def patch(E) -> None:
    E.PRICES.update(PRICES)
