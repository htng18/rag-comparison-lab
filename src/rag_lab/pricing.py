"""Frozen Standard short-context rate cards, in USD per million tokens."""

from decimal import Decimal

EMBEDDING_RATE = "0.02"
TERRA_MODEL = "gpt-6.1-terra"
LUNA_MODEL = "gpt-6-luna"
RATE_SCHEDULE = "standard-short-2026-12-29"
RATES = {
    TERRA_MODEL: {
        "regular_input": "1.00",
        "cache_read": "0.05",
        "write_30m": "1.25",
        "write_12h": "2.50",
        "output": "5.00",
    },
    LUNA_MODEL: {
        "regular_input": "0.10",
        "cache_read": "0.01",
        "write_30m": "0.125",
        "write_12h": "0.25",
        "output": "0.50",
    },
}


def generation_price(model, usage, *, ordinary_input=False):
    """Calculate modeled generation cost from the recorded token classes and rate schedule."""
    rates = RATES.get(model)
    if rates is None or not isinstance(usage, dict):
        return None
    used_in = usage.get("input_tokens")
    used_out = usage.get("output_tokens")
    reads = usage.get("cached_input_tokens")
    writes = usage.get("cache_write_tokens")
    short = usage.get("cache_write_30m_tokens")
    long = usage.get("cache_write_12h_tokens")
    if writes == 0:
        short = 0 if short is None else short
        long = 0 if long is None else long
    if any(
        type(value) is not int or value < 0
        for value in (used_in, used_out, reads, writes, short, long)
    ):
        return None
    regular = used_in - reads - short - long
    if short + long != writes or regular < 0 or used_in > 272_000:
        return None
    quantities = {
        "regular_input": used_in if ordinary_input else regular,
        "cache_read": 0 if ordinary_input else reads,
        "write_30m": 0 if ordinary_input else short,
        "write_12h": 0 if ordinary_input else long,
        "output": used_out,
    }
    return (
        sum(Decimal(rates[key]) * count for key, count in quantities.items())
        / 1_000_000
    )
