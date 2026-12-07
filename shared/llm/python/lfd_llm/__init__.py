"""OpenAI calls for the Learn from Data apps, with usage and cost recorded per call.

See learnfromdata shared/llm/SPEC.md.
"""
from .client import (
    LLM,
    Allowance,
    LimitReached,
    LLMError,
    LLMUnavailable,
    Result,
    SpendLimitReached,
    UserLimitReached,
)
from .pricing import Usage, cost_usd
from .usage import TABLE_NAME, UsageStore, usage_table

__all__ = [
    "LLM",
    "Allowance",
    "LimitReached",
    "LLMError",
    "LLMUnavailable",
    "Result",
    "SpendLimitReached",
    "TABLE_NAME",
    "Usage",
    "UsageStore",
    "UserLimitReached",
    "cost_usd",
    "usage_table",
]
