"""
System-2 Tabular-to-Text Serialization and Contextual LLM Auditing.
"""

from src.system2.auditor import System2Auditor
from src.system2.serializer import (
    serialize_transaction_case,
    DEFAULT_STREAM_BASE_RATE,
    DEFAULT_DECISION_THRESHOLD,
)

__all__ = [
    "System2Auditor",
    "serialize_transaction_case",
    "DEFAULT_STREAM_BASE_RATE",
    "DEFAULT_DECISION_THRESHOLD",
]
