"""Official zero-dependency Python thin client for the ComputeEcon AI GPU & LLM Economics API."""

from .client import ComputeEconClient, ComputeEconError
from .tools import execute_tool_call, openai_tool_schemas

__all__ = [
    "ComputeEconClient",
    "ComputeEconError",
    "openai_tool_schemas",
    "execute_tool_call",
]
__version__ = "0.1.0"
