"""Plug-and-play AI Agent tool schemas & dispatcher (OpenAI Agents, LangChain, CrewAI)."""

from __future__ import annotations

import json
from typing import Any

from .client import ComputeEconClient


def openai_tool_schemas() -> list[dict[str, Any]]:
    """Return OpenAI Function Calling / Agents SDK compatible tool definitions."""
    return [
        {
            "type": "function",
            "function": {
                "name": "computeecon_optimize_deployment",
                "description": (
                    "Deterministically rank cloud GPUs (B300, B200, H200, H100, MI300X, L40S, RTX 5090) "
                    "vs. serverless LLM APIs and solve exact monthly break-even costs."
                ),
                "parameters": {
                    "type": "object",
                    "required": ["model_id", "prompt_tokens", "output_tokens", "daily_requests"],
                    "properties": {
                        "model_id": {"type": "string", "description": "e.g. llama-4-scout, deepseek-v3, qwen3-235b-a22b, gpt-oss-120b"},
                        "prompt_tokens": {"type": "integer"},
                        "output_tokens": {"type": "integer"},
                        "daily_requests": {"type": "integer"},
                        "peak_concurrency": {"type": "integer", "default": 8},
                        "quantization": {"type": "string", "default": "fp8"},
                        "mlops_overhead_monthly_usd": {"type": "number", "default": 0},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "computeecon_calculate_vram",
                "description": "Compute exact GPU VRAM breakdown (weights, GQA/MLA KV-cache, activations, runtime) in GiB.",
                "parameters": {
                    "type": "object",
                    "required": ["model_id"],
                    "properties": {
                        "model_id": {"type": "string"},
                        "quantization": {"type": "string", "default": "fp8"},
                        "seq_len": {"type": "integer", "default": 8192},
                        "concurrency": {"type": "integer", "default": 8},
                        "tp_size": {"type": "integer", "default": 1},
                    },
                },
            },
        },
    ]


def execute_tool_call(
    client: ComputeEconClient,
    tool_name: str,
    arguments: dict[str, Any] | str,
) -> str:
    """Dispatch an AI agent tool call and return formatted JSON text."""
    args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments)
    if tool_name == "computeecon_optimize_deployment":
        result = client.optimize_deployment(**args)
    elif tool_name == "computeecon_calculate_vram":
        result = client.calculate_vram(**args)
    else:
        raise ValueError(f"Unknown ComputeEcon tool: {tool_name}")
    return json.dumps(result, indent=2)
