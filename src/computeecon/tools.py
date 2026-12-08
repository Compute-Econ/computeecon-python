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
                        "quantization": {"type": "string", "default": "fp8", "description": "fp16, fp8, int8, int4, or nvfp4 (Blackwell)"},
                        "mlops_overhead_monthly_usd": {"type": "number", "default": 0},
                        "reasoning_token_multiplier": {"type": "number", "default": 1.0},
                        "agent_turns": {"type": "integer", "default": 1},
                        "enable_prefix_caching": {"type": "boolean", "default": True},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "computeecon_optimize_hybrid",
                "description": (
                    "Solve the optimal 24-hour Hybrid Architecture (24/7 baseline dedicated GPUs + "
                    "serverless API peak-spike overflow) to beat both pure GPU and pure API spend."
                ),
                "parameters": {
                    "type": "object",
                    "required": ["model_id", "prompt_tokens", "output_tokens", "daily_requests"],
                    "properties": {
                        "model_id": {"type": "string"},
                        "prompt_tokens": {"type": "integer"},
                        "output_tokens": {"type": "integer"},
                        "daily_requests": {"type": "integer"},
                        "peak_concurrency": {"type": "integer", "default": 8},
                        "quantization": {"type": "string", "default": "fp8"},
                        "peak_to_avg_ratio": {"type": "number", "default": 2.5},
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
        {
            "type": "function",
            "function": {
                "name": "computeecon_get_market_index",
                "description": "Fetch live AI Compute Price Index benchmarks (median $/GPU-hr across GPU tiers and blended serverless API $/1M tokens).",
                "parameters": {
                    "type": "object",
                    "properties": {},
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
    elif tool_name == "computeecon_optimize_hybrid":
        result = client.optimize_hybrid(**args)
    elif tool_name == "computeecon_calculate_vram":
        result = client.calculate_vram(**args)
    elif tool_name == "computeecon_get_market_index":
        result = client.get_market_index()
    else:
        raise ValueError(f"Unknown ComputeEcon tool: {tool_name}")
    return json.dumps(result, indent=2)
