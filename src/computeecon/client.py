"""Zero-dependency HTTP client for ComputeEcon (routes via RapidAPI or direct API key)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

RAPIDAPI_HOST = "computeecon-ai-gpu-llm-economics.p.rapidapi.com"
RAPIDAPI_SIGNUP = "https://rapidapi.com/TLILIMansour/api/computeecon-ai-gpu-llm-economics"


class ComputeEconError(RuntimeError):
    """Raised when the ComputeEcon API returns an error or credentials are missing."""


class ComputeEconClient:
    """Thin client calling the hosted ComputeEcon Edge API via RapidAPI."""

    def __init__(
        self,
        rapidapi_key: str | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        rapidapi_host: str = RAPIDAPI_HOST,
        timeout: float = 20.0,
    ) -> None:
        self.rapidapi_key = (rapidapi_key or os.environ.get("RAPIDAPI_KEY", "")).strip()
        self.api_key = (api_key or os.environ.get("COMPUTE_ECON_API_KEY", "")).strip()
        self.rapidapi_host = rapidapi_host.strip()
        self.timeout = timeout
        if base_url:
            self.base_url = base_url.rstrip("/")
            self._use_rapidapi = False
        else:
            self.base_url = f"https://{self.rapidapi_host}"
            self._use_rapidapi = True

    def _request(self, path: str, method: str = "POST", payload: dict[str, Any] | None = None) -> dict[str, Any]:
        if self._use_rapidapi and not self.rapidapi_key:
            raise ComputeEconError(
                f"Missing RAPIDAPI_KEY. Subscribe free (100 calls/mo) at {RAPIDAPI_SIGNUP} "
                "and pass rapidapi_key=... or set the RAPIDAPI_KEY environment variable."
            )

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "computeecon-python/0.1.0",
        }
        if self._use_rapidapi:
            headers["X-RapidAPI-Key"] = self.rapidapi_key
            headers["X-RapidAPI-Host"] = self.rapidapi_host
        elif self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            hint = f" Check your RAPIDAPI_KEY at {RAPIDAPI_SIGNUP}." if exc.code in (401, 403) else ""
            raise ComputeEconError(f"ComputeEcon API HTTP {exc.code}: {body}{hint}") from exc
        except urllib.error.URLError as exc:
            raise ComputeEconError(f"Unable to reach ComputeEcon API: {exc}") from exc

    def list_models(self) -> dict[str, Any]:
        """List all supported open-weight Dense & MoE LLM architectures."""
        return self._request("/v1/models", method="GET")

    def get_market_index(self) -> dict[str, Any]:
        """Fetch live aggregated AI Compute Price Index (GPU $/hr tiers & blended API $/1M)."""
        return self._request("/v1/market/index", method="GET")

    def calculate_vram(
        self,
        model_id: str,
        *,
        quantization: str = "fp8",
        kv_cache_dtype: str = "fp16",
        seq_len: int = 8192,
        concurrency: int = 8,
        tp_size: int = 1,
    ) -> dict[str, Any]:
        """Calculate deterministic VRAM breakdown (weights, GQA/MLA KV-cache, activations, runtime)."""
        return self._request(
            "/v1/calc/vram",
            method="POST",
            payload={
                "model_id": model_id,
                "quantization": quantization,
                "kv_cache_dtype": kv_cache_dtype,
                "seq_len": seq_len,
                "concurrency": concurrency,
                "tp_size": tp_size,
            },
        )

    def optimize_deployment(
        self,
        model_id: str,
        *,
        prompt_tokens: int = 2000,
        output_tokens: int = 500,
        daily_requests: int = 25000,
        peak_concurrency: int = 8,
        quantization: str = "fp8",
        kv_cache_dtype: str = "fp16",
        cache_hit_rate: float = 0.0,
        target_min_tps_per_user: float = 20.0,
        peak_to_avg_ratio: float = 2.0,
        redundancy_factor: float = 1.0,
        mlops_overhead_monthly_usd: float = 0.0,
        reasoning_token_multiplier: float = 1.0,
        agent_turns: int = 1,
        agent_tool_tokens_per_turn: int = 0,
        enable_prefix_caching: bool = True,
        allow_multi_node: bool = False,
        top: int = 8,
    ) -> dict[str, Any]:
        """Rank cloud GPUs vs. serverless LLM APIs, solve break-even & hybrid split, and compile vLLM/SGLang/Docker configs."""
        return self._request(
            "/v1/optimize/deployment",
            method="POST",
            payload={
                "model_id": model_id,
                "prompt_tokens": prompt_tokens,
                "output_tokens": output_tokens,
                "daily_requests": daily_requests,
                "peak_concurrency": peak_concurrency,
                "quantization": quantization,
                "kv_cache_dtype": kv_cache_dtype,
                "cache_hit_rate": cache_hit_rate,
                "target_min_tps_per_user": target_min_tps_per_user,
                "peak_to_avg_ratio": peak_to_avg_ratio,
                "redundancy_factor": redundancy_factor,
                "mlops_overhead_monthly_usd": mlops_overhead_monthly_usd,
                "reasoning_token_multiplier": reasoning_token_multiplier,
                "agent_turns": agent_turns,
                "agent_tool_tokens_per_turn": agent_tool_tokens_per_turn,
                "enable_prefix_caching": enable_prefix_caching,
                "allow_multi_node": allow_multi_node,
                "top": top,
            },
        )

    def optimize_hybrid(
        self,
        model_id: str,
        *,
        prompt_tokens: int = 2000,
        output_tokens: int = 500,
        daily_requests: int = 25000,
        peak_concurrency: int = 8,
        quantization: str = "fp8",
        kv_cache_dtype: str = "fp16",
        cache_hit_rate: float = 0.0,
        target_min_tps_per_user: float = 20.0,
        peak_to_avg_ratio: float = 2.0,
        redundancy_factor: float = 1.0,
        mlops_overhead_monthly_usd: float = 0.0,
        reasoning_token_multiplier: float = 1.0,
        agent_turns: int = 1,
        agent_tool_tokens_per_turn: int = 0,
        enable_prefix_caching: bool = True,
        allow_multi_node: bool = False,
    ) -> dict[str, Any]:
        """Solve optimal 24/7 baseline GPU + serverless API peak-spike overflow hybrid split."""
        return self._request(
            "/v1/optimize/hybrid",
            method="POST",
            payload={
                "model_id": model_id,
                "prompt_tokens": prompt_tokens,
                "output_tokens": output_tokens,
                "daily_requests": daily_requests,
                "peak_concurrency": peak_concurrency,
                "quantization": quantization,
                "kv_cache_dtype": kv_cache_dtype,
                "cache_hit_rate": cache_hit_rate,
                "target_min_tps_per_user": target_min_tps_per_user,
                "peak_to_avg_ratio": peak_to_avg_ratio,
                "redundancy_factor": redundancy_factor,
                "mlops_overhead_monthly_usd": mlops_overhead_monthly_usd,
                "reasoning_token_multiplier": reasoning_token_multiplier,
                "agent_turns": agent_turns,
                "agent_tool_tokens_per_turn": agent_tool_tokens_per_turn,
                "enable_prefix_caching": enable_prefix_caching,
                "allow_multi_node": allow_multi_node,
            },
        )

    def analyze_breakeven(
        self,
        model_id: str,
        *,
        prompt_tokens: int = 2000,
        output_tokens: int = 500,
        daily_requests: int = 25000,
        peak_concurrency: int = 8,
        quantization: str = "fp8",
        peak_to_avg_ratio: float = 2.0,
        mlops_overhead_monthly_usd: float = 0.0,
        reasoning_token_multiplier: float = 1.0,
        agent_turns: int = 1,
        agent_tool_tokens_per_turn: int = 0,
        enable_prefix_caching: bool = True,
        allow_multi_node: bool = False,
    ) -> dict[str, Any]:
        """Solve closed-form self-host GPU vs. serverless API crossover point."""
        return self._request(
            "/v1/breakeven",
            method="POST",
            payload={
                "model_id": model_id,
                "prompt_tokens": prompt_tokens,
                "output_tokens": output_tokens,
                "daily_requests": daily_requests,
                "peak_concurrency": peak_concurrency,
                "quantization": quantization,
                "peak_to_avg_ratio": peak_to_avg_ratio,
                "mlops_overhead_monthly_usd": mlops_overhead_monthly_usd,
                "reasoning_token_multiplier": reasoning_token_multiplier,
                "agent_turns": agent_turns,
                "agent_tool_tokens_per_turn": agent_tool_tokens_per_turn,
                "enable_prefix_caching": enable_prefix_caching,
                "allow_multi_node": allow_multi_node,
            },
        )
