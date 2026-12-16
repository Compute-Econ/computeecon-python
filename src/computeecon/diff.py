"""
Infracost-style AI GPU & Hybrid LLM Cost Diff parser + live ComputeEcon solver.

Parses docker-compose.yml, SkyPilot sky.yaml, and Terraform (.tf) GPU configs,
queries ComputeEcon's live keyless MCP endpoint (https://api.computeecon.com/mcp)
for daily-verified GPU hourly rates and optimal 24h Hybrid GPU + API overflow
splits, and prints proposed vs. recommended monthly spend and savings delta.
"""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MCP_ENDPOINT = "https://api.computeecon.com/mcp"

MODEL_ALIASES: list[tuple[str, str]] = [
    (r"deepseek[-_ ]?v4\.?1[-_ ]?flash", "deepseek-v4.1-flash"),
    (r"deepseek[-_ ]?(v3|r1)", "deepseek-v3"),
    (r"llama[-_ ]?3\.?3[-_ ]?70b", "llama-3.3-70b"),
    (r"llama[-_ ]?3\.?1[-_ ]?405b", "llama-3.1-405b"),
    (r"llama[-_ ]?3\.?1[-_ ]?8b", "llama-3.1-8b"),
    (r"llama[-_ ]?4[-_ ]?scout", "llama-4-scout"),
    (r"llama[-_ ]?4[-_ ]?maverick", "llama-4-maverick"),
    (r"qwen3[-_ ]?235b", "qwen3-235b-a22b"),
    (r"qwen3[-_ ]?32b", "qwen3-32b"),
    (r"qwen3[-_ ]?30b", "qwen3-30b-a3b"),
    (r"mistral[-_ ]?large", "mistral-large-2"),
    (r"mistral[-_ ]?small", "mistral-small-3.1-24b"),
    (r"mixtral[-_ ]?8x22b", "mixtral-8x22b"),
    (r"gemma[-_ ]?3[-_ ]?27b", "gemma-3-27b"),
    (r"gpt[-_ ]?oss[-_ ]?120b", "gpt-oss-120b"),
    (r"inkling[-_ ]?2[-_ ]?mini", "inkling-2-mini"),
]

# Cloud instance type -> (gpu_class, gpu_count)
INSTANCE_GPU_MAP: dict[str, tuple[str, int]] = {
    "p5.48xlarge": ("H100", 8),
    "p5e.48xlarge": ("H200", 8),
    "p4d.24xlarge": ("A100", 8),
    "p4de.24xlarge": ("A100", 8),
    "a3-highgpu-8g": ("H100", 8),
    "a3-megagpu-8g": ("H100", 8),
    "a3-ultragpu-8g": ("H200", 8),
    "g6e.48xlarge": ("L40S", 8),
    "g6e.12xlarge": ("L40S", 4),
    "g6e.xlarge": ("L40S", 1),
}

# Fallback hourly floor per GPU class (used only if live market index omits a class)
FALLBACK_HOURLY_USD: dict[str, float] = {
    "B300": 4.99,
    "B200": 4.49,
    "H200": 2.99,
    "H100": 1.99,
    "MI300X": 2.39,
    "A100": 1.39,
    "L40S": 0.79,
    "RTX 5090": 0.69,
    "RTX 4090": 0.34,
}


@dataclass
class ParsedInfraConfig:
    file_path: str
    file_kind: str
    gpu_class: str
    gpu_count: int
    model_id: str
    quantization: str
    daily_requests: int
    prompt_tokens: int
    output_tokens: int
    peak_concurrency: int
    peak_to_avg_ratio: float


def _detect_model_id(text: str, default: str = "llama-3.3-70b") -> str:
    for pattern, model_id in MODEL_ALIASES:
        if re.search(pattern, text, re.IGNORECASE):
            return model_id
    return default


def _detect_quant(text: str, default: str = "fp8") -> str:
    m = re.search(r"--quantization[=\s]+([A-Za-z0-9_-]+)", text, re.IGNORECASE)
    if m:
        q = m.group(1).lower()
        if "fp4" in q:
            return "nvfp4"
        if "fp8" in q:
            return "fp8"
        if "awq" in q or "gptq" in q or "marlin" in q:
            return "int4_awq"
        if "gguf" in q:
            return "q4_k_m"
        if "int8" in q or "bitsandbytes" in q:
            return "int8"
    if re.search(r"--dtype[=\s]+(bfloat16|bf16|float16|fp16)", text, re.IGNORECASE):
        return "bf16"
    return default


def _detect_gpu_class(text: str) -> str:
    for cls in ("B300", "B200", "H200", "H100", "MI300X", "A100", "L40S", "RTX 5090", "RTX 4090"):
        if re.search(re.escape(cls).replace(r"\ ", r"[-_ ]?"), text, re.IGNORECASE):
            return cls
    return "H100"


def parse_infra_file(
    file_path: str | Path,
    *,
    daily_requests: int = 25000,
    prompt_tokens: int = 2000,
    output_tokens: int = 500,
    peak_concurrency: int = 12,
    peak_to_avg_ratio: float = 2.5,
    model_override: str | None = None,
) -> ParsedInfraConfig:
    path = Path(file_path)
    text = path.read_text(encoding="utf-8")
    name_lower = path.name.lower()

    if name_lower.endswith(".tf"):
        file_kind = "terraform"
    elif "sky" in name_lower or re.search(r"^\s*accelerators\s*:", text, re.MULTILINE):
        file_kind = "skypilot"
    else:
        file_kind = "docker-compose"

    gpu_class = _detect_gpu_class(text)
    gpu_count = 0

    # 1. SkyPilot: accelerators: H100:8 or H100-80GB:8
    sky_m = re.search(r"accelerators\s*:\s*['\"]?([A-Za-z0-9_-]+)\s*:\s*(\d+)", text, re.IGNORECASE)
    if sky_m:
        gpu_class = _detect_gpu_class(sky_m.group(1))
        gpu_count = int(sky_m.group(2))

    # 2. Terraform instance_type / machine_type
    if gpu_count == 0:
        inst_m = re.search(r'(?:instance_type|machine_type)\s*=\s*"([^"]+)"', text, re.IGNORECASE)
        if inst_m and inst_m.group(1).lower() in INSTANCE_GPU_MAP:
            gpu_class, gpu_count = INSTANCE_GPU_MAP[inst_m.group(1).lower()]

    # 3. Docker Compose deploy.resources.reservations.devices count: N
    if gpu_count == 0:
        cnt_m = re.search(r"^\s*count\s*:\s*(\d+)\b", text, re.MULTILINE)
        if cnt_m:
            gpu_count = int(cnt_m.group(1))

    # 4. --tensor-parallel-size N fallback
    if gpu_count == 0:
        tp_m = re.search(r"(?:--tensor-parallel-size|-tp)[=\s]+(\d+)", text, re.IGNORECASE)
        if tp_m:
            gpu_count = int(tp_m.group(1))

    if gpu_count <= 0:
        gpu_count = 1

    model_id = model_override or _detect_model_id(text)
    quantization = _detect_quant(text)

    seqs_m = re.search(r"--max-num-seqs[=\s]+(\d+)", text, re.IGNORECASE)
    if seqs_m:
        peak_concurrency = max(1, min(256, int(seqs_m.group(1))))

    return ParsedInfraConfig(
        file_path=str(path),
        file_kind=file_kind,
        gpu_class=gpu_class,
        gpu_count=gpu_count,
        model_id=model_id,
        quantization=quantization,
        daily_requests=daily_requests,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        peak_concurrency=peak_concurrency,
        peak_to_avg_ratio=peak_to_avg_ratio,
    )


def _mcp_call(tool_name: str, arguments: dict[str, Any], endpoint: str = MCP_ENDPOINT, timeout: int = 20) -> dict[str, Any]:
    payload = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={"Content-Type": "application/json", "User-Agent": "computeecon-cli/0.2.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    if "error" in raw:
        raise RuntimeError(f"ComputeEcon MCP error: {raw['error']}")
    text = raw["result"]["content"][0]["text"]
    idx = text.rfind("\n\nVerdict:")
    body = text[:idx] if idx >= 0 else text
    return json.loads(body)


def _format_plain_gpu(raw_label: str, provider: str = "") -> str:
    s = raw_label.strip()
    prov = provider.strip()
    m_pref = re.match(r"^([A-Za-z0-9.\s]+?)\s+[—-]\s+(.+)$", s)
    if m_pref:
        if not prov:
            prov = m_pref.group(1).strip()
        s = m_pref.group(2).strip()
    s = re.sub(r"\s*\(Verified\)", "", s, flags=re.IGNORECASE).strip()
    m_nested = re.match(r"^(\d+)\s*[x×]\s*\(\s*(\d+)\s*[x×]\s*(.+?)\s*\)$", s, flags=re.IGNORECASE)
    if m_nested:
        total = int(m_nested.group(1)) * int(m_nested.group(2))
        s = f"{total}x {m_nested.group(3).strip()}"
    return f"{s} on {prov}" if prov else s


def _lookup_gpu_hourly(market_index: dict[str, Any], gpu_class: str) -> tuple[float, str]:
    target = gpu_class.lower().replace(" ", "")
    for row in market_index.get("gpu_index", []):
        cls = str(row.get("gpu_class", "")).lower().replace(" ", "")
        if target in cls or cls in target:
            price = float(row.get("lowest_hourly_usd") or row.get("avg_hourly_usd") or 0)
            provider = str(row.get("lowest_provider", "Market"))
            if price > 0:
                return price, provider
    return FALLBACK_HOURLY_USD.get(gpu_class, 2.50), "Market"


def compute_infra_diff(
    cfg: ParsedInfraConfig,
    *,
    endpoint: str = MCP_ENDPOINT,
    mcp_caller: Any | None = None,
) -> dict[str, Any]:
    caller = mcp_caller or (lambda name, args: _mcp_call(name, args, endpoint=endpoint))
    market = caller("get_market_index", {})
    hybrid_res = caller(
        "optimize_hybrid",
        {
            "model_id": cfg.model_id,
            "prompt_tokens": cfg.prompt_tokens,
            "output_tokens": cfg.output_tokens,
            "daily_requests": cfg.daily_requests,
            "peak_concurrency": cfg.peak_concurrency,
            "quantization": cfg.quantization,
            "peak_to_avg_ratio": cfg.peak_to_avg_ratio,
        },
    )
    deploy_res = caller(
        "optimize_deployment",
        {
            "model_id": cfg.model_id,
            "prompt_tokens": cfg.prompt_tokens,
            "output_tokens": cfg.output_tokens,
            "daily_requests": cfg.daily_requests,
            "peak_concurrency": cfg.peak_concurrency,
            "quantization": cfg.quantization,
            "peak_to_avg_ratio": cfg.peak_to_avg_ratio,
            "top_n": 3,
        },
    )

    verified_utc = str(deploy_res.get("last_verified_utc") or market.get("last_verified_utc") or "")
    verified_date = verified_utc[:10]

    hourly_per_gpu, floor_provider = _lookup_gpu_hourly(market, cfg.gpu_class)
    proposed_hourly = round(cfg.gpu_count * hourly_per_gpu, 2)
    proposed_monthly = round(proposed_hourly * 730)

    hybrid = hybrid_res.get("hybrid") or {}
    breakeven = deploy_res.get("breakeven") or {}

    if hybrid.get("available"):
        rec_mode = "hybrid"
        plain_base = _format_plain_gpu(
            str(hybrid.get("baseline_gpu_label", "Hybrid Baseline GPU")),
            str(hybrid.get("baseline_gpu_provider", "")),
        )
        rec_label = f"{plain_base} + Serverless API overflow"
        rec_monthly = round(float(hybrid["hybrid_monthly_cost_usd"]))
        rec_explanation = str(hybrid.get("explanation", ""))
    elif breakeven.get("best_serverless_api"):
        rec_mode = "serverless_api"
        rec_label = f"Serverless API ({breakeven['best_serverless_api']['provider']})"
        rec_monthly = round(float(breakeven["best_serverless_api"]["monthly_cost_usd"]))
        rec_explanation = str(breakeven.get("explanation", ""))
    elif breakeven.get("best_self_host"):
        rec_mode = "self_host"
        rec_label = str(breakeven["best_self_host"]["label"])
        rec_monthly = round(float(breakeven["best_self_host"]["monthly_cost_usd"]))
        rec_explanation = str(breakeven.get("explanation", ""))
    else:
        rec_mode = "unavailable"
        rec_label = "No feasible lower-cost option found"
        rec_monthly = proposed_monthly
        rec_explanation = ""

    delta_monthly = proposed_monthly - rec_monthly
    delta_pct = round((delta_monthly / proposed_monthly) * 100, 1) if proposed_monthly > 0 else 0.0
    delta_annual = delta_monthly * 12

    lab_url = (
        f"https://computeecon.com/?model={cfg.model_id}&quant={cfg.quantization}"
        f"&req={cfg.daily_requests}&in={cfg.prompt_tokens}&out={cfg.output_tokens}"
        f"&conc={cfg.peak_concurrency}&utm_source=computeecon-diff"
    )

    return {
        "verified_date": verified_date,
        "file_path": cfg.file_path,
        "file_kind": cfg.file_kind,
        "model_id": cfg.model_id,
        "quantization": cfg.quantization,
        "daily_requests": cfg.daily_requests,
        "proposed": {
            "gpu_class": cfg.gpu_class,
            "gpu_count": cfg.gpu_count,
            "hourly_per_gpu_usd": hourly_per_gpu,
            "hourly_total_usd": proposed_hourly,
            "monthly_usd": proposed_monthly,
            "price_reference_provider": floor_provider,
            "label": f"{cfg.gpu_count}x {cfg.gpu_class} ({floor_provider} floor ${hourly_per_gpu:.2f}/hr/GPU)",
        },
        "recommended": {
            "mode": rec_mode,
            "label": rec_label,
            "monthly_usd": rec_monthly,
            "explanation": rec_explanation,
        },
        "delta": {
            "monthly_savings_usd": delta_monthly,
            "annual_savings_usd": delta_annual,
            "savings_pct": delta_pct,
        },
        "lab_url": lab_url,
    }


def format_diff_text(res: dict[str, Any]) -> str:
    p = res["proposed"]
    r = res["recommended"]
    d = res["delta"]
    sign = "-" if d["monthly_savings_usd"] >= 0 else "+"
    abs_mo = abs(d["monthly_savings_usd"])
    abs_yr = abs(d["annual_savings_usd"])
    lines = [
        f"ComputeEcon AI GPU Cost Diff ({res['file_kind']}: {res['file_path']})",
        f"Model: {res['model_id']} ({res['quantization'].upper()}) | Workload: {res['daily_requests']:,} req/day | Prices verified: {res['verified_date']}",
        "-" * 78,
        f"Proposed:    {p['label']} -> ${p['monthly_usd']:,}/mo (${p['hourly_total_usd']:.2f}/hr)",
        f"Recommended: {r['label']} -> ${r['monthly_usd']:,}/mo",
        f"Delta:       {sign}${abs_mo:,}/mo ({sign}{abs(d['savings_pct']):.1f}%, {sign}${abs_yr:,}/yr)",
        "-" * 78,
        f"Inspect live math & sliders: {res['lab_url']}",
    ]
    return "\n".join(lines)


def format_diff_markdown(res: dict[str, Any]) -> str:
    p = res["proposed"]
    r = res["recommended"]
    d = res["delta"]
    sign = "-" if d["monthly_savings_usd"] >= 0 else "+"
    return "\n".join(
        [
            f"### ComputeEcon AI GPU Cost Diff (`{res['model_id']}` · prices verified `{res['verified_date']}`)",
            "",
            "| Config | Hardware / Strategy | Monthly Cost |",
            "| :--- | :--- | ---: |",
            f"| **Proposed** (`{Path(res['file_path']).name}`) | {p['label']} | **${p['monthly_usd']:,}/mo** |",
            f"| **Recommended ({r['mode']})** | {r['label']} | **${r['monthly_usd']:,}/mo** |",
            f"| **Savings Delta** | {res['daily_requests']:,} req/day ({res['quantization'].upper()}) | **{sign}${abs(d['monthly_savings_usd']):,}/mo ({sign}{abs(d['savings_pct']):.1f}%, {sign}${abs(d['annual_savings_usd']):,}/yr)** |",
            "",
            f"[Inspect & tune this exact diff on ComputeEcon →]({res['lab_url']})",
        ]
    )
