# computeecon (Official Python SDK, CLI & AI Agent Tools)

[![ComputeEcon Live GPU Price](https://api.computeecon.com/v1/badge?model=llama-3.3-70b&quant=fp8)](https://computeecon.com/models/llama-3.3-70b/)

Zero-dependency Python client for [ComputeEcon](https://computeecon.com): give Python scripts, CI pipelines, and AI agents (OpenAI Agents, LangChain, CrewAI) deterministic GPU VRAM physics (including Blackwell `NVFP4`), Agentic/Reasoning workload modeling, Hybrid Baseline-GPU + API Spike Overflow optimization, 1-click `vLLM`/`SGLang`/`Docker` deployment configs, and live AI Compute Price Index benchmarks.

- **Interactive Web Lab:** https://computeecon.com
- **Live AI Compute Price Index:** https://computeecon.com/index/
- **Get a Free API Key (100 calls/mo free):** https://rapidapi.com/TLILIMansour/api/computeecon-ai-gpu-llm-economics

## Installation

```bash
pip install computeecon
```

## CLI: `computeecon diff` (Infracost for AI GPUs)

Compare any `docker-compose.yml`, SkyPilot `sky.yaml`, or Terraform `.tf` GPU config against ComputeEcon's optimal 24-hour Hybrid GPU + API overflow split — free, keyless via `https://api.computeecon.com/mcp`:

```bash
computeecon diff docker-compose.yml --daily-requests 25000
computeecon diff sky.yaml --format markdown
computeecon diff main.tf --format json
```

## Quick Start

```python
from computeecon import ComputeEconClient

client = ComputeEconClient(rapidapi_key="YOUR_RAPIDAPI_KEY")

# 1) Full deployment matrix + vLLM/SGLang/Docker deploy config
res = client.optimize_deployment(
    model_id="llama-4-scout",
    prompt_tokens=2000,
    output_tokens=500,
    daily_requests=30000,
    peak_concurrency=8,
    quantization="nvfp4",
    agent_turns=4,
    reasoning_token_multiplier=2.0,
    mlops_overhead_monthly_usd=1500,
)
print(res["breakeven"]["explanation"])
print(res["deploy_config"]["vllm_command"])

# 2) Hybrid Baseline GPU + Serverless API Spike Overflow split
hybrid = client.optimize_hybrid(
    model_id="mistral-large-2",
    prompt_tokens=2000,
    output_tokens=500,
    daily_requests=50000,
    peak_to_avg_ratio=3.0,
)
print(hybrid["hybrid"]["explanation"])

# 3) Live AI Compute Price Index
index = client.get_market_index()
print(index["blended_serverless_api_index_per_1m_usd"])
```

## Use With OpenAI Agents / LangChain / CrewAI

```python
from computeecon import ComputeEconClient, openai_tool_schemas, execute_tool_call

client = ComputeEconClient()  # reads RAPIDAPI_KEY from env
tools = openai_tool_schemas()

# Inside your agent tool loop:
# output_json = execute_tool_call(client, tool_call.function.name, tool_call.function.arguments)
```

### LangChain Tool Wrapper (5 Lines)
```python
from langchain_core.tools import tool
from computeecon import ComputeEconClient

client = ComputeEconClient()

@tool
def estimate_llm_infra(model_id: str, daily_requests: int, prompt_tokens: int = 2000, output_tokens: int = 500) -> str:
    """Compare cloud GPU vs. serverless API monthly costs for an open-weight LLM."""
    return client.optimize_deployment(
        model_id=model_id,
        daily_requests=daily_requests,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
    )["breakeven"]["explanation"]
```

## License
MIT
