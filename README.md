# computeecon (Official Python SDK & AI Agent Tools)

Zero-dependency Python client for [ComputeEcon](https://computeecon.com) — give Python scripts, CI pipelines, and AI agents (OpenAI Agents, LangChain, CrewAI) deterministic GPU VRAM physics and Self-Host vs. Serverless LLM API break-even math.

- **Interactive Web Lab:** https://computeecon.com
- **Get a Free API Key (100 calls/mo free):** https://rapidapi.com/TLILIMansour/api/computeecon-ai-gpu-llm-economics

## Quick Start

```python
from computeecon import ComputeEconClient

client = ComputeEconClient(rapidapi_key="YOUR_RAPIDAPI_KEY")

res = client.optimize_deployment(
    model_id="llama-4-scout",
    prompt_tokens=2000,
    output_tokens=500,
    daily_requests=30000,
    peak_concurrency=8,
    mlops_overhead_monthly_usd=1500,
)
print(res["breakeven"]["explanation"])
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
