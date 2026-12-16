"""ComputeEcon CLI (`computeecon diff <docker-compose.yml|sky.yaml|main.tf>`)."""

from __future__ import annotations

import argparse
import json
import sys

from .diff import compute_infra_diff, format_diff_markdown, format_diff_text, parse_infra_file


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="computeecon",
        description="ComputeEcon CLI — Infracost for AI GPUs & LLM Inference.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    diff_p = sub.add_parser(
        "diff",
        help="Compare proposed GPU config (docker-compose.yml, sky.yaml, .tf) vs. optimal hybrid/API cost.",
    )
    diff_p.add_argument("file", help="Path to docker-compose.yml, sky.yaml, or Terraform .tf file")
    diff_p.add_argument("--model", dest="model_override", default=None, help="Override detected model ID")
    diff_p.add_argument("--daily-requests", type=int, default=25000, help="Expected daily request volume (default: 25000)")
    diff_p.add_argument("--prompt-tokens", type=int, default=2000, help="Average prompt tokens (default: 2000)")
    diff_p.add_argument("--output-tokens", type=int, default=500, help="Average output tokens (default: 500)")
    diff_p.add_argument("--concurrency", type=int, default=12, help="Peak concurrent requests (default: 12)")
    diff_p.add_argument("--peak-ratio", type=float, default=2.5, help="Peak-to-average daytime traffic ratio (default: 2.5)")
    diff_p.add_argument("--format", choices=["text", "markdown", "json"], default="text", help="Output format")

    args = parser.parse_args(argv)
    if args.command == "diff":
        cfg = parse_infra_file(
            args.file,
            daily_requests=args.daily_requests,
            prompt_tokens=args.prompt_tokens,
            output_tokens=args.output_tokens,
            peak_concurrency=args.concurrency,
            peak_to_avg_ratio=args.peak_ratio,
            model_override=args.model_override,
        )
        res = compute_infra_diff(cfg)
        if args.format == "json":
            print(json.dumps(res, indent=2))
        elif args.format == "markdown":
            print(format_diff_markdown(res))
        else:
            print(format_diff_text(res))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
