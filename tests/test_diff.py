import unittest
from pathlib import Path

from computeecon.diff import compute_infra_diff, format_diff_markdown, format_diff_text, parse_infra_file


FIXTURE_8X_H100 = Path(__file__).parent / "fixtures" / "8x-h100-docker-compose.yml"


class TestInfraDiff(unittest.TestCase):
    def test_parse_8x_h100_docker_compose(self) -> None:
        cfg = parse_infra_file(FIXTURE_8X_H100, daily_requests=25000)
        self.assertEqual(cfg.file_kind, "docker-compose")
        self.assertEqual(cfg.gpu_class, "H100")
        self.assertEqual(cfg.gpu_count, 8)
        self.assertEqual(cfg.model_id, "llama-3.3-70b")
        self.assertEqual(cfg.quantization, "fp8")
        self.assertEqual(cfg.peak_concurrency, 16)

    def test_compute_diff_8x_h100_hybrid_savings(self) -> None:
        cfg = parse_infra_file(FIXTURE_8X_H100, daily_requests=25000)

        def fake_mcp(tool_name: str, _args: dict) -> dict:
            if tool_name == "get_market_index":
                return {
                    "last_verified_utc": "2026-12-16T06:33:54Z",
                    "gpu_index": [
                        {"gpu_class": "NVIDIA H100 80GB SXM", "lowest_hourly_usd": 1.95, "lowest_provider": "Vast.ai"}
                    ],
                }
            if tool_name == "optimize_hybrid":
                return {
                    "last_verified_utc": "2026-12-16T06:33:54Z",
                    "hybrid": {
                        "available": True,
                        "baseline_gpu_label": "RunPod — 1x (4x NVIDIA RTX 4090 24GB)",
                        "hybrid_monthly_cost_usd": 1475.0,
                        "explanation": "Hybrid beats pure GPU and pure API.",
                    },
                }
            return {
                "last_verified_utc": "2026-12-16T06:33:54Z",
                "breakeven": {"explanation": "Self-host wins above 18k req/day."},
            }

        res = compute_infra_diff(cfg, mcp_caller=fake_mcp)
        self.assertEqual(res["proposed"]["monthly_usd"], round(8 * 1.95 * 730))
        self.assertEqual(res["recommended"]["mode"], "hybrid")
        self.assertEqual(res["recommended"]["monthly_usd"], 1475)
        self.assertGreater(res["delta"]["monthly_savings_usd"], 9000)
        self.assertIn("https://computeecon.com/?model=llama-3.3-70b", res["lab_url"])

        txt = format_diff_text(res)
        self.assertIn("Proposed:", txt)
        self.assertIn("Recommended:", txt)
        self.assertIn("Delta:", txt)

        md = format_diff_markdown(res)
        self.assertIn("Savings Delta", md)


if __name__ == "__main__":
    unittest.main()
