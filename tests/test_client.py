"""Unit tests for the zero-dependency computeecon Python thin client."""

from __future__ import annotations

import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock
import urllib.request

from computeecon import ComputeEconClient, ComputeEconError, execute_tool_call, openai_tool_schemas


class _MockComputeEconHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.headers.get("Authorization") != "Bearer sk_py_test":
            self.send_response(401)
            self.end_headers()
            self.wfile.write(b'{"error":"unauthorized"}')
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        if self.path == "/v1/market/index":
            self.wfile.write(
                json.dumps({"models_tracked": 18, "blended_serverless_api_index_per_1m_usd": 0.67}).encode("utf-8")
            )
            return
        self.wfile.write(json.dumps({"models": [{"id": "llama-4-scout"}]}).encode("utf-8"))

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        resp = {
            "model_id": body["model_id"],
            "path": self.path,
            "breakeven": {"current_winner": "self_host", "explanation": "Mock verified"},
            "hybrid": {"beats_both_pure": True, "hybrid_monthly_cost_usd": 6446.0},
        }
        self.wfile.write(json.dumps(resp).encode("utf-8"))


class TestComputeEconClient(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = HTTPServer(("127.0.0.1", 0), _MockComputeEconHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_missing_rapidapi_key_guides_user(self) -> None:
        client = ComputeEconClient(rapidapi_key="")
        with self.assertRaises(ComputeEconError) as ctx:
            client.list_models()
        self.assertIn("rapidapi.com", str(ctx.exception))

    def test_client_and_agent_tool_dispatch(self) -> None:
        direct_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with mock.patch("urllib.request.urlopen", side_effect=direct_opener.open):
            client = ComputeEconClient(api_key="sk_py_test", base_url=f"http://127.0.0.1:{self.port}")
            models = client.list_models()
            self.assertEqual(models["models"][0]["id"], "llama-4-scout")

            schemas = openai_tool_schemas()
            self.assertEqual(len(schemas), 4)
            out = json.loads(
                execute_tool_call(
                    client,
                    "computeecon_optimize_deployment",
                    {"model_id": "gpt-oss-120b", "prompt_tokens": 2000, "output_tokens": 500, "daily_requests": 25000},
                )
            )
            self.assertEqual(out["model_id"], "gpt-oss-120b")
            self.assertEqual(out["breakeven"]["current_winner"], "self_host")

            hybrid_out = json.loads(
                execute_tool_call(
                    client,
                    "computeecon_optimize_hybrid",
                    {"model_id": "mistral-large-2", "prompt_tokens": 2000, "output_tokens": 500, "daily_requests": 50000},
                )
            )
            self.assertEqual(hybrid_out["path"], "/v1/optimize/hybrid")
            self.assertTrue(hybrid_out["hybrid"]["beats_both_pure"])

            idx_out = json.loads(execute_tool_call(client, "computeecon_get_market_index", {}))
            self.assertEqual(idx_out["models_tracked"], 18)


if __name__ == "__main__":
    unittest.main()
