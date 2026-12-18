"""Offline unit and integration tests for serve, sync-supabase, and train-dpo."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import httpx
from click.testing import CliRunner
from starlette.testclient import TestClient

from hive_ai.cli import cli
from hive_ai.models.registry import load_registry
from hive_ai.models.trainer import build_dpo_training_plan, run_dpo_training
from hive_ai.schemas import ScannedDocument
from hive_ai.server import create_app
from hive_ai.storage.knowledge_base import KnowledgeBase
from hive_ai.storage.supabase_sync import sync_supabase_interactions


class _StubScanner:
    def scan(self, query, sources=("wikipedia", "youtube", "web"), max_per_source=3, extra_urls=None):
        del sources, max_per_source, extra_urls
        return (
            [
                ScannedDocument(
                    url="https://en.wikipedia.org/wiki/Direct_preference_optimization",
                    title="Direct Preference Optimization",
                    source="wikipedia",
                    query=query,
                    content="Direct Preference Optimization aligns language models directly from chosen and rejected pairs without a separate reward model.",
                )
            ],
            [],
        )


class TestSelfLearningEngine(unittest.TestCase):
    def test_server_health_stats_and_chat_with_learned_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "server_kb.db"
            app = create_app(
                db_path=db_path,
                default_tier="cpu",
                default_backend="extractive",
                scanner=_StubScanner(),  # type: ignore[arg-type]
            )
            with TestClient(app) as client:
                health = client.get("/health")
                self.assertEqual(health.status_code, 200)
                self.assertEqual(health.json()["status"], "ok")
                self.assertEqual(health.json()["tier"], "cpu")

                cors = client.options(
                    "/api/chat",
                    headers={
                        "Origin": "https://hive-ai-liard.vercel.app",
                        "Access-Control-Request-Method": "POST",
                    },
                )
                self.assertEqual(cors.status_code, 200)
                self.assertIn("access-control-allow-origin", cors.headers)

                scan_res = client.post("/api/scan", json={"query": "DPO"})
                self.assertEqual(scan_res.status_code, 200)
                self.assertEqual(scan_res.json()["stored_count"], 1)

                stats_res = client.get("/api/stats")
                self.assertEqual(stats_res.status_code, 200)
                self.assertEqual(stats_res.json()["total_documents"], 1)

                chat_res = client.post(
                    "/api/chat",
                    json={
                        "question": "How does DPO align models?",
                        "learned_context": ["DPO optimizes chosen responses over rejected ones using a simple classification loss."],
                    },
                )
                self.assertEqual(chat_res.status_code, 200)
                payload = chat_res.json()
                self.assertIn("[1]", payload["answer"])
                self.assertTrue(payload["citations"])
                self.assertIn("snippet", payload["citations"][0])
                self.assertEqual(payload["citations"][0]["source"], "learned")

    def test_supabase_sync_exports_sft_dpo_and_ingests_kb(self) -> None:
        seen_urls: list[str] = []
        seen_auth: list[str | None] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_urls.append(str(request.url))
            seen_auth.append(request.headers.get("authorization"))
            if request.url.path == "/rest/v1/hive_interactions":
                return httpx.Response(
                    200,
                    json=[
                        {
                            "id": "i1",
                            "question": "What is GitHub?",
                            "answer": "GitHub is a code hosting platform built on Git.",
                            "rating": 1,
                            "corrected_answer": None,
                        },
                        {
                            "id": "i2",
                            "question": "Who is India's current PM?",
                            "answer": "Narasimha Rao, Atal Bihari Vajpayee...",
                            "rating": -1,
                            "corrected_answer": "Narendra Modi is the current Prime Minister of India, serving since 2014.",
                        },
                        {
                            "id": "i3",
                            "question": "Bad question",
                            "answer": "Wrong answer",
                            "rating": -1,
                            "corrected_answer": None,
                        },
                    ],
                )
            if request.url.path == "/rest/v1/hive_learned_knowledge":
                return httpx.Response(
                    200,
                    json=[
                        {
                            "id": "k1",
                            "question": "What is Hive AI?",
                            "answer": "Hive AI is a self-learning multi-source AI assistant.",
                        }
                    ],
                )
            return httpx.Response(404)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path = tmp_path / "sync_kb.db"
            out_dir = tmp_path / "supa_out"
            client = httpx.Client(transport=httpx.MockTransport(handler))

            with KnowledgeBase(db_path) as kb:
                summary = sync_supabase_interactions(
                    supabase_url="https://demo.supabase.co/rest/v1/",
                    supabase_key="sb_publishable_demo_key",
                    output_dir=out_dir,
                    kb=kb,
                    ingest_kb=True,
                    client=client,
                )
                self.assertEqual(summary["interactions_fetched"], 3)
                self.assertEqual(summary["learned_fetched"], 1)
                self.assertEqual(summary["sft_examples"], 3)
                self.assertEqual(summary["dpo_pairs"], 1)
                self.assertEqual(summary["kb_stored"], 1)

                # Ensure accidental /rest/v1 was stripped & sb_publishable_ didn't send Bearer JWT
                self.assertTrue(all("/rest/v1/rest/v1" not in u for u in seen_urls))
                self.assertTrue(all(a is None for a in seen_auth))

                sft_lines = Path(summary["sft_file"]).read_text(encoding="utf-8").strip().splitlines()
                dpo_lines = Path(summary["dpo_file"]).read_text(encoding="utf-8").strip().splitlines()
                self.assertEqual(len(sft_lines), 3)
                self.assertEqual(len(dpo_lines), 1)
                dpo_rec = json.loads(dpo_lines[0])
                self.assertEqual(dpo_rec["prompt"], "Who is India's current PM?")
                self.assertIn("Narendra Modi", dpo_rec["chosen"])
                self.assertIn("Narasimha Rao", dpo_rec["rejected"])
                self.assertTrue(Path(summary["manifest_file"]).is_file())
                self.assertEqual(kb.get_stats()["total_documents"], 1)

    def test_dpo_training_plan_and_dry_run_all_tiers(self) -> None:
        registry = load_registry()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dpo_file = tmp_path / "train_dpo.jsonl"
            dpo_file.write_text(
                json.dumps(
                    {
                        "prompt": "Who is India's PM?",
                        "chosen": "Narendra Modi is the current Prime Minister of India.",
                        "rejected": "Partial list of past prime ministers.",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            for tier_id in ("cpu", "gpu-mid", "gpu-high"):
                tier_spec, model_spec = registry.resolve(tier=tier_id)
                out_dir = tmp_path / f"dpo_{tier_id}"
                plan = build_dpo_training_plan(
                    tier=tier_spec,
                    model=model_spec,
                    dpo_file=dpo_file,
                    output_dir=out_dir,
                    sft_adapter="runs/sft-adapter",
                )
                res = run_dpo_training(plan, dry_run=True)
                self.assertEqual(res["status"], "dry_run")
                saved = json.loads((out_dir / "dpo_training_plan.json").read_text(encoding="utf-8"))
                self.assertEqual(saved["dpo_examples"], 1)
                self.assertLessEqual(saved["learning_rate"], 5e-5)
                self.assertEqual(saved["sft_adapter"], "runs/sft-adapter")

            # Missing required 'rejected' field must fail validation cleanly
            bad_file = tmp_path / "bad_dpo.jsonl"
            bad_file.write_text(json.dumps({"prompt": "hi", "chosen": "hello"}) + "\n", encoding="utf-8")
            tier_spec, model_spec = registry.resolve(tier="cpu")
            with self.assertRaises(ValueError):
                build_dpo_training_plan(
                    tier=tier_spec,
                    model=model_spec,
                    dpo_file=bad_file,
                    output_dir=tmp_path / "bad_out",
                )

    def test_cli_train_dpo_dry_run_and_help(self) -> None:
        runner = CliRunner()
        for cmd in ("serve", "sync-supabase", "train-dpo"):
            res = runner.invoke(cli, [cmd, "--help"])
            self.assertEqual(res.exit_code, 0, msg=res.output)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dpo_file = tmp_path / "dpo.jsonl"
            dpo_file.write_text(
                json.dumps({"prompt": "Q", "chosen": "Good A", "rejected": "Bad A"}) + "\n",
                encoding="utf-8",
            )
            out_dir = tmp_path / "dpo_run"
            res = runner.invoke(
                cli,
                [
                    "train-dpo",
                    "--tier",
                    "gpu-mid",
                    "--dpo-file",
                    str(dpo_file),
                    "--output-dir",
                    str(out_dir),
                    "--dry-run",
                ],
            )
            self.assertEqual(res.exit_code, 0, msg=res.output)
            self.assertTrue((out_dir / "dpo_training_plan.json").is_file())


if __name__ == "__main__":
    unittest.main()
