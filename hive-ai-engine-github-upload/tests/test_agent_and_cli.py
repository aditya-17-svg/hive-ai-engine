"""End-to-end tests for ResearchAgent, 3-tier dry-run trainer, and Click CLI."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from click.testing import CliRunner

from hive_ai.agent.research_agent import ResearchAgent
from hive_ai.cli import cli
from hive_ai.models.registry import load_registry
from hive_ai.models.trainer import build_training_plan, run_finetuning
from hive_ai.schemas import ScannedDocument
from hive_ai.storage.dataset_builder import export_finetune_dataset
from hive_ai.storage.knowledge_base import KnowledgeBase


class _StubScanner:
    def scan(self, query, sources=("wikipedia", "youtube", "web"), max_per_source=3, extra_urls=None):
        del sources, max_per_source, extra_urls
        return (
            [
                ScannedDocument(
                    url="https://en.wikipedia.org/wiki/Transformer_(deep_learning_architecture)",
                    title="Transformer (deep learning)",
                    source="wikipedia",
                    query=query,
                    content=(
                        "Transformers rely on self-attention mechanisms rather than recurrence. "
                        "Multi-head self-attention allows the model to weigh relationships across all tokens in parallel. "
                        "Positional encodings inject token order information."
                    ),
                ),
                ScannedDocument(
                    url="https://www.youtube.com/watch?v=demo123",
                    title="Self-Attention Explained",
                    source="youtube",
                    query=query,
                    content=(
                        "Video Title: Self-Attention Explained\n\n"
                        "Transcript:\nQueries, keys, and values compute scaled dot-product attention scores."
                    ),
                ),
            ],
            [],
        )


class TestAgentTrainerAndCli(unittest.TestCase):
    def test_research_agent_ingest_and_ask_across_tiers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "kb.db"
            with KnowledgeBase(db_path) as kb:
                agent = ResearchAgent(kb=kb, scanner=_StubScanner())  # type: ignore[arg-type]
                summary = agent.ingest_topic("transformers")
                self.assertEqual(summary.stored_count, 2)

                res_cpu = agent.ask(
                    "How does self-attention work in transformers?",
                    tier="cpu",
                    backend="extractive",
                )
                self.assertEqual(res_cpu.tier_used, "cpu")
                self.assertEqual(res_cpu.model_used, "qwen2.5-0.5b")
                self.assertIn("[1]", res_cpu.answer)
                self.assertGreaterEqual(len(res_cpu.citations), 1)

                res_high = agent.ask(
                    "How does self-attention work in transformers?",
                    tier="gpu-high",
                    model_id="qwen2.5-14b",
                    backend="extractive",
                )
                self.assertEqual(res_high.tier_used, "gpu-high")
                self.assertEqual(res_high.model_used, "qwen2.5-14b")

    def test_training_plan_dry_run_all_three_tiers(self) -> None:
        registry = load_registry()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            train_jsonl = tmp_path / "train.jsonl"
            train_jsonl.write_text(
                json.dumps(
                    {
                        "messages": [
                            {"role": "system", "content": "sys"},
                            {"role": "user", "content": "hi"},
                            {"role": "assistant", "content": "hello [1]"},
                        ]
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            expected = {
                "cpu": (False, 8, 512),
                "gpu-mid": (True, 16, 1024),
                "gpu-high": (True, 32, 2048),
            }
            for tier_id, (want_4bit, want_r, want_seq) in expected.items():
                tier_spec, model_spec = registry.resolve(tier=tier_id)
                out_dir = tmp_path / f"run_{tier_id}"
                plan = build_training_plan(
                    tier=tier_spec,
                    model=model_spec,
                    train_file=train_jsonl,
                    val_file=None,
                    output_dir=out_dir,
                )
                res = run_finetuning(plan, dry_run=True)
                self.assertEqual(res["status"], "dry_run")
                saved = json.loads((out_dir / "training_plan.json").read_text(encoding="utf-8"))
                self.assertEqual(saved["load_in_4bit"], want_4bit)
                self.assertEqual(saved["lora_r"], want_r)
                self.assertEqual(saved["max_seq_length"], want_seq)

    def test_cli_commands_smoke(self) -> None:
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path = tmp_path / "cli_kb.db"
            with KnowledgeBase(db_path) as kb:
                kb.upsert_documents(
                    [
                        ScannedDocument(
                            url="https://en.wikipedia.org/wiki/LoRA",
                            title="Low-Rank Adaptation",
                            source="wikipedia",
                            content="Low-Rank Adaptation (LoRA) freezes pretrained weights and injects trainable rank-decomposition matrices into transformer layers."
                            * 2,
                        )
                    ]
                )

            for args in (["doctor"], ["tiers"], ["kb-stats", "--db", str(db_path)]):
                res = runner.invoke(cli, args)
                self.assertEqual(res.exit_code, 0, msg=res.output)

            ask_res = runner.invoke(
                cli,
                ["ask", "What is LoRA?", "--tier", "cpu", "--backend", "extractive", "--db", str(db_path)],
            )
            self.assertEqual(ask_res.exit_code, 0, msg=ask_res.output)
            self.assertIn("Low-Rank Adaptation", ask_res.output)

            ds_dir = tmp_path / "ds"
            exp_res = runner.invoke(
                cli,
                ["export-dataset", "--format", "messages", "--out", str(ds_dir), "--db", str(db_path)],
            )
            self.assertEqual(exp_res.exit_code, 0, msg=exp_res.output)

            run_dir = tmp_path / "run_mid"
            train_res = runner.invoke(
                cli,
                [
                    "train",
                    "--tier",
                    "gpu-mid",
                    "--train-file",
                    str(ds_dir / "train.jsonl"),
                    "--output-dir",
                    str(run_dir),
                    "--dry-run",
                ],
            )
            self.assertEqual(train_res.exit_code, 0, msg=train_res.output)
            self.assertTrue((run_dir / "training_plan.json").is_file())


if __name__ == "__main__":
    unittest.main()
