"""Unit test untuk alur persiapan data, pembuatan kesalahan sintetis, evaluasi, dan API."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.evaluate import compute_task_metrics, evaluate_task
from src.make_synthetic import make_synthetic_splits, rusak
from src.prepare_data import prepare_data
from src.tasks import ensure_prefix, read_jsonl, strip_prefix, validate_task


class TestTasks(unittest.TestCase):
    def test_prefix_helpers(self) -> None:
        self.assertEqual(validate_task("Koreksi"), "koreksi")
        self.assertEqual(ensure_prefix("saya mau analisa", "koreksi"), "koreksi: saya mau analisa")
        self.assertEqual(ensure_prefix("koreksi: saya mau analisa", "koreksi"), "koreksi: saya mau analisa")
        self.assertEqual(strip_prefix("sederhanakan: kalimat uji.", "sederhana"), "kalimat uji.")
        with self.assertRaises(ValueError):
            validate_task("terjemah")


class TestPrepareAndSynthetic(unittest.TestCase):
    def test_prepare_and_synthetic_koreksi_no_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_txt = tmp_path / "baku.txt"
            lines = [
                f"Saya menganalisis aktivitas sistem pada nomor {i} di kantor."
                for i in range(20)
            ]
            # Tambah duplikat untuk memastikan deduplikasi bekerja
            raw_txt.write_text("\n".join(lines + [lines[0]]), encoding="utf-8")

            out_dir = tmp_path / "processed" / "koreksi"
            counts = prepare_data("koreksi", raw_txt, out_dir, split=(0.8, 0.1, 0.1), seed=42)
            self.assertEqual(counts, {"train": 16, "val": 2, "test": 2})

            # Pastikan tidak ada target yang bocor antar split sebelum maupun sesudah korupsi sintetis
            make_synthetic_splits(out_dir, seed=42, clean_ratio=0.1, variants=1)

            train_targets = {r["target"] for r in read_jsonl(out_dir / "train.jsonl")}
            val_targets = {r["target"] for r in read_jsonl(out_dir / "val.jsonl")}
            test_targets = {r["target"] for r in read_jsonl(out_dir / "test.jsonl")}
            self.assertTrue(train_targets.isdisjoint(val_targets))
            self.assertTrue(train_targets.isdisjoint(test_targets))
            self.assertTrue(val_targets.isdisjoint(test_targets))

            for rec in read_jsonl(out_dir / "train.jsonl"):
                self.assertTrue(rec["input"].startswith("koreksi: "))
                self.assertIn(rec["target"], train_targets)

    def test_prepare_csv_sederhana(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_csv = tmp_path / "sederhana.csv"
            rows = ["source,target"]
            for i in range(10):
                rows.append(f'"Kalimat kompleks nomor {i}.","Kalimat simpel {i}."')
            raw_csv.write_text("\n".join(rows), encoding="utf-8")

            out_dir = tmp_path / "processed" / "sederhana"
            counts = prepare_data("sederhana", raw_csv, out_dir, split=(0.8, 0.1, 0.1), seed=7)
            self.assertEqual(counts, {"train": 8, "val": 1, "test": 1})
            sample = read_jsonl(out_dir / "test.jsonl")[0]
            self.assertTrue(sample["input"].startswith("sederhanakan: "))


class TestEvaluateMetrics(unittest.TestCase):
    def test_metrics_per_task(self) -> None:
        m_kor = compute_task_metrics(
            "koreksi",
            sources=["saya mau analisa"],
            predictions=["Saya mau menganalisis."],
            references=["Saya mau menganalisis."],
        )
        self.assertEqual(m_kor["exact_match"], 100.0)
        self.assertEqual(m_kor["cer"], 0.0)
        self.assertGreater(m_kor["gleu"], 90.0)

        m_sed = compute_task_metrics(
            "sederhana",
            sources=["Pemerintah mengimplementasikan aturan baru tersebut."],
            predictions=["Pemerintah menerapkan aturan baru itu."],
            references=["Pemerintah menerapkan aturan baru itu."],
        )
        self.assertGreater(m_sed["sari"], 80.0)

        m_ring = compute_task_metrics(
            "ringkas",
            sources=["Artikel panjang mengenai cuaca ekstrem di wilayah Indonesia."],
            predictions=["Cuaca ekstrem terjadi di Indonesia."],
            references=["Cuaca ekstrem terjadi di Indonesia."],
        )
        self.assertEqual(m_ring["rouge1"], 100.0)
        self.assertEqual(m_ring["rougeL"], 100.0)

    def test_evaluate_baseline_cli_helper(self) -> None:
        import argparse

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            test_file = tmp_path / "test.jsonl"
            test_file.write_text(
                json.dumps({"input": "koreksi: aktifitas warga", "target": "Aktivitas warga."}) + "\n",
                encoding="utf-8",
            )
            out_json = tmp_path / "baseline.json"
            args = argparse.Namespace(
                task="koreksi",
                model_dir=None,
                data_dir=tmp_path,
                test_file=test_file,
                output=out_json,
                batch_size=8,
                max_input=128,
                max_target=128,
                num_beams=4,
                max_samples=None,
                baseline_only=True,
            )
            report = evaluate_task(args)
            self.assertIsNone(report["model_metrics"])
            self.assertIn("gleu", report["baseline_metrics"])
            self.assertTrue(out_json.is_file())


class TestFastAPIApp(unittest.TestCase):
    def test_endpoints_if_fastapi_installed(self) -> None:
        try:
            from fastapi.testclient import TestClient
            from app import main as app_main
        except ImportError:
            self.skipTest("fastapi belum terpasang di environment ini")

        client = TestClient(app_main.app)

        health_resp = client.get("/api/health")
        self.assertEqual(health_resp.status_code, 200)
        self.assertEqual(health_resp.json(), {"status": "ok"})

        tasks_resp = client.get("/api/tasks")
        self.assertEqual(tasks_resp.status_code, 200)
        task_ids = [t["id"] for t in tasks_resp.json()["tasks"]]
        self.assertEqual(task_ids, ["koreksi", "sederhana", "ringkas"])

        home_resp = client.get("/")
        self.assertEqual(home_resp.status_code, 200)
        self.assertIn("Seq2Seq Bahasa Indonesia", home_resp.text)

        # Mock model_manager.generate untuk memverifikasi kontrak POST /api/generate
        with mock.patch.object(app_main.model_manager, "generate", return_value="Saya mau menganalisis data tersebut."):
            gen_resp = client.post("/api/generate", json={"task": "koreksi", "text": "saya mau analisa data tsb."})
            self.assertEqual(gen_resp.status_code, 200)
            body = gen_resp.json()
            self.assertEqual(body["result"], "Saya mau menganalisis data tersebut.")
            self.assertEqual(body["task"], "koreksi")


if __name__ == "__main__":
    unittest.main()
