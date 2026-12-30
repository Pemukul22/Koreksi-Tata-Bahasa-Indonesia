"""Evaluasi model Seq2Seq pada test set beserta perbandingan baseline (output = input).

Metrik per tugas sesuai README.md:
- koreksi   : GLEU, CER, Exact Match
- sederhana : SARI
- ringkas   : ROUGE-1, ROUGE-2, ROUGE-L

Contoh pemakaian:
    python src/evaluate.py --task koreksi --model_dir models/koreksi
    python src/evaluate.py --task koreksi --baseline_only
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.tasks import TASKS, ensure_prefix, load_seq2seq_components, read_jsonl, strip_prefix, validate_task


def _levenshtein(a: str, b: str) -> int:
    """Jarak edit karakter (fallback jika jiwer belum terpasang)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer(predictions: list[str], references: list[str]) -> float:
    """Hitung Character Error Rate (skala 0-100%, makin kecil makin baik)."""
    try:
        from jiwer import cer

        return float(cer(references, predictions)) * 100.0
    except ImportError:
        total_edits = sum(_levenshtein(ref, pred) for pred, ref in zip(predictions, references))
        total_chars = sum(max(len(ref), 1) for ref in references)
        return (total_edits / max(total_chars, 1)) * 100.0


def compute_gleu(predictions: list[str], references: list[str]) -> float:
    """Hitung corpus GLEU score (skala 0-100, makin besar makin baik)."""
    try:
        from nltk.translate.gleu_score import corpus_gleu

        ref_tokens = [[ref.split()] for ref in references]
        pred_tokens = [pred.split() for pred in predictions]
        return float(corpus_gleu(ref_tokens, pred_tokens)) * 100.0
    except ImportError:
        # Fallback sederhana n-gram overlap 1..4 ala GLEU
        matched, total = 0, 0
        for pred, ref in zip(predictions, references):
            p_toks, r_toks = pred.split(), ref.split()
            for n in range(1, 5):
                p_ng = Counter(tuple(p_toks[i : i + n]) for i in range(max(0, len(p_toks) - n + 1)))
                r_ng = Counter(tuple(r_toks[i : i + n]) for i in range(max(0, len(r_toks) - n + 1)))
                matched += sum((p_ng & r_ng).values())
                total += max(sum(p_ng.values()), sum(r_ng.values()))
        return (matched / max(total, 1)) * 100.0


def compute_exact_match(predictions: list[str], references: list[str]) -> float:
    """Persentase prediksi yang sama persis dengan target (skala 0-100%)."""
    if not references:
        return 0.0
    matches = sum(1 for p, r in zip(predictions, references) if p.strip() == r.strip())
    return (matches / len(references)) * 100.0


def _sari_ngram_f1(source: list[str], pred: list[str], refs: list[list[str]], n: int) -> float:
    """Hitung rata-rata skor F1 add/keep dan precision delete SARI untuk orde n-gram tertentu."""
    def ngrams(toks: list[str]) -> Counter:
        return Counter(tuple(toks[i : i + n]) for i in range(max(0, len(toks) - n + 1)))

    src_ng = ngrams(source)
    pred_ng = ngrams(pred)
    ref_ngs = [ngrams(r) for r in refs]

    # Gabungan n-gram referensi dengan bobot kemunculan (Xu et al. 2016)
    all_ref_keys = set().union(*(r.keys() for r in ref_ngs))
    num_refs = len(refs)

    def ref_weight(ng: tuple[str, ...]) -> float:
        return sum(1 for r in ref_ngs if r[ng] > 0) / num_refs

    # 1. ADD: n-gram baru yang muncul di pred/ref tetapi tidak di source
    pred_add = {ng for ng in pred_ng if src_ng[ng] == 0}
    ref_add = {ng for ng in all_ref_keys if src_ng[ng] == 0}
    add_tp = sum(ref_weight(ng) for ng in pred_add & ref_add)
    add_p = add_tp / len(pred_add) if pred_add else (1.0 if not ref_add else 0.0)
    add_r = add_tp / sum(ref_weight(ng) for ng in ref_add) if ref_add else (1.0 if not pred_add else 0.0)
    add_f1 = (2 * add_p * add_r / (add_p + add_r)) if (add_p + add_r) > 0 else 0.0

    # 2. KEEP: n-gram yang ada di source dan dipertahankan
    src_set = set(src_ng.keys())
    pred_keep = src_set & set(pred_ng.keys())
    ref_keep = src_set & all_ref_keys
    keep_tp = sum(ref_weight(ng) for ng in pred_keep & ref_keep)
    keep_p = keep_tp / len(pred_keep) if pred_keep else (1.0 if not ref_keep else 0.0)
    keep_r = keep_tp / sum(ref_weight(ng) for ng in ref_keep) if ref_keep else (1.0 if not pred_keep else 0.0)
    keep_f1 = (2 * keep_p * keep_r / (keep_p + keep_r)) if (keep_p + keep_r) > 0 else 0.0

    # 3. DELETE: n-gram di source yang dihapus (dinilai berdasarkan precision)
    pred_del = src_set - set(pred_ng.keys())
    ref_del_weights = {ng: 1.0 - ref_weight(ng) for ng in src_set if ref_weight(ng) < 1.0}
    del_tp = sum(ref_del_weights.get(ng, 0.0) for ng in pred_del)
    del_p = del_tp / len(pred_del) if pred_del else (1.0 if not ref_del_weights else 0.0)

    return (add_f1 + keep_f1 + del_p) / 3.0


def compute_sari(sources: list[str], predictions: list[str], references: list[str]) -> float:
    """Hitung skor SARI (skala 0-100, makin besar makin baik)."""
    try:
        import evaluate

        sari_metric = evaluate.load("sari")
        res = sari_metric.compute(
            sources=sources,
            predictions=predictions,
            references=[[r] for r in references],
        )
        return float(res["sari"])
    except Exception:
        scores = []
        for src, pred, ref in zip(sources, predictions, references):
            s_toks, p_toks, r_toks = src.split(), pred.split(), [ref.split()]
            sent_score = sum(_sari_ngram_f1(s_toks, p_toks, r_toks, n) for n in range(1, 5)) / 4.0
            scores.append(sent_score * 100.0)
        return sum(scores) / max(len(scores), 1)


def _rouge_n_f1(pred_tokens: list[str], ref_tokens: list[str], n: int) -> float:
    """F1 overlap n-gram untuk ROUGE-N."""
    if not pred_tokens or not ref_tokens:
        return 0.0
    p_ng = Counter(tuple(pred_tokens[i : i + n]) for i in range(max(0, len(pred_tokens) - n + 1)))
    r_ng = Counter(tuple(ref_tokens[i : i + n]) for i in range(max(0, len(ref_tokens) - n + 1)))
    p_total, r_total = sum(p_ng.values()), sum(r_ng.values())
    if p_total == 0 or r_total == 0:
        return 0.0
    overlap = sum((p_ng & r_ng).values())
    prec = overlap / p_total
    rec = overlap / r_total
    return (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def _rouge_l_f1(pred_tokens: list[str], ref_tokens: list[str]) -> float:
    """F1 berbasis Longest Common Subsequence untuk ROUGE-L."""
    m, n = len(pred_tokens), len(ref_tokens)
    if m == 0 or n == 0:
        return 0.0
    prev = [0] * (n + 1)
    for tok in pred_tokens:
        curr = [0] * (n + 1)
        for j, r_tok in enumerate(ref_tokens, start=1):
            curr[j] = prev[j - 1] + 1 if tok == r_tok else max(prev[j], curr[j - 1])
        prev = curr
    lcs = prev[-1]
    prec, rec = lcs / m, lcs / n
    return (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def compute_rouge(predictions: list[str], references: list[str]) -> dict[str, float]:
    """Hitung ROUGE-1, ROUGE-2, dan ROUGE-L F1 (skala 0-100)."""
    try:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
        totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
        for pred, ref in zip(predictions, references):
            scores = scorer.score(ref, pred)
            for key in totals:
                totals[key] += scores[key].fmeasure * 100.0
        n = max(len(references), 1)
        return {k: v / n for k, v in totals.items()}
    except ImportError:
        try:
            import evaluate

            rouge_metric = evaluate.load("rouge")
            res = rouge_metric.compute(predictions=predictions, references=references)
            return {
                "rouge1": float(res["rouge1"]) * 100.0,
                "rouge2": float(res["rouge2"]) * 100.0,
                "rougeL": float(res["rougeL"]) * 100.0,
            }
        except ImportError:
            import re

            totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
            for pred, ref in zip(predictions, references):
                p_toks = re.findall(r"\w+", pred.lower())
                r_toks = re.findall(r"\w+", ref.lower())
                totals["rouge1"] += _rouge_n_f1(p_toks, r_toks, 1) * 100.0
                totals["rouge2"] += _rouge_n_f1(p_toks, r_toks, 2) * 100.0
                totals["rougeL"] += _rouge_l_f1(p_toks, r_toks) * 100.0
            n = max(len(references), 1)
            return {k: v / n for k, v in totals.items()}


def compute_task_metrics(
    task: str,
    sources: list[str],
    predictions: list[str],
    references: list[str],
) -> dict[str, float]:
    """Hitung seluruh metrik sesuai tugas."""
    if task == "koreksi":
        return {
            "gleu": round(compute_gleu(predictions, references), 2),
            "cer": round(compute_cer(predictions, references), 2),
            "exact_match": round(compute_exact_match(predictions, references), 2),
        }
    if task == "sederhana":
        return {
            "sari": round(compute_sari(sources, predictions, references), 2),
            "exact_match": round(compute_exact_match(predictions, references), 2),
        }
    if task == "ringkas":
        rouge_scores = compute_rouge(predictions, references)
        return {k: round(v, 2) for k, v in rouge_scores.items()}
    raise ValueError(f"Tugas tidak didukung: {task}")


def generate_predictions(
    model_dir: Path,
    inputs: list[str],
    batch_size: int,
    max_input: int,
    max_target: int,
    num_beams: int,
) -> list[str]:
    """Jalankan inferensi batch pada model terlatih."""
    import torch

    if not model_dir.exists():
        raise FileNotFoundError(
            f"Direktori model tidak ditemukan: {model_dir}. "
            f"Jalankan train.py terlebih dahulu atau gunakan --baseline_only."
        )

    tokenizer, model = load_seq2seq_components(model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    predictions: list[str] = []
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            batch_texts = inputs[start : start + batch_size]
            encoded = tokenizer(
                batch_texts,
                max_length=max_input,
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(device)
            generated_ids = model.generate(
                **encoded,
                max_new_tokens=max_target,
                num_beams=num_beams,
            )
            decoded = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            predictions.extend(text.strip() for text in decoded)
    return predictions


def print_comparison(task: str, baseline_metrics: dict[str, float], model_metrics: dict[str, float] | None) -> None:
    """Cetak tabel perbandingan metrik baseline vs model."""
    print(f"\n=== Hasil Evaluasi ({task}) ===")
    if model_metrics is None:
        print(f"{'Metrik':<15} | {'Baseline (output=input)':>24}")
        print("-" * 44)
        for key, val in baseline_metrics.items():
            print(f"{key:<15} | {val:>24.2f}")
        return

    print(f"{'Metrik':<15} | {'Baseline':>12} | {'Model':>12} | {'Selisih':>10}")
    print("-" * 58)
    for key, base_val in baseline_metrics.items():
        mod_val = model_metrics[key]
        diff = mod_val - base_val
        sign = "+" if diff >= 0 else ""
        print(f"{key:<15} | {base_val:>12.2f} | {mod_val:>12.2f} | {sign}{diff:>9.2f}")


def evaluate_task(args: argparse.Namespace) -> dict[str, Any]:
    task = validate_task(args.task)
    defaults = TASKS[task]
    data_dir = args.data_dir or Path("data/processed") / task
    test_file = args.test_file or (data_dir / "test.jsonl")
    model_dir = args.model_dir or Path("models") / task
    max_input = args.max_input or defaults["default_max_input"]
    max_target = args.max_target or defaults["default_max_target"]

    if not test_file.exists():
        raise FileNotFoundError(f"File test tidak ditemukan: {test_file}")

    rows = read_jsonl(test_file)
    if args.max_samples is not None:
        rows = rows[: args.max_samples]
    if not rows:
        raise ValueError(f"Test set kosong: {test_file}")

    prefixed_inputs = [ensure_prefix(str(r["input"]), task) for r in rows]
    sources = [strip_prefix(str(r["input"]), task) for r in rows]
    references = [str(r["target"]).strip() for r in rows]

    # Baseline: output = input (tanpa prefix)
    baseline_preds = sources
    baseline_metrics = compute_task_metrics(task, sources, baseline_preds, references)

    model_preds: list[str] | None = None
    model_metrics: dict[str, float] | None = None
    if not args.baseline_only:
        model_preds = generate_predictions(
            model_dir=model_dir,
            inputs=prefixed_inputs,
            batch_size=args.batch_size,
            max_input=max_input,
            max_target=max_target,
            num_beams=args.num_beams,
        )
        model_metrics = compute_task_metrics(task, sources, model_preds, references)

    print_comparison(task, baseline_metrics, model_metrics)

    samples = []
    for idx in range(min(10, len(rows))):
        item = {
            "input": sources[idx],
            "target": references[idx],
            "baseline": baseline_preds[idx],
        }
        if model_preds is not None:
            item["prediction"] = model_preds[idx]
        samples.append(item)

    print("\n--- Contoh Sampel ---")
    for i, s in enumerate(samples[:5], start=1):
        print(f"[{i}] Input     : {s['input']}")
        print(f"    Target    : {s['target']}")
        if "prediction" in s:
            print(f"    Prediksi  : {s['prediction']}")

    report = {
        "task": task,
        "test_file": str(test_file),
        "num_samples": len(rows),
        "model_dir": None if args.baseline_only else str(model_dir),
        "baseline_metrics": baseline_metrics,
        "model_metrics": model_metrics,
        "samples": samples,
    }

    output_path = args.output
    if output_path is None:
        target_dir = data_dir if args.baseline_only else model_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        filename = "baseline_eval.json" if args.baseline_only else "eval_results.json"
        output_path = target_dir / filename
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nLaporan evaluasi disimpan ke: {output_path}")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluasi model Seq2Seq pada test set.")
    parser.add_argument("--task", required=True, choices=list(TASKS.keys()), help="Nama tugas.")
    parser.add_argument("--model_dir", type=Path, default=None, help="Direktori model (default: models/<task>).")
    parser.add_argument("--data_dir", type=Path, default=None, help="Direktori data (default: data/processed/<task>).")
    parser.add_argument("--test_file", type=Path, default=None, help="Path eksplisit ke test.jsonl.")
    parser.add_argument("--output", type=Path, default=None, help="Path file JSON hasil evaluasi.")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size inferensi (default: 16).")
    parser.add_argument("--max_input", type=int, default=None, help="Panjang token input maksimum.")
    parser.add_argument("--max_target", type=int, default=None, help="Panjang token output maksimum.")
    parser.add_argument("--num_beams", type=int, default=4, help="Jumlah beam untuk beam search (default: 4).")
    parser.add_argument("--max_samples", type=int, default=None, help="Batasi jumlah sampel uji (opsional).")
    parser.add_argument("--baseline_only", action="store_true", help="Hitung metrik baseline saja tanpa memuat model.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate_task(args)


if __name__ == "__main__":
    main()
