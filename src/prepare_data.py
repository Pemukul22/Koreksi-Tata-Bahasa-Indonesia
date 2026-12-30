"""Pembersihan, pemberian prefix, dan pembagian dataset train/val/test.

Contoh pemakaian:
    python src/prepare_data.py --task koreksi --input data/raw/kalimat_baku.txt --split 0.8 0.1 0.1
    python src/prepare_data.py --task sederhana --input data/raw/sederhana.csv --split 0.8 0.1 0.1
    python src/prepare_data.py --task ringkas --input data/raw/liputan6.jsonl --split 0.8 0.1 0.1
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.tasks import TASKS, ensure_prefix, strip_prefix, validate_task, write_jsonl

INPUT_CANDIDATES = ("input", "source", "src", "text", "article", "kalimat", "complex", "original")
TARGET_CANDIDATES = ("target", "tgt", "summary", "ringkasan", "sederhana", "simple", "corrected", "baku")


def clean_text(text: str) -> str:
    """Normalisasi spasi berlebih dan hapus whitespace di ujung."""
    return re.sub(r"\s+", " ", text).strip()


def pick_column(row: dict[str, Any], explicit: str | None, candidates: tuple[str, ...], role: str) -> str:
    """Pilih nama kolom dari explicit override atau kandidat umum."""
    if explicit:
        if explicit not in row:
            raise KeyError(f"Kolom {role} '{explicit}' tidak ditemukan. Kolom tersedia: {list(row.keys())}")
        return explicit
    lower_map = {k.lower(): k for k in row.keys()}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    raise KeyError(
        f"Tidak dapat mendeteksi kolom {role} secara otomatis dari {list(row.keys())}. "
        f"Gunakan --{role}_col untuk menentukannya."
    )


def load_raw_pairs(
    input_path: Path,
    task: str,
    input_col: str | None = None,
    target_col: str | None = None,
) -> list[tuple[str, str]]:
    """Muat pasangan (input, target) bersih dari file .txt, .jsonl, .json, .csv, atau .tsv."""
    suffix = input_path.suffix.lower()
    pairs: list[tuple[str, str]] = []

    if suffix == ".txt":
        if task != "koreksi":
            raise ValueError(
                f"Input .txt satu kalimat per baris hanya didukung untuk tugas 'koreksi'. "
                f"Untuk '{task}', gunakan .jsonl, .json, .csv, atau .tsv berpasangan."
            )
        lines = input_path.read_text(encoding="utf-8").splitlines()
        for line in lines:
            cleaned = clean_text(line)
            if cleaned:
                pairs.append((cleaned, cleaned))
        return pairs

    rows: list[dict[str, Any]] = []
    if suffix == ".jsonl":
        with input_path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                raw = line.strip()
                if not raw:
                    continue
                try:
                    rows.append(json.loads(raw))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Baris JSONL {line_no} tidak valid: {exc}") from exc
    elif suffix == ".json":
        data = json.loads(input_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "data" in data:
            data = data["data"]
        if not isinstance(data, list):
            raise ValueError("File .json harus berupa list objek atau {'data': [...]}.")
        rows = data
    elif suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with input_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f, delimiter=delimiter)
            rows = list(reader)
    else:
        raise ValueError(f"Format file '{suffix}' belum didukung. Gunakan .txt, .jsonl, .json, .csv, atau .tsv.")

    if not rows:
        return []

    in_key = pick_column(rows[0], input_col, INPUT_CANDIDATES, "input")
    tgt_key = pick_column(rows[0], target_col, TARGET_CANDIDATES, "target")

    for row in rows:
        src_val = clean_text(str(row.get(in_key, "") or ""))
        tgt_val = clean_text(str(row.get(tgt_key, "") or ""))
        src_val = strip_prefix(src_val, task)
        if src_val and tgt_val:
            pairs.append((src_val, tgt_val))
    return pairs


def deduplicate_pairs(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Hapus pasangan duplikat dengan mempertahankan urutan awal."""
    seen: set[tuple[str, str]] = set()
    unique: list[tuple[str, str]] = []
    for pair in pairs:
        if pair not in seen:
            seen.add(pair)
            unique.append(pair)
    return unique


def split_dataset(
    pairs: list[tuple[str, str]],
    ratios: tuple[float, float, float],
    seed: int,
) -> dict[str, list[tuple[str, str]]]:
    """Acak dan bagi pasangan data menjadi train, val, dan test."""
    total_ratio = sum(ratios)
    if total_ratio <= 0 or any(r < 0 for r in ratios):
        raise ValueError(f"Rasio split tidak valid: {ratios}")
    r_train, r_val, _ = (r / total_ratio for r in ratios)

    shuffled = list(pairs)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    n = len(shuffled)
    train_end = int(n * r_train)
    val_end = train_end + int(n * r_val)
    return {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }


def prepare_data(
    task: str,
    input_path: Path,
    output_dir: Path,
    split: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
    input_col: str | None = None,
    target_col: str | None = None,
) -> dict[str, int]:
    """Jalankan pembersihan, deduplikasi, split, dan pemberian prefix."""
    task = validate_task(task)
    if not input_path.exists():
        raise FileNotFoundError(f"File input tidak ditemukan: {input_path}")

    pairs = load_raw_pairs(input_path, task=task, input_col=input_col, target_col=target_col)
    pairs = deduplicate_pairs(pairs)
    if not pairs:
        raise ValueError(f"Tidak ada data valid yang dapat dibaca dari {input_path}")

    splits = split_dataset(pairs, ratios=split, seed=seed)
    counts: dict[str, int] = {}
    for split_name, split_pairs in splits.items():
        records = [
            {"input": ensure_prefix(src, task), "target": tgt}
            for src, tgt in split_pairs
        ]
        counts[split_name] = write_jsonl(output_dir / f"{split_name}.jsonl", records)
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Siapkan, bersihkan, beri prefix, dan split dataset Seq2Seq.")
    parser.add_argument("--task", required=True, choices=list(TASKS.keys()), help="Nama tugas seq2seq.")
    parser.add_argument("--input", required=True, type=Path, help="Path file data mentah (.txt/.jsonl/.json/.csv/.tsv).")
    parser.add_argument("--output_dir", type=Path, default=None, help="Direktori output (default: data/processed/<task>).")
    parser.add_argument(
        "--split",
        nargs=3,
        type=float,
        default=[0.8, 0.1, 0.1],
        metavar=("TRAIN", "VAL", "TEST"),
        help="Proporsi split train val test (default: 0.8 0.1 0.1).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed untuk pengacakan.")
    parser.add_argument("--input_col", type=str, default=None, help="Nama kolom input untuk file tabular/JSON.")
    parser.add_argument("--target_col", type=str, default=None, help="Nama kolom target untuk file tabular/JSON.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or Path("data/processed") / args.task
    counts = prepare_data(
        task=args.task,
        input_path=args.input,
        output_dir=output_dir,
        split=(args.split[0], args.split[1], args.split[2]),
        seed=args.seed,
        input_col=args.input_col,
        target_col=args.target_col,
    )
    print(f"Dataset '{args.task}' disimpan ke {output_dir}:")
    for name, count in counts.items():
        print(f"  - {name}: {count} baris")


if __name__ == "__main__":
    main()
