"""Konfigurasi tugas dan utilitas I/O bersama untuk proyek Seq2Seq Bahasa Indonesia."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable

TASKS: dict[str, dict[str, Any]] = {
    "koreksi": {
        "prefix": "koreksi: ",
        "label": "Koreksi Tata Bahasa & Ejaan",
        "description": "Memperbaiki ejaan tidak baku, singkatan, typo, spasi di-, tanda baca, dan huruf kapital.",
        "default_max_input": 128,
        "default_max_target": 128,
        "metrics": ["GLEU", "CER", "Exact Match"],
    },
    "sederhana": {
        "prefix": "sederhanakan: ",
        "label": "Penyederhanaan Kalimat",
        "description": "Mengubah kalimat kompleks menjadi kalimat yang lebih sederhana dan mudah dipahami.",
        "default_max_input": 128,
        "default_max_target": 128,
        "metrics": ["SARI"],
    },
    "ringkas": {
        "prefix": "ringkas: ",
        "label": "Peringkasan Teks",
        "description": "Meringkas artikel atau paragraf panjang menjadi ringkasan singkat yang padat.",
        "default_max_input": 512,
        "default_max_target": 128,
        "metrics": ["ROUGE-1", "ROUGE-2", "ROUGE-L"],
    },
}


def validate_task(task: str) -> str:
    """Pastikan nama tugas valid dan kembalikan versi ternormalisasi."""
    normalized = task.strip().lower()
    if normalized not in TASKS:
        valid = ", ".join(TASKS.keys())
        raise ValueError(f"Tugas '{task}' tidak dikenali. Pilih salah satu: {valid}")
    return normalized


def get_prefix(task: str) -> str:
    """Ambil prefix input untuk tugas tertentu."""
    return TASKS[validate_task(task)]["prefix"]


def ensure_prefix(text: str, task: str) -> str:
    """Tambahkan prefix tugas jika teks belum diawali prefix tersebut."""
    prefix = get_prefix(task)
    cleaned = text.strip()
    if cleaned.lower().startswith(prefix.lower()):
        return prefix + cleaned[len(prefix) :].lstrip()
    return prefix + cleaned


def strip_prefix(text: str, task: str) -> str:
    """Hapus prefix tugas dari awal teks jika ada."""
    prefix = get_prefix(task)
    cleaned = text.strip()
    if cleaned.lower().startswith(prefix.lower()):
        return cleaned[len(prefix) :].lstrip()
    return cleaned


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Baca file JSONL menjadi list dictionary."""
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                records.append(json.loads(raw))
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSON tidak valid di {path} baris {line_no}: {exc}") from exc
    return records


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> int:
    """Tulis iterable dictionary ke file JSONL dan kembalikan jumlah baris."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count


def load_seq2seq_components(model_name_or_path: str | Path) -> tuple[Any, Any]:
    """Muat tokenizer dan model Seq2Seq dengan kompatibilitas SentencePiece & transformers v5."""
    os.environ.setdefault("USE_HUB_KERNELS", "0")
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    model_ref = str(model_name_or_path)
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_ref)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_ref, use_fast=False)

    model = AutoModelForSeq2SeqLM.from_pretrained(model_ref)
    if hasattr(model, "use_kernels"):
        model.use_kernels = False
    return tokenizer, model
