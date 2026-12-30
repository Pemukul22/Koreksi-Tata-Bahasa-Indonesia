"""API FastAPI untuk aplikasi Seq2Seq Bahasa Indonesia (koreksi, sederhana, ringkas).

Jalankan dari direktori proyek:
    uvicorn app.main:app --reload --port 8000
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.tasks import TASKS, ensure_prefix, load_seq2seq_components, validate_task

STATIC_DIR = Path(__file__).resolve().parent / "static"


def get_models_dir() -> Path:
    """Direktori penyimpanan model terlatih (dapat di-override via SEQ2SEQ_MODELS_DIR)."""
    return Path(os.environ.get("SEQ2SEQ_MODELS_DIR", ROOT_DIR / "models"))


def is_model_ready(task: str) -> bool:
    """Cek apakah direktori model untuk tugas tertentu sudah berisi file model HuggingFace."""
    model_dir = get_models_dir() / task
    return (model_dir / "config.json").is_file()


class GenerateRequest(BaseModel):
    task: Literal["koreksi", "sederhana", "ringkas"] = Field(
        default="koreksi",
        description="Jenis tugas seq2seq: koreksi, sederhana, atau ringkas.",
    )
    text: str = Field(
        ...,
        min_length=1,
        description="Teks input yang akan diproses.",
    )
    num_beams: int = Field(
        default=4,
        ge=1,
        le=8,
        description="Jumlah beam untuk beam search decoding.",
    )


class GenerateResponse(BaseModel):
    result: str
    task: str
    latency_ms: float


class ModelManager:
    """Lazy-loader dan cache model + tokenizer per tugas secara thread-safe."""

    def __init__(self) -> None:
        self._cache: dict[str, tuple[Any, Any, Any]] = {}
        self._lock = threading.Lock()

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()

    def get(self, task: str) -> tuple[Any, Any, Any]:
        task = validate_task(task)
        with self._lock:
            if task in self._cache:
                return self._cache[task]

            model_dir = get_models_dir() / task
            if not (model_dir / "config.json").is_file():
                raise FileNotFoundError(
                    f"Model untuk tugas '{task}' belum tersedia di '{model_dir}'. "
                    f"Latih model terlebih dahulu dengan: python src/train.py --task {task}"
                )

            import torch

            tokenizer, model = load_seq2seq_components(model_dir)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model.to(device)
            model.eval()

            self._cache[task] = (tokenizer, model, device)
            return self._cache[task]

    def generate(self, task: str, text: str, num_beams: int = 4) -> str:
        tokenizer, model, device = self.get(task)
        import torch

        defaults = TASKS[task]
        max_input = defaults["default_max_input"]
        max_target = defaults["default_max_target"]
        prefixed = ensure_prefix(text, task)

        encoded = tokenizer(
            prefixed,
            max_length=max_input,
            truncation=True,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            generated_ids = model.generate(
                **encoded,
                max_new_tokens=max_target,
                num_beams=num_beams,
            )

        return tokenizer.decode(generated_ids[0], skip_special_tokens=True).strip()


model_manager = ModelManager()

app = FastAPI(
    title="Seq2Seq Bahasa Indonesia",
    description="API Encoder-Decoder (IndoT5) untuk koreksi tata bahasa, penyederhanaan kalimat, dan peringkasan teks.",
    version="1.0.0",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="Halaman antarmuka tidak ditemukan.")
    return FileResponse(index_path)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/tasks")
def list_tasks() -> dict[str, Any]:
    items = []
    for key, info in TASKS.items():
        items.append(
            {
                "id": key,
                "prefix": info["prefix"],
                "label": info["label"],
                "description": info["description"],
                "metrics": info["metrics"],
                "ready": is_model_ready(key),
            }
        )
    return {"tasks": items}


@app.post("/api/generate", response_model=GenerateResponse)
def generate(payload: GenerateRequest) -> GenerateResponse:
    cleaned_text = payload.text.strip()
    if not cleaned_text:
        raise HTTPException(status_code=400, detail="Teks input tidak boleh kosong.")

    start = time.perf_counter()
    try:
        result = model_manager.generate(
            task=payload.task,
            text=cleaned_text,
            num_beams=payload.num_beams,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return GenerateResponse(result=result, task=payload.task, latency_ms=latency_ms)
