"""Fine-tuning model Seq2Seq (IndoT5 / mT5) untuk tugas koreksi, penyederhanaan, atau peringkasan.

Contoh pemakaian:
    python src/train.py --task koreksi --model Wikidepia/IndoT5-base --epochs 5 --batch_size 8 --lr 3e-5 --max_input 128 --max_target 128
    python src/train.py --task ringkas --model Wikidepia/IndoT5-base --epochs 5 --batch_size 4 --max_input 512 --max_target 128
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.tasks import TASKS, ensure_prefix, load_seq2seq_components, read_jsonl, validate_task


def load_split_dataset(path: Path, task: str):
    """Muat file JSONL split menjadi HuggingFace Dataset."""
    from datasets import Dataset

    if not path.exists():
        raise FileNotFoundError(f"File split tidak ditemukan: {path}")
    rows = read_jsonl(path)
    if not rows:
        raise ValueError(f"File split kosong: {path}")

    normalized = [
        {
            "input": ensure_prefix(str(r["input"]), task),
            "target": str(r["target"]).strip(),
        }
        for r in rows
    ]
    return Dataset.from_list(normalized)


def build_training_args(
    output_dir: Path,
    epochs: int,
    batch_size: int,
    eval_batch_size: int,
    lr: float,
    weight_decay: float,
    warmup_ratio: float,
    grad_accum: int,
    fp16: bool,
    bf16: bool,
    gradient_checkpointing: bool,
    optim: str,
    seed: int,
):
    """Bangun Seq2SeqTrainingArguments yang kompatibel dengan transformers v4 dan v5."""
    from transformers import Seq2SeqTrainingArguments

    sig = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": eval_batch_size,
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": lr,
        "weight_decay": weight_decay,
        "warmup_ratio": warmup_ratio,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "predict_with_generate": False,
        "logging_steps": 50,
        "fp16": fp16,
        "bf16": bf16,
        "gradient_checkpointing": gradient_checkpointing,
        "optim": optim,
        "seed": seed,
        "report_to": "none",
    }

    if "eval_strategy" in sig:
        kwargs["eval_strategy"] = "epoch"
    elif "evaluation_strategy" in sig:
        kwargs["evaluation_strategy"] = "epoch"

    # Saring hanya argumen yang didukung versi transformers terpasang
    filtered = {k: v for k, v in kwargs.items() if k in sig}
    return Seq2SeqTrainingArguments(**filtered)


def train(args: argparse.Namespace) -> None:
    import torch
    from transformers import DataCollatorForSeq2Seq, Seq2SeqTrainer, set_seed

    task = validate_task(args.task)
    data_dir = args.data_dir or Path("data/processed") / task
    output_dir = args.output_dir or Path("models") / task
    output_dir.mkdir(parents=True, exist_ok=True)

    defaults = TASKS[task]
    max_input = args.max_input or defaults["default_max_input"]
    max_target = args.max_target or defaults["default_max_target"]
    eval_batch_size = args.eval_batch_size or args.batch_size

    set_seed(args.seed)

    if args.fp16 and not torch.cuda.is_available():
        print("[Peringatan] CUDA tidak tersedia; --fp16 dinonaktifkan.")
        args.fp16 = False
    if args.bf16 and not torch.cuda.is_available():
        print("[Peringatan] CUDA tidak tersedia; --bf16 dinonaktifkan.")
        args.bf16 = False

    device_info = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    optim = args.optim
    if optim == "auto":
        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            optim = "adafactor" if vram_gb <= 6.5 else "adamw_torch"
        else:
            optim = "adamw_torch"

    print(f"Tugas        : {task} ({defaults['label']})")
    print(f"Model dasar  : {args.model}")
    print(f"Dataset      : {data_dir}")
    print(f"Output model : {output_dir}")
    print(f"Perangkat    : {device_info}")
    print(f"Optimizer    : {optim}")

    train_ds = load_split_dataset(data_dir / "train.jsonl", task)
    val_ds = load_split_dataset(data_dir / "val.jsonl", task)

    tokenizer, model = load_seq2seq_components(args.model)

    if args.gradient_checkpointing:
        model.config.use_cache = False

    def preprocess(batch: dict[str, list[str]]) -> dict[str, Any]:
        model_inputs = tokenizer(
            batch["input"],
            max_length=max_input,
            truncation=True,
        )
        labels = tokenizer(
            text_target=batch["target"],
            max_length=max_target,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized_train = train_ds.map(preprocess, batched=True, remove_columns=train_ds.column_names)
    tokenized_val = val_ds.map(preprocess, batched=True, remove_columns=val_ds.column_names)

    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)
    training_args = build_training_args(
        output_dir=output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=eval_batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        grad_accum=args.grad_accum,
        fp16=args.fp16,
        bf16=args.bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        optim=optim,
        seed=args.seed,
    )

    trainer_sig = inspect.signature(Seq2SeqTrainer.__init__).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": tokenized_train,
        "eval_dataset": tokenized_val,
        "data_collator": collator,
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Seq2SeqTrainer(**trainer_kwargs)

    resume = args.resume_from_checkpoint
    if resume == "auto":
        checkpoints = sorted(output_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        resume = str(checkpoints[-1]) if checkpoints else None

    train_result = trainer.train(resume_from_checkpoint=resume)
    eval_metrics = trainer.evaluate()

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    meta = {
        "task": task,
        "prefix": defaults["prefix"],
        "base_model": args.model,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "optim": optim,
        "lr": args.lr,
        "max_input": max_input,
        "max_target": max_target,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "train_metrics": train_result.metrics,
        "eval_metrics": eval_metrics,
    }
    (output_dir / "training_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nPelatihan selesai!")
    print(f"Model terbaik & tokenizer disimpan di: {output_dir}")
    print(f"Validation loss: {eval_metrics.get('eval_loss', 'N/A')}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tuning model Seq2Seq Bahasa Indonesia.")
    parser.add_argument("--task", required=True, choices=list(TASKS.keys()), help="Nama tugas.")
    parser.add_argument("--model", default="Wikidepia/IndoT5-base", help="Model HuggingFace atau path lokal.")
    parser.add_argument("--data_dir", type=Path, default=None, help="Direktori dataset (default: data/processed/<task>).")
    parser.add_argument("--output_dir", type=Path, default=None, help="Direktori output model (default: models/<task>).")
    parser.add_argument("--epochs", type=int, default=5, help="Jumlah epoch (default: 5).")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size per device (default: 8).")
    parser.add_argument("--eval_batch_size", type=int, default=None, help="Batch size evaluasi (default: sama dengan --batch_size).")
    parser.add_argument("--lr", type=float, default=3e-5, help="Learning rate (default: 3e-5).")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay (default: 0.01).")
    parser.add_argument("--warmup_ratio", type=float, default=0.1, help="Rasio warmup (default: 0.1).")
    parser.add_argument("--grad_accum", type=int, default=1, help="Gradient accumulation steps (default: 1).")
    parser.add_argument("--max_input", type=int, default=None, help="Panjang token input maksimum.")
    parser.add_argument("--max_target", type=int, default=None, help="Panjang token target maksimum.")
    parser.add_argument("--fp16", action="store_true", help="Aktifkan mixed precision FP16 (CUDA).")
    parser.add_argument("--bf16", action="store_true", help="Aktifkan mixed precision BF16 (CUDA Ampere+).")
    parser.add_argument("--gradient_checkpointing", action="store_true", help="Hemat VRAM GPU dengan gradient checkpointing.")
    parser.add_argument(
        "--optim",
        default="auto",
        help="Optimizer (auto, adafactor, adamw_torch). 'auto' memilih adafactor untuk GPU <= 6.5 GB VRAM.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Path checkpoint atau 'auto' untuk melanjutkan dari checkpoint terakhir.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
