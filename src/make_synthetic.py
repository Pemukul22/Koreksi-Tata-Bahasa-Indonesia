"""Membuat kesalahan ejaan & tata bahasa sintetis per split untuk tugas koreksi.

Sesuai rancangan di README.md, skrip ini dijalankan SETELAH `prepare_data.py` membagi
kalimat baku ke train/val/test agar variasi dari kalimat yang sama tidak bocor antar split.

Contoh pemakaian:
    python src/make_synthetic.py --data_dir data/processed/koreksi
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.tasks import ensure_prefix, read_jsonl, write_jsonl

NONBAKU = {
    "apotek": "apotik",
    "kemarin": "kemaren",
    "aktivitas": "aktifitas",
    "analisis": "analisa",
    "risiko": "resiko",
    "sistem": "sistim",
    "praktik": "praktek",
    "izin": "ijin",
    "objek": "obyek",
    "subjek": "subyek",
    "kualitas": "kwalitas",
    "November": "Nopember",
    "Februari": "Pebruari",
    "karier": "karir",
    "nasihat": "nasehat",
    "antre": "antri",
    "napas": "nafas",
    "zaman": "jaman",
    "ubah": "rubah",
    "hakikat": "hakekat",
    "teknik": "tehnik",
    "teknologi": "tehnologi",
    "respons": "respon",
    "standar": "standard",
    "jadwal": "jadual",
    "cendekiawan": "cendikiawan",
    "telepon": "telpon",
    "sekadar": "sekedar",
    "silakan": "silahkan",
    "miliar": "milyar",
    "triliun": "trilyun",
    "efektif": "efektip",
    "aktif": "aktip",
    "ekstrem": "ekstrim",
    "frekuensi": "frekwensi",
    "kuitansi": "kwitansi",
}

SINGKAT = {
    "yang": "yg",
    "dengan": "dgn",
    "tidak": "tdk",
    "untuk": "utk",
    "dari": "dr",
    "pada": "pd",
    "dalam": "dlm",
    "sudah": "sdh",
    "juga": "jg",
    "karena": "krn",
    "tersebut": "tsb",
    "akan": "akn",
    "dapat": "dpt",
    "sebagai": "sbg",
}

BUKAN_AWALAN = {
    "digital",
    "dimensi",
    "direksi",
    "diskusi",
    "divisi",
    "distribusi",
    "dinasti",
    "disertasi",
    "diagnosis",
    "dinamai",
}


def samakan_kapital(asal: str, baru: str) -> str:
    """Pertahankan huruf kapital awal jika kata asal diawali huruf besar."""
    return baru[0].upper() + baru[1:] if asal and asal[0].isupper() else baru


def ganti_kata(kalimat: str, kamus: dict[str, str], rng: random.Random) -> str:
    """Ganti satu kata yang cocok di kamus secara acak."""
    cocok = [m for m in re.finditer(r"[A-Za-z]+", kalimat) if m[0] in kamus or m[0].lower() in kamus]
    if not cocok:
        return kalimat
    m = rng.choice(cocok)
    baru = kamus.get(m[0]) or kamus[m[0].lower()]
    return kalimat[: m.start()] + samakan_kapital(m[0], baru) + kalimat[m.end() :]


def nonbaku(kalimat: str, rng: random.Random) -> str:
    return ganti_kata(kalimat, NONBAKU, rng)


def singkat(kalimat: str, rng: random.Random) -> str:
    return ganti_kata(kalimat, SINGKAT, rng)


def typo(kalimat: str, rng: random.Random) -> str:
    """Sisipkan satu kesalahan ketik (hapus, duplikasi, atau tukar huruf bersebelahan)."""
    cocok = list(re.finditer(r"(?<![\w-])[a-z]{4,}(?![\w-])", kalimat))
    if not cocok:
        return kalimat
    m = rng.choice(cocok)
    w = m[0]
    i = rng.randrange(1, len(w) - 1)
    w = rng.choice([w[:i] + w[i + 1 :], w[:i] + w[i] + w[i:], w[:i] + w[i + 1] + w[i] + w[i + 2 :]])
    return kalimat[: m.start()] + w + kalimat[m.end() :]


def spasi_di(kalimat: str, rng: random.Random) -> str:
    """Ubah penulisan awalan/preposisi 'di' (dipisah vs digabung)."""
    pilihan: list[tuple[int, int, str]] = []
    for m in re.finditer(r"\bdi([a-z]{3,}(?:kan|i))\b", kalimat):
        if m[0] not in BUKAN_AWALAN:
            pilihan.append((m.start(), m.end(), "di " + m[1]))
    for m in re.finditer(
        r"\bdi (rumah|sana|sini|mana|atas|bawah|dalam|luar|antara|samping|depan|belakang)\b",
        kalimat,
    ):
        pilihan.append((m.start(), m.end(), "di" + m[1]))
    if not pilihan:
        return kalimat
    a, b, baru = rng.choice(pilihan)
    return kalimat[:a] + baru + kalimat[b:]


def tanda_baca(kalimat: str, rng: random.Random) -> str:
    """Hapus satu tanda koma non-desimal atau titik di akhir kalimat."""
    if "," in kalimat and rng.random() < 0.6:
        koma_idx = [m.start() for m in re.finditer(",", kalimat) if not kalimat[m.end() : m.end() + 1].isdigit()]
        if koma_idx:
            i = rng.choice(koma_idx)
            return kalimat[:i] + kalimat[i + 1 :]
    return kalimat[:-1] if kalimat.endswith(".") else kalimat


def kapital(kalimat: str, rng: random.Random) -> str:
    """Turunkan huruf pertama kalimat menjadi huruf kecil."""
    if not kalimat:
        return kalimat
    return kalimat[0].lower() + kalimat[1:]


JENIS_KESALAHAN = [
    (nonbaku, 4),
    (singkat, 3),
    (typo, 4),
    (spasi_di, 3),
    (tanda_baca, 2),
    (kapital, 2),
]


def rusak(kalimat: str, rng: random.Random) -> str:
    """Terapkan 1 hingga 3 jenis kesalahan sintetis pada kalimat baku."""
    target_n = rng.choices([1, 2, 3], weights=[4, 4, 2])[0]
    s, n = kalimat, 0
    fungsi_list = [fn for fn, _ in JENIS_KESALAHAN]
    bobot_list = [w for _, w in JENIS_KESALAHAN]
    for _ in range(30):
        fn = rng.choices(fungsi_list, weights=bobot_list)[0]
        baru = fn(s, rng)
        if baru != s:
            s = baru
            n += 1
        if n == target_n:
            break
    return s


def make_synthetic_splits(
    data_dir: Path,
    seed: int = 42,
    clean_ratio: float = 0.1,
    variants: int = 1,
    sample_csv: Path | None = None,
) -> dict[str, int]:
    """Terapkan korupsi sintetis pada setiap split di data_dir."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Direktori dataset tidak ditemukan: {data_dir}")
    if variants < 1:
        raise ValueError("--variants minimal 1.")

    rng = random.Random(seed)
    counts: dict[str, int] = {}
    semua_sampel: list[tuple[str, str, str]] = []

    for split_name in ("train", "val", "test"):
        split_path = data_dir / f"{split_name}.jsonl"
        if not split_path.exists():
            raise FileNotFoundError(
                f"File split '{split_path}' tidak ditemukan. "
                f"Jalankan src/prepare_data.py --task koreksi terlebih dahulu."
            )
        rows = read_jsonl(split_path)
        out_records: list[dict[str, str]] = []
        for row in rows:
            target = str(row["target"]).strip()
            for v_idx in range(variants):
                # Varian pertama boleh tetap bersih sesuai clean_ratio; varian tambahan selalu dirusak
                if v_idx == 0 and rng.random() < clean_ratio:
                    corrupted = target
                else:
                    corrupted = rusak(target, rng)
                out_records.append(
                    {
                        "input": ensure_prefix(corrupted, "koreksi"),
                        "target": target,
                    }
                )
                semua_sampel.append((split_name, corrupted, target))
        counts[split_name] = write_jsonl(split_path, out_records)

    if sample_csv is not None and semua_sampel:
        sample_csv.parent.mkdir(parents=True, exist_ok=True)
        n_sample = min(100, len(semua_sampel))
        with sample_csv.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["split", "input", "target", "ok (y/n)", "catatan"])
            for row in rng.sample(semua_sampel, n_sample):
                writer.writerow([*row, "", ""])

    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Buat pasangan kesalahan sintetis per split untuk tugas koreksi.")
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=Path("data/processed/koreksi"),
        help="Direktori berisi train.jsonl, val.jsonl, test.jsonl.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--clean_ratio",
        type=float,
        default=0.1,
        help="Proporsi kalimat bersih tanpa kerusakan (default: 0.1).",
    )
    parser.add_argument(
        "--variants",
        type=int,
        default=1,
        help="Jumlah variasi sintetis per kalimat (default: 1).",
    )
    parser.add_argument(
        "--sample_csv",
        type=Path,
        default=None,
        help="Opsional: path CSV untuk menyimpan 100 sampel pemeriksaan manual.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    counts = make_synthetic_splits(
        data_dir=args.data_dir,
        seed=args.seed,
        clean_ratio=args.clean_ratio,
        variants=args.variants,
        sample_csv=args.sample_csv,
    )
    print(f"Data sintetis selesai dibuat di {args.data_dir}:")
    for name, count in counts.items():
        print(f"  - {name}: {count} pasangan")


if __name__ == "__main__":
    main()
