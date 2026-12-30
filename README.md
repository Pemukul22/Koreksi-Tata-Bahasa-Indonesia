# Seq2Seq Bahasa Indonesia (Encoder–Decoder)

Aplikasi web yang mengubah satu teks menjadi teks lain dengan Transformer, untuk tiga tugas:

| Tugas (`--task`) | Prefix input | Dataset | Metrik utama |
|---|---|---|---|
| `koreksi` | `koreksi: ` | Sintetis (kalimat baku yang dirusak) | GLEU, CER, exact match |
| `sederhana` | `sederhanakan: ` | Kurasi manual | SARI |
| `ringkas` | `ringkas: ` | Liputan6 atau IndoSum | ROUGE-1, ROUGE-2, ROUGE-L |

> **Status:** dokumen ini adalah rancangan. Skrip pada bagian perintah belum dibuat.

## 1. Arsitektur

### Alur pelatihan

```mermaid
flowchart LR
    A[Data mentah] --> B[Pembersihan dan pemberian prefix]
    B --> C[Split train / val / test]
    C --> D[Tokenizer]
    D --> E[Fine-tuning IndoT5]
    E --> F[Evaluasi test set]
    F --> G[(models/tugas)]
```

### Alur aplikasi

```mermaid
flowchart LR
    U[Pengguna] --> W[Web UI: HTML + JS]
    W -->|POST /api/generate| API[FastAPI]
    API --> P[Tambah prefix dan tokenisasi]
    P --> EN[Encoder]
    EN --> DE[Decoder + beam search]
    DE --> API
    API -->|JSON| W
```

- **Encoder** membaca seluruh teks input dan mengubahnya menjadi representasi konteks.
- **Decoder** menghasilkan output token demi token berdasarkan representasi tersebut.

### Model

Model dasar: [`Wikidepia/IndoT5-base`](https://huggingface.co/Wikidepia/IndoT5-base). Model ini baru *pre-trained*, sehingga wajib di-fine-tune sebelum dipakai. Alternatif yang lebih ringan: `google/mt5-small`.

## 2. Struktur Folder

```
seq2seq-id/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                  # sumber asli
│   └── processed/<tugas>/    # train.jsonl, val.jsonl, test.jsonl
├── src/
│   ├── make_synthetic.py     # membuat kesalahan ejaan buatan
│   ├── prepare_data.py       # bersihkan, beri prefix, split
│   ├── train.py              # fine-tuning
│   └── evaluate.py           # hitung metrik
├── app/
│   ├── main.py               # FastAPI
│   └── static/index.html     # antarmuka web
└── models/<tugas>/           # hasil pelatihan
```

## 3. Format Data

JSONL, satu pasangan per baris:

```json
{"input": "koreksi: aktifitas warga tetap berjalan.", "target": "Aktivitas warga tetap berjalan."}
```

Pembagian: 80% train, 10% validation, 10% test.

Untuk data sintetis, **split kalimat bakunya dulu, baru buat variasi salahnya**. Jika urutannya terbalik, variasi dari kalimat yang sama bisa masuk ke train dan test, sehingga skor terlihat lebih tinggi dari kemampuan sebenarnya.

Liputan6 tidak bisa diunduh langsung. Akses harus diminta lewat formulir di [repositori penulisnya](https://github.com/fajri91/sum_liputan6/).

## 4. Instalasi

Butuh Python 3.10+ dan GPU (lokal atau Google Colab) untuk pelatihan.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Isi `requirements.txt`:

```
torch
transformers
datasets
accelerate
sentencepiece
evaluate
rouge_score
sacrebleu
sacremoses
nltk
jiwer
fastapi
uvicorn
```

## 5. Perintah

Contoh untuk tugas `koreksi`.

```bash
# 1. Split kalimat baku, lalu buat pasangan sintetis per split
python src/prepare_data.py --task koreksi --input data/raw/kalimat_baku.txt --split 0.8 0.1 0.1
python src/make_synthetic.py --data_dir data/processed/koreksi

# 2. Fine-tuning
python src/train.py --task koreksi --model Wikidepia/IndoT5-base \
  --epochs 5 --batch_size 8 --lr 3e-5 --max_input 128 --max_target 128

# 3. Evaluasi
python src/evaluate.py --task koreksi --model_dir models/koreksi

# 4. Jalankan web di http://localhost:8000
uvicorn app.main:app --reload --port 8000
```

Untuk `ringkas`, mulai dari `--max_input 512 --max_target 128` dan turunkan `--batch_size` jika memori GPU habis. Langkah `make_synthetic.py` hanya untuk `koreksi`.

## 6. API

`POST /api/generate`

```json
{"task": "koreksi", "text": "saya mau analisa data tsb."}
```

Respons:

```json
{"result": "Saya mau menganalisis data tersebut."}
```

## 7. Tahapan Pengerjaan

- [ ] Pilih tugas (disarankan satu dulu)
- [ ] Kumpulkan dan periksa dataset
- [ ] Fine-tuning dan evaluasi
- [ ] Bandingkan dengan baseline (misalnya output = input untuk `koreksi`)
- [ ] Buat API dan antarmuka web
- [ ] Siapkan demo sidang
