"""Split kalimat baku 80/10/10, lalu buat kesalahan sintetis per split.
Jalankan dari folder proyek: python src/make_dataset.py"""
import csv, json, random, re
from pathlib import Path

SEED = 42
NONBAKU = {"apotek":"apotik","kemarin":"kemaren","aktivitas":"aktifitas","analisis":"analisa",
 "risiko":"resiko","sistem":"sistim","praktik":"praktek","izin":"ijin","objek":"obyek","subjek":"subyek",
 "kualitas":"kwalitas","November":"Nopember","Februari":"Pebruari","karier":"karir","nasihat":"nasehat",
 "antre":"antri","napas":"nafas","zaman":"jaman","ubah":"rubah","hakikat":"hakekat","teknik":"tehnik",
 "teknologi":"tehnologi","respons":"respon","standar":"standard","jadwal":"jadual","cendekiawan":"cendikiawan",
 "telepon":"telpon","sekadar":"sekedar","silakan":"silahkan","miliar":"milyar","triliun":"trilyun",
 "efektif":"efektip","aktif":"aktip","ekstrem":"ekstrim","frekuensi":"frekwensi","kuitansi":"kwitansi"}
SINGKAT = {"yang":"yg","dengan":"dgn","tidak":"tdk","untuk":"utk","dari":"dr","pada":"pd","dalam":"dlm",
 "sudah":"sdh","juga":"jg","karena":"krn","tersebut":"tsb","akan":"akn","dapat":"dpt","sebagai":"sbg"}
BUKAN_AWALAN = {"digital","dimensi","direksi","diskusi","divisi","distribusi","dinasti","disertasi","diagnosis","dinamai"}

def samakan(asal, baru):
    return baru[0].upper() + baru[1:] if asal[0].isupper() else baru

def ganti_kata(s, kamus, rng):
    cocok = [m for m in re.finditer(r"[A-Za-z]+", s) if m[0] in kamus or m[0].lower() in kamus]
    if not cocok: return s
    m = rng.choice(cocok)
    baru = kamus.get(m[0]) or kamus[m[0].lower()]
    return s[:m.start()] + samakan(m[0], baru) + s[m.end():]

def nonbaku(s, rng): return ganti_kata(s, NONBAKU, rng)
def singkat(s, rng): return ganti_kata(s, SINGKAT, rng)

def typo(s, rng):
    cocok = list(re.finditer(r"(?<![\w-])[a-z]{4,}(?![\w-])", s))
    if not cocok: return s
    m = rng.choice(cocok); w = m[0]; i = rng.randrange(1, len(w) - 1)
    w = rng.choice([w[:i] + w[i+1:], w[:i] + w[i] + w[i:], w[:i] + w[i+1] + w[i] + w[i+2:]])
    return s[:m.start()] + w + s[m.end():]

def spasi_di(s, rng):
    pilihan = []
    for m in re.finditer(r"\bdi([a-z]{3,}(?:kan|i))\b", s):
        if m[0] not in BUKAN_AWALAN: pilihan.append((m.start(), m.end(), "di " + m[1]))
    for m in re.finditer(r"\bdi (rumah|sana|sini|mana|atas|bawah|dalam|luar|antara|samping|depan|belakang)\b", s):
        pilihan.append((m.start(), m.end(), "di" + m[1]))
    if not pilihan: return s
    a, b, baru = rng.choice(pilihan)
    return s[:a] + baru + s[b:]

def tanda_baca(s, rng):
    if "," in s and rng.random() < 0.6:
        i = rng.choice([m.start() for m in re.finditer(",", s) if not s[m.end():m.end()+1].isdigit()] or [None])
        if i is not None: return s[:i] + s[i+1:]
    return s[:-1] if s.endswith(".") else s

def kapital(s, rng): return s[0].lower() + s[1:]

JENIS = [(nonbaku, 4), (singkat, 3), (typo, 4), (spasi_di, 3), (tanda_baca, 2), (kapital, 2)]

def rusak(kalimat, rng):
    target_n = rng.choices([1, 2, 3], weights=[4, 4, 2])[0]
    s, n = kalimat, 0
    for _ in range(30):
        f = rng.choices([j for j, _ in JENIS], weights=[w for _, w in JENIS])[0]
        baru = f(s, rng)
        if baru != s: s, n = baru, n + 1
        if n == target_n: break
    return s

def main():
    rng = random.Random(SEED)
    baku = Path("data/raw/kalimat_baku.txt").read_text(encoding="utf-8").splitlines()
    rng.shuffle(baku)
    a, b = int(len(baku) * .8), int(len(baku) * .9)
    out = Path("data/processed/koreksi"); out.mkdir(parents=True, exist_ok=True)
    semua = []
    for nama, bagian in [("train", baku[:a]), ("val", baku[a:b]), ("test", baku[b:])]:
        with open(out / f"{nama}.jsonl", "w", encoding="utf-8") as f:
            for t in bagian:
                x = t if rng.random() < 0.1 else rusak(t, rng)
                f.write(json.dumps({"input": "koreksi: " + x, "target": t}, ensure_ascii=False) + "\n")
                semua.append((nama, x, t))
        print(nama, len(bagian))
    with open("data/sampel_100_periksa.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["split", "input", "target", "ok (y/n)", "catatan"])
        w.writerows([*r, "", ""] for r in rng.sample(semua, 100))

if __name__ == "__main__":
    main()
