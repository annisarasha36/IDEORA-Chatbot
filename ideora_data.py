"""IDEORA - fungsi data: cek kemiripan judul & peluang topik.
Membaca sheet 'Data_Berlabel', 'Kamus_Label', dan 'Aturan_Kecocokan' dari DATASET.xlsx
(file Excel harus berada di folder yang sama dengan file ini).
Semua kolom label memakai nama kategori persis seperti di sheet 'Kamus_Label'.
"""
from functools import lru_cache
from pathlib import Path

import pandas as pd

XLSX = str(Path(__file__).with_name("DATASET.xlsx"))

# Nilai label yang tidak informatif: tidak boleh dihitung sebagai "unsur yang sama".
TIDAK_INFORMATIF = {"Tidak disebut / Lainnya", "Aplikasi Lainnya"}


@lru_cache(maxsize=1)
def load_data(path: str = XLSX) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="Data_Berlabel")
    df["metode_tambahan"] = df["metode_tambahan"].fillna("")
    return df


@lru_cache(maxsize=1)
def load_aturan(path: str = XLSX) -> dict:
    """Topik -> daftar metode yang masuk akal (dari sheet Aturan_Kecocokan)."""
    a = pd.read_excel(path, sheet_name="Aturan_Kecocokan", header=2)
    return {r.Topik: [m.strip() for m in r["Metode yang masuk akal"].split(";")] for _, r in a.iterrows()}


@lru_cache(maxsize=1)
def load_kamus(path: str = XLSX) -> dict:
    """Daftar kategori resmi: {'topik': [...], 'metode': [...], 'objek': [...]}.
    Dipakai untuk memberi tahu Gemini kategori apa saja yang boleh dipilih."""
    k = pd.read_excel(path, sheet_name="Kamus_Label").dropna(subset=["Kategori"])
    k = k[k["Jenis"].isin(["Topik", "Metode", "Objek"])]
    return {j.lower(): k.loc[k["Jenis"] == j, "Kategori"].tolist() for j in ["Topik", "Metode", "Objek"]}

def validasi_kategori(nilai, jenis, kamus):
    """Memeriksa apakah kategori tersedia dalam kamus label."""

    if nilai is None:
        return True

    if nilai not in kamus[jenis]:
        raise ValueError(
            f"{jenis.capitalize()} '{nilai}' tidak tersedia. "
            f"Silakan pilih kategori dari kamus IDEORA."
        )

    return True

def cek_kemiripan(df, topik=None, metode=None, objek=None, min_cocok=2, kamus=None):
    """Judul yang cocok pada minimal `min_cocok` dari 3 unsur (topik, metode, objek).
    Unsur yang None atau tidak informatif diabaikan, dan min_cocok otomatis dibatasi
    jumlah unsur yang tersedia. Hasil diurutkan: cocok 3/3 dulu, lalu tahun terbaru.
    Kolom 'unsur_sama' menyebutkan unsur mana yang cocok."""
    if min_cocok not in [1, 2, 3]:
        raise ValueError("min_cocok harus bernilai 1, 2, atau 3.")
    if kamus is not None:
            validasi_kategori(topik, "topik", kamus)
            validasi_kategori(metode, "metode", kamus)
            validasi_kategori(objek, "objek", kamus)
    unsur = {"topik": topik, "metode": metode, "objek": objek}
    aktif = {k: v for k, v in unsur.items() if v and v not in TIDAK_INFORMATIF}
    kolom = ["id", "judul", "tahun", "jumlah_cocok", "unsur_sama", "topik", "metode", "objek"]
    if not aktif:
        return pd.DataFrame(columns=kolom)
    need = min(min_cocok, len(aktif))
    hasil = df.copy()
    cocok = pd.DataFrame(index=hasil.index)
    for k, v in aktif.items():
        if k == "metode":  # metode utama ATAU metode tambahan
            cocok[k] = (hasil["metode"] == v) | (hasil["metode_tambahan"] == v)
        else:
            cocok[k] = hasil[k] == v
    hasil["jumlah_cocok"] = cocok.sum(axis=1)
    hasil["unsur_sama"] = cocok.apply(lambda r: ", ".join(c for c in cocok.columns if r[c]), axis=1)
    hasil = hasil[hasil["jumlah_cocok"] >= need]
    return hasil.sort_values(["jumlah_cocok", "tahun"], ascending=[False, False])[kolom]


def peluang_topik(df, topik, aturan=None, maks=5, kamus=None):
    """Untuk satu topik: metode yang masuk akal tapi belum/jarang dipakai (kandidat gap),
    metode yang sudah sering dipakai, dan objek yang belum pernah dipasangkan dengan topik itu."""
    if kamus is not None:
        validasi_kategori(topik, "topik", kamus)
    aturan = aturan or {}
    sub = df[df["topik"] == topik]
    jumlah_judul_topik = len(sub)
    if sub.empty:
        return {"error": f"Topik '{topik}' tidak ada di data."}
    if topik not in aturan:
        return {"error": f"Topik '{topik}' belum punya aturan metode, jadi peluangnya belum bisa dihitung."}  
    # Menggabungkan metode utama dan metode tambahan
    metode_per_baris = sub[["metode", "metode_tambahan"]].fillna("")
    # Menghitung setiap metode maksimal satu kali per judul
    metode_per_baris = metode_per_baris.apply(
        lambda baris: set(
            m for m in baris
            if m and m != "Tidak disebut / Lainnya"
        ),
        axis=1
    )
    # Menghitung jumlah judul yang menggunakan setiap metode
    pakai = metode_per_baris.explode().value_counts()
    metode_gap = sorted(
        aturan[topik],
        key=lambda m: pakai.get(m, 0)
    )
    metode_gap = [
        (m, int(pakai.get(m, 0)))
        for m in metode_gap
        if pakai.get(m, 0) <= 1
    ][:maks]
    sering = [
        (m, int(n))
        for m, n in pakai[pakai >= 2].head(3).items()
    ]       
    # Menghitung jumlah penelitian untuk setiap objek secara keseluruhan
    objek_semua = df["objek"].value_counts()
    # Mengambil objek yang belum pernah muncul pada topik yang dipilih
    objek_terpakai = set(sub["objek"])
    objek_gap = [
        (objek, int(jumlah))
        for objek, jumlah in objek_semua.items()
        if objek not in objek_terpakai
    ][:maks]       
    catatan = (
    "Hasil ini merupakan kandidat peluang penelitian berdasarkan "
    "analisis 200 judul dalam dataset IDEORA, bukan bukti bahwa "
    "topik atau metode tersebut belum pernah diteliti."
    )
    if jumlah_judul_topik < 5:
        catatan += (
            f" Jumlah judul untuk topik ini hanya {jumlah_judul_topik}, "
            "sehingga hasil analisis masih sangat terbatas."
        )
    return {
        "topik": topik,
        "jumlah_judul_topik": len(sub),
        "metode_sering": sering,
        "metode_jarang_atau_belum": metode_gap,   # (metode, jumlah judul)
        "objek_belum_ada": objek_gap,
        "catatan": catatan,
    }


if __name__ == "__main__":
    df, aturan = load_data(), load_aturan()
    print(cek_kemiripan(df, "Klasifikasi Citra & Visi Komputer", "CNN", "Pertanian, Perikanan & Lingkungan").to_string(index=False))
    print(peluang_topik(df, "Analisis Sentimen", aturan))
    print(peluang_topik(df, "Aplikasi Lainnya", aturan))
    print(cek_kemiripan(df, "Chatbot", "Tidak disebut / Lainnya", "Pendidikan & Kampus").to_string(index=False))
    print({k: len(v) for k, v in load_kamus().items()})