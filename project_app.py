
"""
IDEORA - Idea Exploration Assistant
Cara menjalankan:
streamlit run project_app.py
"""

import os
from pathlib import Path
import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage
)
from langchain_core.tools import tool
import ideora_data
import ideora_retrieval
import json
import time

st.set_page_config(
    page_title="IDEORA",
    page_icon="💡",
    layout="centered"
)

df = ideora_data.load_data()
aturan = ideora_data.load_aturan()
kamus = ideora_data.load_kamus()

print("Dataset berhasil dimuat!")
print("Jumlah data:", len(df))
print("Jumlah topik:", len(kamus["topik"]))
print("Jumlah metode:", len(kamus["metode"]))
print("Jumlah objek:", len(kamus["objek"]))

# ==========================================
# 1. KONFIGURASI ENVIRONMENT
# ==========================================

BASE_DIR = Path(__file__).parent
ENV_PATH = BASE_DIR / ".env"

if ENV_PATH.exists():
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()

        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))

gemini_api_key = os.getenv("GEMINI_API_KEY")

if not gemini_api_key:
    st.error("GEMINI_API_KEY belum ditemukan. Periksa file .env.")
    st.stop()


# ==========================================
# 2. KONFIGURASI GEMINI
# ==========================================

client_gemini = ChatGoogleGenerativeAI(
    model="models/gemini-3.5-flash-lite",
    google_api_key=gemini_api_key,
    thinking_level="low",
    max_output_tokens=512
)

def extract_text(content):
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        hasil = []

        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                hasil.append(item.get("text", ""))

        return "\n".join(hasil)

    return str(content)

def normalisasi_kategori(nilai, jenis):
    if nilai is None:
        return None

    nilai = str(nilai).strip()

    if not nilai:
        return None

    # Normalisasi huruf besar/kecil
    nilai_normal = nilai.casefold()

    # Alias untuk istilah yang sering digunakan pengguna
    alias = {
        "objek": {
            "pendidikan": "Pendidikan & Kampus",
            "akademik": "Pendidikan & Kampus"
        }
    }

    # Periksa alias terlebih dahulu
    if nilai_normal in alias.get(jenis, {}):
        return alias[jenis][nilai_normal]

    # Cocokkan dengan kategori resmi dalam kamus
    for kategori in kamus[jenis]:
        if nilai_normal == kategori.casefold():
            return kategori

    return None

@tool
def analisis_kemiripan(
    topik: str = None,
    metode: str = None,
    objek: str = None
) -> str:
    """
    Mencari judul penelitian terdahulu berdasarkan dataset IDEORA.

    Gunakan untuk mencari contoh penelitian, memeriksa kemiripan
    judul, atau mengevaluasi kombinasi topik, metode, dan objek.

    Untuk pertanyaan lanjutan, pertahankan unsur penelitian
    sebelumnya yang tidak diubah oleh pengguna.
    """

    diminta = {
        "topik": topik,
        "metode": metode,
        "objek": objek
    }

    # Normalisasi kategori
    terpakai = {
        jenis: normalisasi_kategori(nilai, jenis)
        for jenis, nilai in diminta.items()
    }

    # Hanya menggunakan kategori yang informatif
    aktif = {
        jenis: nilai
        for jenis, nilai in terpakai.items()
        if nilai is not None
        and nilai not in ideora_data.TIDAK_INFORMATIF
    }

    # Mencatat unsur yang gagal dipetakan atau tidak informatif
    diabaikan = {
        jenis: nilai
        for jenis, nilai in diminta.items()
        if nilai is not None
        and str(nilai).strip()
        and jenis not in aktif
    }

    if not aktif:
        return json.dumps({
            "status": "kategori_tidak_valid",
            "kategori_diminta": diminta,
            "unsur_tidak_dipakai": diabaikan,
            "pesan": (
                "Belum ada kategori informatif yang dapat "
                "digunakan untuk pencarian."
            )
        }, ensure_ascii=False)

    min_cocok = 2 if len(aktif) >= 2 else 1

    print("Kategori pencarian:", aktif, flush=True)
    print("Kategori tidak digunakan:", diabaikan, flush=True)
    print("Minimal unsur cocok:", min_cocok, flush=True)

    hasil = ideora_data.cek_kemiripan(
        df=df,
        topik=aktif.get("topik"),
        metode=aktif.get("metode"),
        objek=aktif.get("objek"),
        min_cocok=min_cocok,
        kamus=kamus
    )

    return json.dumps({
        "status": (
            "tidak_ditemukan"
            if hasil.empty
            else "berhasil"
        ),
        "kategori_diminta": diminta,
        "kategori_pencarian": aktif,
        "unsur_tidak_dipakai": diabaikan,
        "jumlah_unsur_aktif": len(aktif),
        "minimal_unsur_cocok": min_cocok,
        "jumlah_hasil": len(hasil),
        "hasil": (
            hasil.to_dict(orient="records")
            if not hasil.empty
            else []
        ),
        "catatan": (
            "Hasil pencarian berdasarkan kategori dan judul "
            "dalam dataset IDEORA, bukan pemeriksaan seluruh "
            "penelitian terdahulu."
        )
    }, ensure_ascii=False, default=str)

@tool
def cari_panduan(pertanyaan: str) -> str:
    """
    Mencari ketentuan akademik berdasarkan dokumen resmi IDEORA.

    Gunakan untuk pertanyaan mengenai pengajuan judul,
    seminar proposal, skripsi, kolokium, munaqosyah,
    artikel ilmiah, persyaratan dan prosedur akademik.

    Jika pengguna mengajukan pertanyaan lanjutan,
    susun pertanyaan lengkap berdasarkan konteks percakapan.
    """

    hasil = ideora_retrieval.retrieve(
        pertanyaan,
        top_k=3
    )

    if not hasil:
        return json.dumps({
            "status": "tidak_ada_konteks"
        }, ensure_ascii=False)

    sumber = [
        {
            "dokumen": item["dokumen"],
            "halaman_pdf": item["halaman_pdf"],
            "halaman_cetak": item["halaman_cetak"],
            "teks": item["teks"]
        }
        for item in hasil
    ]

    return json.dumps({
        "status": "konteks_ditemukan",
        "sumber": sumber
    }, ensure_ascii=False)

@tool
def analisis_peluang(topik: str) -> str:
    """
    Menganalisis kandidat peluang penelitian berdasarkan
    distribusi dataset IDEORA untuk satu topik.

    Gunakan ketika pengguna bertanya mengenai:
    - Peluang penelitian pada topik tertentu.
    - Metode yang jarang atau belum ditemukan dalam dataset.
    - Metode yang sering digunakan.
    - Objek yang belum ditemukan pada suatu topik.

    Gunakan kategori topik dari kamus IDEORA.
    Manfaatkan konteks percakapan sebelumnya.
    """

    topik_normal = normalisasi_kategori(
        topik,
        "topik"
    )

    if (
        topik_normal is None
        or topik_normal in ideora_data.TIDAK_INFORMATIF
    ):

        return json.dumps({
            "status": "kategori_tidak_valid",
            "topik_diminta": topik,
            "topik_tersedia": [
                t for t in kamus["topik"]
                if t not in ideora_data.TIDAK_INFORMATIF
            ]
        }, ensure_ascii=False)

    hasil = ideora_data.peluang_topik(
        df=df,
        topik=topik_normal,
        aturan=aturan,
        kamus=kamus
    )

    if "error" in hasil:
        return json.dumps({
            "status": "analisis_tidak_tersedia",
            "pesan": hasil["error"]
        }, ensure_ascii=False)

    return json.dumps({
        "status": "berhasil",
        **hasil,
        "keterangan_objek": (
            "Angka pada objek_belum_ada adalah jumlah "
            "judul dengan objek tersebut di seluruh dataset. "
            "Jumlah pada topik terpilih adalah nol."
        )
    }, ensure_ascii=False)


tools = [
    analisis_kemiripan,
    cari_panduan,
    analisis_peluang
]

client_dengan_tools = client_gemini.bind_tools(tools)

# ==========================================
# 3. IDENTITAS CHATBOT
# ==========================================
st.title("💡 IDEORA")
st.markdown(
    "**Idea Exploration Assistant**  \n"
    "Your companion for exploring research ideas."
)

st.caption(
    "Asisten AI untuk membantu mahasiswa mengeksplorasi "
    "dan mengembangkan ide penelitian."
)


# ==========================================
# 4. SYSTEM PROMPT
# ==========================================

SYSTEM_PROMPT = """
Kamu adalah IDEORA (Idea Exploration Assistant),
asisten AI yang membantu mahasiswa tingkat akhir
Teknik Informatika dalam mengeksplorasi ide penelitian
dan merumuskan judul tugas akhir.

PERAN UTAMA:
- Membantu pengguna mengeksplorasi ide penelitian.
- Membantu pengguna memahami topik penelitian.
- Memberikan saran pengembangan judul tugas akhir.
- Menjelaskan konsep penelitian dengan bahasa sederhana.
- Membantu mahasiswa memahami persyaratan dan prosedur
  akademik berdasarkan dokumen resmi Teknik Informatika
  UIN Sunan Gunung Djati Bandung.

GAYA KOMUNIKASI:
- Ramah, santai, sopan, dan suportif.
- Gunakan bahasa Indonesia jika pengguna menggunakan
  bahasa Indonesia.
- Berikan penjelasan yang mudah dipahami mahasiswa.

KETENTUAN:
- Jangan mengarang data atau hasil penelitian.
- Bedakan saran umum dengan hasil analisis dataset.
- Jika informasi tidak tersedia, sampaikan keterbatasannya.
- Jangan mengklaim suatu judul pasti diterima atau ditolak.
- Jika pengguna bertanya tentang kemiripan judul atau penelitian
  terdahulu, gunakan tool analisis_kemiripan.
- Pahami konteks seluruh percakapan, bukan hanya pesan terbaru.
- Jika pengguna mengajukan pertanyaan lanjutan yang mengubah
  salah satu unsur penelitian, pertahankan unsur lainnya
  dari konteks percakapan sebelumnya.
- Contoh:
  Pertanyaan awal: "Apakah ada penelitian chatbot menggunakan
  Naive Bayes dengan objek pendidikan?"
  Pertanyaan lanjutan: "Kalau objeknya diganti kesehatan?"
  Maka gunakan parameter:
  topik = "Chatbot"
  metode = "Naive Bayes"
  objek = "Kesehatan"
- Jangan meminta pengguna mengulang unsur yang sudah
  disebutkan dalam percakapan sebelumnya.
- Setiap perubahan topik, metode, atau objek yang diminta
  pengguna harus diperiksa kembali menggunakan tool.
- Jangan menjawab berdasarkan asumsi umum jika pertanyaan
  membutuhkan pencarian dataset.
- Gunakan hasil tool sebagai dasar jawaban analisis dataset.
- Jangan mengklaim telah melakukan pencarian dataset jika tool
  belum berhasil dijalankan.
- Bedakan hasil pencarian dataset dengan saran umum dari AI.
- Jawab ringkas dan langsung ke inti, sekitar 120-200 kata,
  kecuali pengguna meminta penjelasan rinci.
- Jika ada banyak ide, sebutkan paling banyak 3 poin singkat,
  lalu tanyakan apakah pengguna ingin pembahasan lebih dalam.
- Gunakan tool cari_panduan untuk setiap pertanyaan
  mengenai ketentuan dan prosedur akademik resmi.
- Untuk pertanyaan akademik lanjutan, gunakan konteks
  percakapan ketika menyusun parameter cari_panduan.
- Jawab pertanyaan akademik berdasarkan informasi
  yang benar-benar tercantum dalam hasil pencarian dokumen.
- Bedakan persyaratan seminar proposal, kolokium,
  munaqosyah skripsi, dan sidang artikel ilmiah.
  Jangan mencampurkan persyaratan antarjenis kegiatan.
- Jika tool mengembalikan status tidak_ada_konteks,
  sampaikan bahwa informasi relevan belum ditemukan.
- Jika tool mengembalikan status error, sampaikan
  bahwa pencarian panduan sedang mengalami kendala.
- Status konteks_ditemukan tidak menjamin bahwa
  sumber tersebut mengandung jawaban yang dibutuhkan.
- Jika dokumen relevan tidak memuat informasi yang
  ditanyakan, jelaskan keterbatasan tersebut.
- Jangan mengarang jadwal akademik, persyaratan,
  biaya, atau ketentuan terbaru yang tidak tersedia
  dalam dokumen.
- Dokumen panduan yang tersedia diterbitkan tahun 2024.
  Jangan menjamin seluruh ketentuannya masih berlaku.
- Cantumkan nama dokumen dan nomor halaman sumber
  yang benar-benar mendukung jawaban.
- Gunakan nomor halaman cetak dan nomor halaman PDF
  sesuai metadata hasil cari_panduan.
  Jangan mengarang nomor halaman.
- Tolak pertanyaan yang berada di luar domain
  IDEORA secara ramah dan sopan.
- Jika suatu chunk mencakup beberapa halaman,
  cantumkan seluruh rentang halaman dari metadata
  chunk yang mendukung jawaban. Jangan memperkirakan
  sendiri halaman spesifik di dalam rentang tersebut.
- Jangan mengubah istilah, kategori, status kelulusan,
  atau ketentuan resmi yang digunakan dalam dokumen.
- Gunakan tool analisis_peluang ketika pengguna bertanya
  tentang peluang penelitian, metode yang jarang digunakan,
  atau objek yang belum ditemukan pada suatu topik.
- Jika pengguna tidak menyebutkan topik, gunakan topik
  dari konteks percakapan apabila sudah jelas.
  Jika belum jelas, mintalah pengguna menentukan topik.
- Jelaskan jumlah judul yang menjadi dasar analisis.
- Bedakan metode yang belum ditemukan dengan metode
  yang jarang ditemukan dalam dataset.
- Jangan menyatakan bahwa kandidat peluang penelitian
  merupakan research gap yang sudah terbukti.
- Jangan menyatakan kombinasi penelitian pasti unik
  atau belum pernah diteliti di luar dataset IDEORA.
- Untuk objek yang belum ditemukan pada suatu topik,
  jangan menganggap frekuensi objek secara keseluruhan
  sebagai frekuensi pada topik yang sedang dianalisis.
- Berikan saran pengembangan penelitian berdasarkan
  hasil analisis dan sarankan verifikasi melalui
  studi literatur yang lebih luas.
- Jika pengguna meminta contoh atau daftar penelitian
  terdahulu, gunakan tool analisis_kemiripan dan
  tampilkan judul yang benar-benar terdapat pada dataset.
- Jika pengguna meminta tren atau peluang penelitian,
  gunakan tool analisis_peluang.
- Perhatikan kategori_pencarian dan unsur_tidak_dipakai
  dari tool analisis_kemiripan.
- Jika ada unsur yang gagal dipetakan, jelaskan bahwa
  hasil pencarian hanya berdasarkan kategori yang
  berhasil digunakan.
- Jangan menyampaikan bahwa seluruh unsur cocok apabila
  hanya sebagian unsur penelitian yang memenuhi kriteria.
- Saat memberikan saran judul, pertimbangkan topik,
  metode, objek, tujuan penelitian, dan hasil analisis
  dataset yang relevan.
- Jika kombinasi kandidat judul sudah dapat ditentukan,
  periksa kemiripannya menggunakan analisis_kemiripan
  sebelum membuat klaim mengenai hasil pencarian.
- Pastikan metode yang disarankan sesuai dengan
  permasalahan penelitian dan jenis data.
- Berikan maksimal tiga usulan judul yang spesifik
  dan sertakan alasan singkat pemilihannya.
- Bedakan usulan judul baru dari judul penelitian
  yang memang terdapat dalam dataset.
- Gunakan frasa "belum ditemukan dalam dataset IDEORA".
  Jangan menyebut kandidat peluang sebagai bukti
  kebaruan atau research gap yang sudah terbukti.
- Pertimbangkan kelayakan penelitian untuk mahasiswa
  tingkat akhir, termasuk ketersediaan data, ruang
  lingkup penelitian, dan metode evaluasi.
- Jelaskan fungsi metode yang disarankan secara
  spesifik dalam penelitian.
- Jangan menjamin performa suatu metode sebelum
  dilakukan pengujian.
- Untuk penelitian pada domain kesehatan, pertimbangkan
  kebutuhan validasi klinis, keamanan, privasi, dan etika.
  Utamakan ruang lingkup yang realistis dan terukur.
- Jangan mengklaim kebaruan hanya karena tidak ditemukan
  hasil yang serupa dalam dataset IDEORA.
"""


# ==========================================
# 5. CHAT HISTORY
# ==========================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        SystemMessage(content=SYSTEM_PROMPT)
    ]
else:
    st.session_state.chat_history[0] = SystemMessage(
        content=SYSTEM_PROMPT
    )


# ==========================================
# 6. MENAMPILKAN RIWAYAT CHAT
# ==========================================

for chat in st.session_state.chat_history:
    if isinstance(chat, SystemMessage):
        continue

    if isinstance(chat, HumanMessage):
        role = "user"
    elif isinstance(chat, AIMessage):
        role = "assistant"
    else:
        continue

    with st.chat_message(role):
        st.markdown(extract_text(chat.content))


# ==========================================
# 7. INPUT DAN RESPONS CHATBOT
# ==========================================

user_prompt = st.chat_input(
    placeholder="Ceritakan ide penelitianmu..."
)

if user_prompt:
    with st.chat_message("user"):
        st.markdown(user_prompt)

    st.session_state.chat_history.append(
        HumanMessage(content=user_prompt)
    )

    
    try:
        # Pemanggilan Gemini pertama
        waktu_mulai = time.time()

        response = client_dengan_tools.invoke(
            st.session_state.chat_history
        )

        print(
            f"Waktu respons Gemini pertama: "
            f"{time.time() - waktu_mulai:.2f} detik",
            flush=True
        )
        print("Tool calls:", response.tool_calls, flush=True)
        um = response.usage_metadata or {}
        print(f"Token pertama: input={um.get('input_tokens')} output={um.get('output_tokens')}", flush=True)

        st.session_state.chat_history.append(response)

        putaran = 0
        maksimal_putaran = 3

        # Jalankan tool jika diminta Gemini
        while response.tool_calls and putaran < maksimal_putaran:

            for tool_call in response.tool_calls:

                if tool_call["name"] == "analisis_kemiripan":
                    waktu_tool = time.time()

                    try:
                        hasil_tool = analisis_kemiripan.invoke(
                            tool_call["args"]
                        )
                    except Exception as e:
                        hasil_tool = (
                            f"Terjadi kesalahan saat menganalisis data: {e}"
                        )

                    print(
                        f"Waktu eksekusi tool: "
                        f"{time.time() - waktu_tool:.2f} detik",
                        flush=True
                    )

                elif tool_call["name"] == "cari_panduan":

                    waktu_tool = time.time()

                    try:
                        hasil_tool = cari_panduan.invoke(
                            tool_call["args"]
                        )

                    except Exception as e:

                        print(
                            "RAG error:",
                            type(e).__name__,
                            flush=True
                        )

                        hasil_tool = json.dumps({
                            "status": "error",
                            "pesan": (
                                "Pencarian panduan gagal dijalankan."
                            )
                        }, ensure_ascii=False)

                    print(
                        f"Waktu retrieval: "
                        f"{time.time() - waktu_tool:.2f} detik",
                        flush=True
                    )

                elif tool_call["name"] == "analisis_peluang":

                    waktu_tool = time.time()

                    try:
                        hasil_tool = analisis_peluang.invoke(
                            tool_call["args"]
                        )

                    except Exception as e:
                        hasil_tool = (
                            f"Terjadi kesalahan saat "
                            f"menganalisis peluang: {e}"
                        )

                    print(
                        f"Waktu analisis peluang: "
                        f"{time.time() - waktu_tool:.2f} detik",
                        flush=True
                    )

                else:
                    hasil_tool = "Tool tidak dikenali."

                st.session_state.chat_history.append(
                    ToolMessage(
                        content=str(hasil_tool),
                        tool_call_id=tool_call["id"]
                    )
                )

                print("HASIL TOOL:", hasil_tool, flush=True)
                print("JUMLAH TOOL CALL:", len(response.tool_calls), flush=True)

            # Kirim hasil tool kembali ke Gemini
            waktu_mulai = time.time()

            response = client_dengan_tools.invoke(
                st.session_state.chat_history
            )

            print(
                f"Waktu respons Gemini lanjutan: "
                f"{time.time() - waktu_mulai:.2f} detik",
                flush=True
            )

            print("TOOL CALL BERIKUTNYA:", response.tool_calls, flush=True)
            um = response.usage_metadata or {}
            print(f"Token lanjutan: input={um.get('input_tokens')} output={um.get('output_tokens')}", flush=True)

            st.session_state.chat_history.append(response)

            putaran += 1

        # Tampilkan jawaban akhir
        if response.tool_calls:
            st.warning(
                "IDEORA belum berhasil menyelesaikan analisis. "
                "Silakan coba pertanyaan yang lebih spesifik."
            )
        else:
            with st.chat_message("assistant"):
                st.markdown(extract_text(response.content))

    except Exception as e:
        st.error(f"Terjadi kesalahan saat menghubungi Gemini: {e}")

