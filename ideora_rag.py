"""
IDEORA - Retrieval-Augmented Generation (RAG).
Tahap awal: ekstraksi teks dan metadata dokumen PDF.
"""

from pathlib import Path
import pymupdf


BASE_DIR = Path(__file__).resolve().parent
DOCUMENT_DIR = BASE_DIR / "documents"

# Nama dokumen: (halaman awal, selisih nomor halaman)
DOC_RULES = {
    "Petunjuk Teknis Seminar Proposal.pdf": (5, 3),
    "Petunjuk Teknis Tugas Akhir (Skripsi).pdf": (5, 1),
    "Petunjuk Teknis Tugas Akhir (Artikel Ilmiah).pdf": (9, 0),
}


def load_documents(folder=DOCUMENT_DIR):
    """Membaca seluruh PDF dan mengekstrak teks per halaman."""

    folder = Path(folder)

    if not folder.is_dir():
        raise FileNotFoundError(
            f"Folder dokumen tidak ditemukan: {folder}"
        )

    files = sorted(folder.glob("*.pdf"))

    if not files:
        raise FileNotFoundError(
            f"Tidak ada file PDF di {folder}"
        )

    pages = []

    for file in files:
        with pymupdf.open(file) as doc:

            for page_number, page in enumerate(doc, start=1):

                text = page.get_text(
                    "text", sort=True
                ).strip()

                pages.append({
                    "dokumen": file.name,
                    "halaman_pdf": page_number,
                    "teks": text,
                })

    return pages

def make_chunks(pages, chunk_size=220, overlap=80):
    """Membagi teks dokumen menjadi chunk dengan overlap."""

    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Ukuran chunk atau overlap tidak valid.")

    chunks = []

    for name in dict.fromkeys(p["dokumen"] for p in pages):

        start_page, offset = DOC_RULES.get(name, (1, None))

        words = []

        # Mengumpulkan kata beserta nomor halaman asal
        for p in pages:

            if (
                p["dokumen"] != name
                or p["halaman_pdf"] < start_page
            ):
                continue

            number = p["halaman_pdf"]

            lines = [
                line.strip()
                for line in p["teks"].splitlines()
                if line.strip()
            ]

            # Menghapus footer nomor halaman
            if offset is not None and lines:

                printed = number - offset

                if offset == 0:
                    footer = (
                        f"Panduan Artikel Ilmiah: "
                        f"Tugas Akhir IF - {printed}"
                    )
                else:
                    footer = str(printed)

                if lines[-1] == footer:
                    lines.pop()

            words.extend(
                (word, number)
                for word in " ".join(lines).split()
            )

        # Menentukan jarak pergeseran chunk
        step = chunk_size - overlap

        for number, start in enumerate(
            range(0, len(words), step),
            start=1
        ):

            window = words[start:start + chunk_size]

            source_pages = sorted({
                page for _, page in window
            })

            chunks.append({
                "id": f"{name}#{number}",
                "dokumen": name,
                "halaman_pdf": source_pages,
                "halaman_cetak": [
                    page - offset for page in source_pages
                ] if offset is not None else [],
                "teks": " ".join(
                    word for word, _ in window
                )
            })

            if start + chunk_size >= len(words):
                break

    return chunks

if __name__ == "__main__":

    pages = load_documents()

    for file in sorted(DOCUMENT_DIR.glob("*.pdf")):

        items = [
            p for p in pages
            if p["dokumen"] == file.name
        ]

        low = [
            p["halaman_pdf"] for p in items
            if len(p["teks"]) < 100
        ]

        print(f"\nDokumen: {file.name}")
        print("Jumlah halaman:", len(items))
        print("Halaman dengan teks < 100 karakter:", low)

    print("\nTotal halaman:", len(pages))

    # Contoh hasil ekstraksi halaman 8 panduan sempro
    for p in pages:
        if (
            p["dokumen"] == "Petunjuk Teknis Seminar Proposal.pdf"
            and p["halaman_pdf"] == 8
        ):
            print("\n=== CONTOH HASIL EKSTRAKSI ===")
            print(p["teks"][:700])

    chunks = make_chunks(pages)

    print("\n=== HASIL CHUNKING ===")
    print("Total chunk:", len(chunks))

    for file in sorted(DOCUMENT_DIR.glob("*.pdf")):

        jumlah = sum(
            1 for c in chunks
            if c["dokumen"] == file.name
        )

        print(f"{file.name}: {jumlah} chunk")

    print("\n=== UJI CHUNK LINTAS HALAMAN ===")

    for chunk in chunks:

        if (
            "Prosedur Pendaftaran Seminar Proposal Skripsi"
            in chunk["teks"]
            and "portal SALAM" in chunk["teks"]
        ):

            print("ID:", chunk["id"])
            print("Halaman PDF:", chunk["halaman_pdf"])
            print("Halaman cetak:", chunk["halaman_cetak"])
            print("Teks:", chunk["teks"])