from functools import lru_cache

import numpy as np

from google.genai import types

from ideora_rag import (
    load_documents,
    make_chunks
)

from build_index import (
    get_client,
    load_index,
    INDEX_PATH,
    EMBEDDING_MODEL,
    EMBEDDING_DIMENSION
)


@lru_cache(maxsize=1)
def load_search_index():
    """Membaca indeks dan metadata untuk retrieval."""

    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            "Indeks belum tersedia. Jalankan build_index.py."
        )

    chunks = make_chunks(load_documents())

    metadata = {
        "model": EMBEDDING_MODEL,
        "dimension": EMBEDDING_DIMENSION,
        "chunks": chunks
    }

    vectors = load_index(INDEX_PATH, metadata)

    if len(vectors) != len(chunks) or not chunks:
        raise ValueError("Indeks belum lengkap.")

    # Normalisasi seluruh vektor dokumen
    norms = np.linalg.norm(
        vectors,
        axis=1,
        keepdims=True
    )

    vectors = vectors / norms

    return vectors, chunks


def embed_query(client, query):
    """Mengubah pertanyaan menjadi vektor."""

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=(
            f"task: question answering | query: {query}"
        ),
        config=types.EmbedContentConfig(
            output_dimensionality=EMBEDDING_DIMENSION
        )
    )

    vector = np.array(
        response.embeddings[0].values,
        dtype=np.float32
    )

    if vector.shape != (EMBEDDING_DIMENSION,):
        raise ValueError("Dimensi query tidak sesuai.")

    if not np.isfinite(vector).all():
        raise ValueError("Vektor query tidak valid.")

    norm = np.linalg.norm(vector)

    if norm == 0:
        raise ValueError("Query menghasilkan vektor nol.")

    return vector / norm


def retrieve(
    query,
    top_k=3,
    min_score=0.60,
    include_neighbors=True,
    client=None
):
    """Mencari chunk yang relevan dengan query."""

    query = query.strip()

    if not query:
        raise ValueError("Pertanyaan tidak boleh kosong.")

    if top_k < 1:
        raise ValueError("top_k minimal 1.")

    if not -1 <= min_score <= 1:
        raise ValueError("min_score harus antara -1 dan 1.")

    vectors, chunks = load_search_index()

    if client is None:
        client = get_client()

    query_vector = embed_query(client, query)

    scores = np.clip(
        vectors @ query_vector,
        -1.0,
        1.0
    )

    # Ranking dan penyaringan berdasarkan threshold
    indices = [
        int(idx)
        for idx in np.argsort(scores)[::-1]
        if scores[idx] >= min_score
    ][:top_k]

    # Tidak ada hasil yang memenuhi threshold
    if not indices:
        return []

    primary_indices = set(indices)

    # Memperluas konteks hasil peringkat pertama
    if include_neighbors:

        best_idx = indices[0]

        for neighbor in [best_idx - 1, best_idx + 1]:

            if 0 <= neighbor < len(chunks):

                same_document = (
                    chunks[neighbor]["dokumen"]
                    == chunks[best_idx]["dokumen"]
                )

                if same_document and neighbor not in indices:
                    indices.append(neighbor)

    results = []

    for idx in indices:

        results.append({
            **chunks[idx],
            "score": float(scores[idx]),
            "jenis": (
                "utama"
                if idx in primary_indices
                else "konteks_tambahan"
            )
        })

    return results

if __name__ == "__main__":

    import time

    client = get_client()

    questions = [
    "Apa saja syarat mengikuti seminar proposal?",
    "Berapa batas waktu revisi setelah sempro?",
    "Bagaimana prosedur sidang artikel ilmiah?",
    "Berapa harga tiket pesawat Bandung ke Bali?",
    "Apa persyaratan mengikuti sidang munaqosyah skripsi?",
    "Kapan jadwal seminar proposal Januari 2027?"
    ]

    for question in questions:

        print("\n" + "=" * 50)
        print("Pertanyaan:", question)

        mulai = time.perf_counter()

        results = retrieve(
            question,
            top_k=3,
            client=client
        )

        elapsed = time.perf_counter() - mulai

        print(f"Waktu retrieval: {elapsed:.2f} detik")

        print("Jumlah hasil:", len(results))

        if not results:
            print(
                "Tidak ditemukan chunk yang memenuhi "
                "threshold similarity."
            )
            continue
        for i, result in enumerate(results, start=1):

            print(f"\nHASIL #{i}")
            print("ID:", result["id"])
            print("Score:", round(result["score"], 4))
            print("Dokumen:", result["dokumen"])
            print("Halaman PDF:", result["halaman_pdf"])
            print("Halaman cetak:", result["halaman_cetak"])
            print("Teks:", result["teks"][:350])
            print("Jenis:", result["jenis"])