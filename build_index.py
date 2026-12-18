import os
import json
import time
import numpy as np

from google import genai
from google.genai import types
from ideora_rag import BASE_DIR, load_documents, make_chunks


EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_DIMENSION = 768
BATCH_SIZE = 10

INDEX_DIR = BASE_DIR / "rag_index"
INDEX_PATH = INDEX_DIR / "rag_index.npz"
CHECKPOINT_PATH = INDEX_DIR / "checkpoint.npz"


def get_client():
    """Membuat client Gemini menggunakan API key dari .env."""

    env_path = BASE_DIR / ".env"

    if env_path.exists():
        for line in env_path.read_text(
            encoding="utf-8"
        ).splitlines():

            line = line.strip()

            if line and not line.startswith("#") and "=" in line:

                key, value = line.split("=", 1)

                os.environ.setdefault(
                    key.strip(),
                    value.strip().strip('"').strip("'")
                )

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError("GEMINI_API_KEY belum ditemukan.")

    return genai.Client(api_key=api_key)


def embed_batch(client, chunks):
    """Menghasilkan satu embedding untuk setiap chunk."""

    contents = [
        types.Content(
            parts=[
                types.Part.from_text(
                    text=f"title: {c['dokumen']} | text: {c['teks']}"
                )
            ]
        )
        for c in chunks
    ]

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=contents,
        config=types.EmbedContentConfig(
            output_dimensionality=EMBEDDING_DIMENSION
        )
    )

    vectors = np.array(
        [e.values for e in response.embeddings],
        dtype=np.float32
    )

    expected_shape = (
        len(chunks),
        EMBEDDING_DIMENSION
    )

    if vectors.shape != expected_shape:
        raise ValueError(
            f"Dimensi tidak sesuai: {vectors.shape}, "
            f"seharusnya {expected_shape}"
        )

    if not np.isfinite(vectors).all():
        raise ValueError("Terdapat embedding tidak valid.")

    if np.any(np.linalg.norm(vectors, axis=1) == 0):
        raise ValueError("Terdapat vektor nol.")

    return vectors


def save_index(path, vectors, metadata):
    """Menyimpan vektor dan metadata dalam satu file."""

    temp_path = path.with_suffix(".tmp.npz")

    np.savez_compressed(
        temp_path,
        vectors=vectors,
        metadata=json.dumps(
            metadata,
            ensure_ascii=False
        )
    )

    temp_path.replace(path)


def load_index(path, metadata):
    """Membaca indeks yang sudah tersimpan."""

    with np.load(path, allow_pickle=False) as data:

        saved_metadata = json.loads(
            data["metadata"].item()
        )

        if saved_metadata != metadata:
            raise ValueError(
                f"Metadata {path.name} berbeda "
                "dengan dokumen atau konfigurasi saat ini."
            )

        vectors = data["vectors"]

    if (
        vectors.ndim != 2
        or vectors.shape[1] != EMBEDDING_DIMENSION
        or len(vectors) > len(metadata["chunks"])
        or not np.isfinite(vectors).all()
        or np.any(np.linalg.norm(vectors, axis=1) == 0)
    ):
        raise ValueError("Data indeks tidak valid.")

    return vectors


def build_index():

    INDEX_DIR.mkdir(exist_ok=True)

    pages = load_documents()
    chunks = make_chunks(pages)

    if not chunks:
        raise ValueError("Tidak ada chunk untuk diproses.")

    metadata = {
        "model": EMBEDDING_MODEL,
        "dimension": EMBEDDING_DIMENSION,
        "chunks": chunks
    }

    print("Total chunk:", len(chunks))

    # Menggunakan kembali indeks jika sudah selesai
    if INDEX_PATH.exists():

        vectors = load_index(INDEX_PATH, metadata)

        if len(vectors) != len(chunks):
            raise ValueError("Indeks belum lengkap.")

        print("Indeks sudah tersedia.")
        print("Dimensi matriks:", vectors.shape)

        return

    # Melanjutkan proses jika ada checkpoint
    if CHECKPOINT_PATH.exists():

        vectors = load_index(
            CHECKPOINT_PATH,
            metadata
        )

        print("Melanjutkan dari chunk:", len(vectors))

    else:
        vectors = np.empty(
            (0, EMBEDDING_DIMENSION),
            dtype=np.float32
        )

    client = get_client()
    start_time = time.perf_counter()

    for start in range(
        len(vectors),
        len(chunks),
        BATCH_SIZE
    ):

        batch = chunks[start:start + BATCH_SIZE]

        batch_start = time.perf_counter()

        new_vectors = embed_batch(client, batch)

        vectors = np.vstack([
            vectors,
            new_vectors
        ])

        save_index(
            CHECKPOINT_PATH,
            vectors,
            metadata
        )

        elapsed = time.perf_counter() - batch_start

        print(
            f"Progres: {len(vectors)}/{len(chunks)} "
            f"| Waktu batch: {elapsed:.2f} detik"
        )

    # Checkpoint lengkap dipindahkan menjadi indeks final
    if len(vectors) != len(chunks):
        raise ValueError("Jumlah vektor tidak sesuai.")

    CHECKPOINT_PATH.replace(INDEX_PATH)

    total_time = time.perf_counter() - start_time

    print("\n=== INDEX BUILD SUCCESS ===")
    print("Model:", EMBEDDING_MODEL)
    print("Jumlah chunk:", len(chunks))
    print("Dimensi matriks:", vectors.shape)
    print("Tipe data:", vectors.dtype)
    print("Waktu proses:", round(total_time, 2), "detik")
    print("File:", INDEX_PATH)


if __name__ == "__main__":
    build_index()