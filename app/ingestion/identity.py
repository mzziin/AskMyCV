import hashlib
import json

from pathlib import Path


def generate_document_id(file_path: str | Path) -> str:

    return hashlib.sha256(
        Path(file_path).read_bytes()
    ).hexdigest()


def generate_index_fingerprint(
    document_id: str,
    model_name: str,
    chunk_size: int,
    chunk_overlap: int,
    index_version: str
) -> str:

    configuration = {
        "document_id": document_id,
        "embedding_model": model_name,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "index_version": index_version
    }

    serialized = json.dumps(
        configuration,
        sort_keys=True
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()