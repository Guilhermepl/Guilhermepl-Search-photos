from __future__ import annotations

from typing import Any, Dict, List

import chromadb
from chromadb import QueryResult
from chromadb.api.models.Collection import Collection

_client = chromadb.PersistentClient(path="chroma_db")
_COLLECTION_PREFIX = "images_"


def get_collection(model_key: str) -> Collection:
    """
    Retorna (ou cria) a collection de imagens associadas a um modelo específico.
    """
    name = f"{_COLLECTION_PREFIX}{model_key}"
    return _client.get_or_create_collection(name=name)


def index_image(
    model_key: str,
    image_id: str,
    embedding: List[float],
    metadata: Dict[str, Any],
) -> None:
    """
    Adiciona uma imagem ao índice vetorial do modelo indicado.
    """
    collection = get_collection(model_key)
    collection.add(
        ids=[image_id],
        embeddings=[embedding],
        metadatas=[metadata],
    )


def search_by_embedding(
    model_key: str,
    query_embedding: List[float],
    n_results: int = 9,
) -> dict[str, list[list[Any]]] | QueryResult:
    """
    Busca no índice do modelo especificado usando o embedding de consulta.
    """
    collection = get_collection(model_key)
    count = collection.count()
    if count == 0:
        return {"ids": [[]], "metadatas": [[]], "distances": [[]]}

    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(n_results, count),
    )
    return result


def reset_collection(model_key: str) -> None:
    """
    Remove a collection de um modelo específico.
    """
    name = f"{_COLLECTION_PREFIX}{model_key}"
    try:
        _client.delete_collection(name=name)
    except Exception:
        pass


def reset_all_collections(model_keys: List[str]) -> None:
    """
    Remove todas as collections dos modelos informados.
    """
    for mk in model_keys:
        reset_collection(mk)


def list_all_images(model_key: str) -> List[Dict[str, Any]]:
    """
    Retorna lista de ‘ids’ + metadados de todas as imagens de um modelo.
    """
    collection = get_collection(model_key)
    data = collection.get(include=["metadatas", "ids"])
    ids = data.get("ids", [])
    metas = data.get("metadatas", [])
    items: List[Dict[str, Any]] = []

    for img_id, meta in zip(ids, metas):
        items.append({"id": img_id, "metadata": meta})
    return items
