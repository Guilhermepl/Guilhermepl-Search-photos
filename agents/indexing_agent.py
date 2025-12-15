from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from embeddings import embed_image, classify_image_category
from vector_store import index_image


class IndexingAgent:
    """
    Agente indexador:
    - recebe novas imagens
    - salva no disco
    - gera embeddings em um ou mais modelos
    - define categoria (CSV ou automática, dependendo de quem chamou)
    """

    def __init__(self, images_dir: Path, model_keys: List[str]):
        self.images_dir = images_dir
        self.model_keys = model_keys

    def index_image_file(
        self,
        file_name: str,
        file_bytes: bytes,
        category: str | None = None,
    ) -> Dict[str, Any]:
        """
        Salva o arquivo, gera embeddings e indexa nos modelos informados.

        Se 'category' for None, tenta classificação automática (se habilitada).
        """
        suffix = Path(file_name).suffix.lower() or ".jpg"
        safe_name = file_name.replace(" ", "_")
        if not safe_name.lower().endswith((".jpg", ".jpeg", ".png")):
            safe_name = safe_name + suffix

        save_path = self.images_dir / safe_name

        with open(save_path, "wb") as f:
            f.write(file_bytes)

        cat = category
        if not cat:
            auto_cat = classify_image_category(save_path)
            if auto_cat:
                cat = auto_cat

        metadata: Dict[str, Any] = {
            "path": str(save_path),
            "original_name": file_name,
        }
        if cat:
            metadata["category"] = cat

        image_id = safe_name

        for mk in self.model_keys:
            emb = embed_image(save_path)
            index_image(model_key=mk, image_id=image_id, embedding=emb, metadata=metadata)

        return {"id": image_id, "metadata": metadata, "models": self.model_keys}
