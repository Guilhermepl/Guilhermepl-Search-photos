from __future__ import annotations

import sys

from pathlib import Path

import pandas as pd

from embeddings import embed_image, classify_image_category, MODEL_KEYS
from vector_store import reset_all_collections, index_image

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
DATASET_PATH = BASE_DIR / "data" / "datasets" / "dataset_imagens.csv"
IMAGES_DIR = BASE_DIR / "data" / "images"


def main() -> None:
    print(">>> Construindo índices vetoriais para todos os modelos...")
    reset_all_collections(MODEL_KEYS)

    df = pd.read_csv(DATASET_PATH)

    total_indexed = {mk: 0 for mk in MODEL_KEYS}

    for _, row in df.iterrows():
        img_id = str(row["id_imagem"])
        file_rel = str(row["arquivo"])
        img_path = IMAGES_DIR / file_rel

        if not img_path.exists():
            print(f"[WARN] Arquivo não encontrado: {img_path}")
            continue

        csv_cat = row.get("categoria") if "categoria" in df.columns else None
        cat = str(csv_cat).strip() if csv_cat and str(csv_cat).strip() else None

        if not cat:
            auto_cat = classify_image_category(img_path)
            if auto_cat:
                cat = auto_cat

        metadata = {
            "path": str(img_path),
            "original_name": row.get("descricao_curta", file_rel),
        }
        if cat:
            metadata["category"] = cat

        for mk in MODEL_KEYS:
            emb = embed_image(img_path)
            index_image(model_key=mk, image_id=img_id, embedding=emb, metadata=metadata)
            total_indexed[mk] += 1

    print(">>> Indexação concluída.")
    for mk, cnt in total_indexed.items():
        print(f"  - Modelo {mk}: {cnt} imagens indexadas")


if __name__ == "__main__":
    main()
