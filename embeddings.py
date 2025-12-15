from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import List

import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
from transformers import CLIPModel, CLIPProcessor

MODEL_EN = "openai/clip-vit-base-patch32"
MODEL_MULTI = "sentence-transformers/clip-ViT-B-32-multilingual-v1"

MODEL_KEY_EN = "clip_en"
MODEL_KEY_MULTI = "clip_multi"

MODEL_KEYS = [MODEL_KEY_EN, MODEL_KEY_MULTI]

AVAILABLE_MODELS = {
    MODEL_KEY_EN: "CLIP (inglês) – openai/clip-vit-base-patch32",
    MODEL_KEY_MULTI: "CLIP Multilíngue – clip-ViT-B-32-multilingual-v1",
}


def _load_category_labels_from_env() -> list[str]:
    """
    Lê GPHOTOS_CATEGORY_LABELS, se houver.

    Formatos aceitos:
      - JSON: '["person", "animal", "food"]'
      - CSV simples: 'person,animal,food'

    Se vier vazio ou inválido, retorna lista vazia.
    """
    raw = os.getenv("GPHOTOS_CATEGORY_LABELS", "").strip()
    if not raw:
        return []

    try:
        val = json.loads(raw)
        if isinstance(val, list):
            return [str(x).strip() for x in val if str(x).strip()]
    except Exception:
        pass

    parts = [p.strip() for p in raw.split(",")]
    return [p for p in parts if p]


CATEGORY_LABELS: list[str] = _load_category_labels_from_env()
USE_AUTO_CATEGORY: bool = len(CATEGORY_LABELS) >= 2


@lru_cache(maxsize=1)
def get_en_model_and_processor() -> tuple:
    """
    Carrega o CLIP inglês (openai/clip-vit-base-patch32) – usado
    tanto para imagens (sempre) quanto para texto no modo 'clip_en'.
    """
    model = CLIPModel.from_pretrained(MODEL_EN)
    processor = CLIPProcessor.from_pretrained(MODEL_EN)
    model.eval()
    return model, processor


@lru_cache(maxsize=1)
def get_multi_model() -> SentenceTransformer:
    """
    Carrega o modelo CLIP multilíngue via sentence-transformers.

    Importante: este modelo é usado APENAS para TEXTO, pois ele
    produz embeddings de texto alinhado ao espaço do CLIP ViT-B/32.
    As imagens continuam a ser embedadas pelo CLIP original.
    """
    model = SentenceTransformer(MODEL_MULTI)
    return model


def _l2_normalize_torch(vec: torch.Tensor) -> torch.Tensor:
    return vec / vec.norm(p=2, dim=-1, keepdim=True)


def embed_image(image_path: str | Path) -> List[float]:
    """
    Gera embedding L2-normalizado para uma imagem.
    """
    image_path = Path(image_path)
    image = Image.open(image_path).convert("RGB")

    model, processor = get_en_model_and_processor()
    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        image_embeds = model.get_image_features(**inputs)

    image_embeds = _l2_normalize_torch(image_embeds)
    return image_embeds[0].tolist()


def embed_text(text: str, model_key: str) -> List[float]:
    """
    Gera embedding L2-normalizado para um texto.

    - clip_en    -> encoder de texto do CLIP original
    - clip_multi -> encoder de texto multilíngue (sentence-transformers),
                   alinhado ao mesmo espaço da imagem CLIP.
    """
    if model_key == MODEL_KEY_EN:
        model, processor = get_en_model_and_processor()
        inputs = processor(text=[text], return_tensors="pt",
                           padding=True, truncation=True)
        with torch.no_grad():
            text_embeds = model.get_text_features(**inputs)
        text_embeds = _l2_normalize_torch(text_embeds)
        return text_embeds[0].tolist()

    if model_key == MODEL_KEY_MULTI:
        model = get_multi_model()
        emb = model.encode(
            [text],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0]
        return emb.astype(float).tolist()

    raise ValueError(f"Modelo de texto desconhecido: {model_key}")


def classify_image_category(image_path: str | Path) -> str | None:
    """
    Classificação grosseira de categoria via CLIP inglês.

    - Se USE_AUTO_CATEGORY=False ou CATEGORY_LABELS vazio, retorna None.
    - SENÃO: compara "a photo of <label>" para cada label em CATEGORY_LABELS.
    """
    if not USE_AUTO_CATEGORY or not CATEGORY_LABELS:
        return None

    model, processor = get_en_model_and_processor()

    image_path = Path(image_path)
    image = Image.open(image_path).convert("RGB")

    img_inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        img_emb = model.get_image_features(**img_inputs)
    img_emb = _l2_normalize_torch(img_emb)[0].cpu().numpy()

    prompts = [f"a photo of {label}" for label in CATEGORY_LABELS]
    txt_inputs = processor(text=prompts, return_tensors="pt",
                           padding=True, truncation=True)
    with torch.no_grad():
        txt_emb = model.get_text_features(**txt_inputs)
    txt_emb = _l2_normalize_torch(txt_emb).cpu().numpy()

    sims = txt_emb @ img_emb
    best_idx = int(torch.from_numpy(sims).argmax().item())
    return CATEGORY_LABELS[best_idx]
