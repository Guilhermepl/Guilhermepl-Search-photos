from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from embeddings import embed_text
from vector_store import search_by_embedding
from .environment import ImageSearchEnvironment
from .feedback_agent import FeedbackAgent


@dataclass
class SearchResult:
    image_id: str
    base_score: float
    feedback_boost: float
    category_boost: float
    utility: float
    metadata: Dict[str, Any]
    model_key: str


class SearchAgent:
    """
    Agente de busca baseado em objetivo + utilidade.

    Objetivo: maximizar U(query, imagem) = base_score + feedback_boost + category_boost
    """

    def __init__(self, env: ImageSearchEnvironment, feedback_agent: FeedbackAgent):
        self.env = env
        self.feedback_agent = feedback_agent

    @staticmethod
    def _target_category_for_query(q: str) -> str | None:
        """
        Heurística simples pra inferir categoria-alvo da query.

        Aqui usamos categorias em português (compatível com o CSV):
          - pessoa, animal, comida, documento, paisagem
        """
        q = q.lower()

        if any(w in q for w in ["comida", "food", "jantar", "almoco", "almoço",
                                "prato", "sobremesa", "bolo", "sorvete"]):
            return "comida"

        if any(w in q for w in ["gato", "cat", "cachorro", "dog", "pet", "animal"]):
            return "animal"

        if any(w in q for w in ["crianca", "criança", "kid", "child", "baby", "bebê",
                                "pessoa", "person", "selfie"]):
            return "pessoa"

        if any(w in q for w in ["boleto", "conta", "documento", "document", "invoice", "bill"]):
            return "documento"

        if any(w in q for w in ["praia", "beach", "montanha", "mountain",
                                "paisagem", "landscape", "natureza", "nature"]):
            return "paisagem"

        return None

    @staticmethod
    def _category_boost_for_result(
        meta: Dict[str, Any],
        target_cat: str | None,
    ) -> float:
        """
        Dá um pequeno bônus se a categoria do metadata bater com a categoria alvo.
        """
        if not target_cat:
            return 0.0
        cat = meta.get("category")
        if not cat:
            return 0.0

        # comparação case-insensitive
        if str(cat).lower() == target_cat.lower():
            return 0.05
        return 0.0

    def search(self, query: str, n_results: int, model_key: str) -> List[SearchResult]:
        """
        Percebe:
          - texto da query
          - escolha de modelo (model_key)

        Age:
          - consulta índice vetorial
          - combina similaridade + feedback + categoria
        """
        text_emb = embed_text(query, model_key)

        raw = search_by_embedding(model_key, text_emb, n_results=n_results)
        ids_list = raw.get("ids", [[]])[0]
        metas_list = raw.get("metadatas", [[]])[0]
        dists_list = raw.get("distances", [[]])[0]

        if not ids_list:
            return []

        target_cat = self._target_category_for_query(query)
        results: List[SearchResult] = []

        for img_id, meta, dist in zip(ids_list, metas_list, dists_list):
            base_score = 1.0 - float(dist)
            feedback_boost = self.feedback_agent.get_boost(img_id)
            category_boost = self._category_boost_for_result(meta, target_cat)
            utility = base_score + feedback_boost + category_boost

            results.append(
                SearchResult(
                    image_id=img_id,
                    base_score=base_score,
                    feedback_boost=feedback_boost,
                    category_boost=category_boost,
                    utility=utility,
                    metadata=meta,
                    model_key=model_key,
                )
            )

        results.sort(key=lambda r: r.utility, reverse=True)
        return results
