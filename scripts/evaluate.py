from __future__ import annotations

import sys

from pathlib import Path

import pandas as pd

from agents.environment import ImageSearchEnvironment
from agents.feedback_agent import FeedbackAgent
from agents.search_agent import SearchAgent
from embeddings import MODEL_KEYS, AVAILABLE_MODELS

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
EVAL_PATH = BASE_DIR / "data" / "eval" / "consultas_teste.csv"


def accuracy_at_k(df_results: pd.DataFrame, k: int) -> float:
    hits = 0
    total = len(df_results)
    for _, row in df_results.iterrows():
        expected = str(row["id_imagem_esperada"])
        returned: list[str] = row["ids_retornados"]
        if expected in returned[:k]:
            hits += 1
    return hits / total if total > 0 else 0.0


def main() -> None:
    env = ImageSearchEnvironment()
    feedback_agent = FeedbackAgent(env)
    search_agent = SearchAgent(env, feedback_agent)

    df_q = pd.read_csv(EVAL_PATH)

    for mk in MODEL_KEYS:
        print(f"\n>>> Avaliando modelo: {AVAILABLE_MODELS[mk]} ({mk})")

        results_rows = []

        for _, row in df_q.iterrows():
            qid = row["id_consulta"]
            query = row["texto_consulta"]
            expected_id = str(row["id_imagem_esperada"])

            search_results = search_agent.search(query, n_results=5, model_key=mk)
            ids_retornados = [r.image_id for r in search_results]

            results_rows.append(
                {
                    "id_consulta": qid,
                    "texto_consulta": query,
                    "id_imagem_esperada": expected_id,
                    "ids_retornados": ids_retornados,
                }
            )

        df_results = pd.DataFrame(results_rows)

        acc1 = accuracy_at_k(df_results, k=1)
        acc3 = accuracy_at_k(df_results, k=3)

        print(f"  accuracy@1 = {acc1:.2f}")
        print(f"  accuracy@3 = {acc3:.2f}")


if __name__ == "__main__":
    main()
