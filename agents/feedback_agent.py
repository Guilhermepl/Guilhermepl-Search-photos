from __future__ import annotations

from collections import defaultdict
import math

from .environment import ImageSearchEnvironment


class FeedbackAgent:
    """
    Agente de aprendizagem simples:
    - acumula contagem de cliques por imagem
    - registra eventos de feedback no ambiente
    - fornece 'boost' de utilidade baseado no número de cliques
    """

    def __init__(self, env: ImageSearchEnvironment):
        self.env = env
        self.click_counts = defaultdict(int)

    def perceive_feedback(self, query: str, image_id: str, base_score: float) -> None:
        self.click_counts[image_id] += 1
        self.env.log_feedback(query, image_id, base_score)

    def get_boost(self, image_id: str) -> float:
        c = self.click_counts[image_id]
        if c == 0:
            return 0.0
        return math.log(1 + c) / 10.0
