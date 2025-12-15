from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List
import time

from vector_store import list_all_images, get_collection


@dataclass
class FeedbackEvent:
    query: str
    image_id: str
    base_score: float
    timestamp: float


@dataclass
class ImageSearchEnvironment:
    """
    Ambiente compartilhado:
    - mantém log de feedback
    - pode expor estado do índice (tamanho etc.) para futuros agentes
    """
    default_model_key: str = "clip_en"
    feedback_log: List[FeedbackEvent] = field(default_factory=list)

    def log_feedback(self, query: str, image_id: str, base_score: float) -> None:
        event = FeedbackEvent(
            query=query,
            image_id=image_id,
            base_score=base_score,
            timestamp=time.time(),
        )
        self.feedback_log.append(event)

    def get_collection_size(self, model_key: str | None = None) -> int:
        mk = model_key or self.default_model_key
        col = get_collection(mk)
        return col.count()

    def get_all_images(self, model_key: str | None = None) -> List[Dict[str, Any]]:
        mk = model_key or self.default_model_key
        return list_all_images(mk)
