import logging
from typing import List, Dict

from src.models.base import BaseEmbeddingExtractor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class QwenEmbeddingExtractor(BaseEmbeddingExtractor):
    """Embedding extractor for Qwen models."""

    def generate_text_with_hidden_states(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int,
        last_tokens_window: int = 0,
        enable_thinking: bool = True,
        return_text: bool = False,
    ):
        return super().generate_text_with_hidden_states(
            messages,
            max_new_tokens,
            last_tokens_window=last_tokens_window,
            return_text=return_text,
            enable_thinking=enable_thinking,
        )