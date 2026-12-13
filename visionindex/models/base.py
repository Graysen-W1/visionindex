# Copyright 2026 Graysen Wargo
# Licensed under the Apache License, Version 2.0

"""
VisionIndex — Abstract model interface.

All model backends (Ollama, HuggingFace, vLLM) implement this interface.
VisionIndex doesn't care which backend you use — it just calls these methods.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class BaseVisionModel(ABC):
    """Interface for vision-capable models used in extraction."""

    @abstractmethod
    async def extract_page(self, image_base64: str, prompt: str) -> str:
        """
        Send a page image to the vision model and get structured output.

        Args:
            image_base64: base64-encoded PNG image of the page
            prompt: extraction prompt (what to look for)

        Returns:
            Raw model response (typically DocTags or JSON)
        """
        pass

    @abstractmethod
    async def is_available(self) -> bool:
        """Check if the model is loaded and ready."""
        pass


class BaseReasoningModel(ABC):
    """Interface for reasoning models used at query time."""

    @abstractmethod
    async def reason(
        self,
        query: str,
        context: str,
        images: Optional[List[str]] = None,
        json_mode: bool = False,
    ) -> str:
        """
        Reason over extracted data and/or page images to answer a query.

        Args:
            query: user's question
            context: extracted page data as text/JSON
            images: optional page images (base64) for visual reasoning
            json_mode: if True, force JSON output

        Returns:
            Model response (text or JSON)
        """
        pass

    @abstractmethod
    async def select_nodes(self, query: str, tree_summary: str) -> List[str]:
        """
        Given a query and a tree summary, select relevant node IDs.

        Args:
            query: user's question
            tree_summary: JSON representation of tree nodes with titles/summaries

        Returns:
            List of selected node_id strings
        """
        pass

    @abstractmethod
    async def is_available(self) -> bool:
        """Check if the model is loaded and ready."""
        pass
