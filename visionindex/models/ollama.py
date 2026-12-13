# Copyright 2026 Graysen Wargo
# Licensed under the Apache License, Version 2.0

"""
VisionIndex — Ollama model backend.

Connects to a local Ollama instance for both extraction and reasoning.
Supports any Ollama model with vision capabilities.
"""

import json
from typing import Any, Dict, List, Optional

import httpx

from visionindex.models.base import BaseVisionModel, BaseReasoningModel


class OllamaVisionModel(BaseVisionModel):
    """Vision model via Ollama API."""

    def __init__(self, model_name: str, base_url: str = "http://localhost:11434", timeout: int = 120):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    async def extract_page(self, image_base64: str, prompt: str) -> str:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model_name,
                    "prompt": prompt,
                    "images": [image_base64],
                    "stream": False,
                    "options": {"temperature": 0.0, "num_ctx": 8192},
                },
            )
            response.raise_for_status()
            return response.json().get("response", "")

    async def is_available(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                models = [m["name"] for m in response.json().get("models", [])]
                return self.model_name in models or any(self.model_name in m for m in models)
        except Exception:
            return False


class OllamaReasoningModel(BaseReasoningModel):
    """Reasoning model via Ollama API."""

    def __init__(self, model_name: str, base_url: str = "http://localhost:11434", timeout: int = 180):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    async def reason(
        self,
        query: str,
        context: str,
        images: Optional[List[str]] = None,
        json_mode: bool = False,
    ) -> str:
        payload = {
            "model": self.model_name,
            "prompt": f"{context}\n\nQuery: {query}",
            "stream": False,
            "options": {"temperature": 0.0, "num_ctx": 32768},
        }
        if images:
            payload["images"] = images
        if json_mode:
            payload["format"] = "json"

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url}/api/generate",
                json=payload,
            )
            response.raise_for_status()
            return response.json().get("response", "")

    async def select_nodes(self, query: str, tree_summary: str) -> List[str]:
        prompt = f"""You are a document navigation expert. Given a query and a document's
section tree, select the node IDs most likely to contain the answer.

Query: {query}

Document sections:
{tree_summary}

Return ONLY a JSON array of node_id strings. Example: ["0001", "0003"]
Select at most 10 nodes. Be thorough — include sections that might be relevant.
Return the JSON array, no other text."""

        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0, "num_ctx": 8192},
        }

        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                f"{self.base_url}/api/generate",
                json=payload,
            )
            response.raise_for_status()
            raw = response.json().get("response", "[]")

        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(n) for n in parsed]
            elif isinstance(parsed, dict):
                for key in parsed:
                    if isinstance(parsed[key], list):
                        return [str(n) for n in parsed[key]]
            return []
        except json.JSONDecodeError:
            return []

    async def is_available(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                models = [m["name"] for m in response.json().get("models", [])]
                return self.model_name in models or any(self.model_name in m for m in models)
        except Exception:
            return False
