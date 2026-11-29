"""OpenAI-compatible tool-calling agent for PDF questions."""

from __future__ import annotations

import json
import os
from typing import Any

from openai import OpenAI

from doc_qa.document import PdfDocument

MAX_TOOL_ROUNDS = 3

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_pdf",
            "description": "Find relevant passages in the PDF for a specific question.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Question or search terms"},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_pdf",
            "description": "Create a concise extractive summary of the whole PDF.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sentence_limit": {
                        "type": "integer",
                        "description": "Maximum number of sentences to include",
                    },
                },
                "additionalProperties": False,
            },
        },
    },
]


class DocumentQAAgent:
    def __init__(self, document: PdfDocument, client: Any | None = None, model: str | None = None):
        self.document = document
        self.client = client or OpenAI(
            base_url=os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1"),
            api_key=os.getenv("OPENAI_API_KEY", "ollama"),
        )
        self.model = model or os.getenv("OPENAI_MODEL", "qwen3:4b")
        self.tool_calls: list[str] = []

    def answer(self, question: str) -> str:
        messages = [
            {
                "role": "system",
                "content": (
                    "You answer questions using only the supplied PDF tool results. "
                    "Choose search_pdf for a specific question and summarize_pdf for "
                    "requests to summarize or overview the document. Cite every factual "
                    "claim with its page as [p. N]. If the PDF does not support an answer, "
                    "say you could not find it; do not guess."
                ),
            },
            {"role": "user", "content": question},
        ]

        for _ in range(MAX_TOOL_ROUNDS):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
            )
            message = response.choices[0].message
            if not message.tool_calls:
                return message.content or ""

            messages.append(message)
            for tool_call in message.tool_calls:
                try:
                    arguments = json.loads(tool_call.function.arguments or "{}")
                    self.tool_calls.append(tool_call.function.name)
                    result = self._run_tool(tool_call.function.name, arguments)
                except (ValueError, TypeError, KeyError) as error:
                    result = {"error": str(error)}
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(result, ensure_ascii=True),
                    }
                )

        raise RuntimeError(f"Agent exceeded the limit of {MAX_TOOL_ROUNDS} tool rounds.")

    def _run_tool(self, name: str, arguments: dict[str, Any]) -> object:
        if name == "search_pdf":
            query = arguments.get("query")
            if not isinstance(query, str) or not query.strip():
                raise ValueError("search_pdf requires a non-empty query.")
            return self.document.search(query)
        if name == "summarize_pdf":
            limit = arguments.get("sentence_limit", 8)
            if not isinstance(limit, int) or isinstance(limit, bool):
                raise ValueError("sentence_limit must be an integer.")
            return self.document.summarize(sentence_limit=limit)
        raise ValueError(f"Unknown tool: {name}")
