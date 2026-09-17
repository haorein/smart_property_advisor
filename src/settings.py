import os

import google.genai.types as genai_types
from llama_index.core import Settings
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.llms.google_genai import GoogleGenAI


def init_settings():
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("GOOGLE_API_KEY is missing in environment variables")
    embedding_model = os.getenv("EMBEDDING_MODEL") or "gemini-embedding-001"
    if embedding_model in {
        "text-embedding-004",
        "text-embedding-005",
        "models/text-embedding-004",
        "models/text-embedding-005",
    }:
        embedding_model = "gemini-embedding-001"
    Settings.llm = GoogleGenAI(
        model=os.getenv("MODEL") or "gemini-2.5-flash",
        # Keep event payload JSON-serializable for llama_deploy streaming.
        generation_config=genai_types.GenerateContentConfig(
            thinking_config=genai_types.ThinkingConfig(
                include_thoughts=False,
                thinking_budget=0,
            )
        ),
    )
    Settings.embed_model = GoogleGenAIEmbedding(
        model_name=embedding_model
    )
