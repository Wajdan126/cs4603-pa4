from __future__ import annotations

from config import get_settings

TEXT_COLUMN = "chunk_to_embed"
CITATION_COLUMNS = ["chunk_id", "chunk_to_retrieve", "source", "page"]


def get_vector_store():
    from databricks_langchain.vectorstores import DatabricksVectorSearch

    settings = get_settings()
    if not settings["vs_index"]:
        raise OSError("Missing VECTOR_SEARCH_INDEX in environment.")

    return DatabricksVectorSearch(
        index_name=settings["vs_index"],
        columns=CITATION_COLUMNS,
    )


def get_retriever(k: int = 4):
    return get_vector_store().as_retriever(search_kwargs={"k": k})