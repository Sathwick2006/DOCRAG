"""RAG state definition for LangGraph"""

from typing import List
from pydantic import BaseModel
from langchain.schema import Document

class RAGstate(BaseModel):
    """state object for RAG workflow"""

    question: str
    retrieved_docs: List[Document] = []
    answer: str = ""