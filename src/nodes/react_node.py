"""Langgraph nodes for RAG workflow + ReAct Agent inside generate_content"""

from typing import List, Optional
from src.states.rag_state import RAGstate

from langchain_core.documents import Document
from langchain_core.tools import Tool
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent

# Wikipedia tool
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools.wikipedia.tool import WikipediaQueryRun


class RAGNodes:
    """Contains nodes for RAG workflow"""

    def __init__(self,retriever,llm):
        self.retriever = retriever
        self.llm = llm
        self._agent = None  # Lazy init agent

    def retrieve_docs(self, state:RAGstate) -> RAGstate:
        """Classic retriever node"""
        docs = self.retriever.invoke(state.question)
        return RAGstate(
            question = state.question,
            retrieved_docs=docs
        ) 
    
    ## Build Tools
    def build_tools(self)->List[Tool]:
        """Build retriever + wikipedia tools"""

        def retriever_tool_fn(query:str)->str:
            docs: List[Document] = self.retriever.invoke(query)
            if not docs:
                return "No document found"
            merged=[]
            for i,d in enumerate(docs[:8], start=1):
                meta = d.metadata if hasattr(d, 'metadata') else{}
                title = meta.get("title") or meta.get("source") or f"doc_{i}"
                merged.append(f"[{i}] {title}")
            return "\n\n".join(merged)
        
        retriever_tool = Tool(
            name="retriever",
            description="Fetch passages from indexed vectorstore",
            func=retriever_tool_fn
        )
        wiki=WikipediaQueryRun(
            api_wrapper=WikipediaAPIWrapper(top_k_results=3, lang="en")
        )
        wikipedia_tool = Tool(
            name="wikipedia",
            description="Search wikipedia for general knowledge",
            func=wiki.run
        )

        return[retriever_tool,wikipedia_tool]


    ## Build Agent
    def _build_agent(self):
        """ReAct agent with tools"""
        tools=self.build_tools()
        system_prompt = (
        "You are a helpful RAG agent."
        "Prefer 'retriever' for user provided docs; use 'wikipedia' for general knowledge."
        "Return only the final useful answer."
        )
        self._agent = create_react_agent(self.llm, tools=tools, prompt=system_prompt)

    
    def generate_answer(self, state:RAGstate) -> RAGstate:
        """
        Generate answer using ReAct agent with retriever + wikipedia

        """
        if self._agent is None:
            self._build_agent()

        result = self._agent.invoke({"message": [HumanMessage(content=state.question)]})

        message = result.get("messages", [])
        answer: Optional[str] = None
        if message:
            answer_msg = message[-1]
            answer = getattr(answer_msg, "content", None)

        return RAGstate(
            question=state.question,
            retrieved_docs=state.retrieved_docs,
            answer=answer or "Could not generate answer."
        )





