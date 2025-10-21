"""Langgraph node for RAG workflow"""

from src.states.rag_state import RAGstate

class RAGNodes:
    """Contains Node functions for RAG workflow"""

    def __init__(self, retriever, llm):
        """
        Initialize RAG nodes

        Args:
           retriever: Document retriever instance 
           llm: Language model instance 
        """
        self.retriever = retriever
        self.llm = llm

    def retrieve_docs(self, state: RAGstate) -> RAGstate:
        """
        Reriever relevant documents node

        Args:
           state: Current RAG state

        Return:
            Updated RAG state with retrieved documents
        """
        docs = self.retriever.invoke(state.question)
        return RAGstate(
            question=state.question,
            retrieved_docs=docs
        )
    
    def generate_answer(self, state:RAGstate) -> RAGstate:
        """
        Generate answer for question by using context from retrieved_docs

        Args:
           state: Cuurrent RAG state with retrieved docs

        Return:
           Updated RAG state with generated answer 
        """
        # Combine retrieved docs into context
        context = "\n\n".join([doc.page_content for doc in state.retrieved_docs])

        # Create Pormpt
        prompt = f"""Answer the question based on the context.

        context:
        {context}

        question:
        {state.question}"""

        # Geberate Answer
        ans = self.llm.invoke(prompt)
        return RAGstate(
            question=state.question,
            retrieved_docs=state.retrieved_docs,
            answer=ans.content
        )