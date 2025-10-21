"""Graph builder for Langraph workflow"""

from langgraph.graph import StateGraph, START, END
from src.states.rag_state import RAGstate    
from src.nodes.nodes import RAGNodes   


class GraphBuilder:
    """Builds and manages Langgraph workflow"""

    def __init__(self, retriever, llm):
        """
        Initialize graph builder 

        Args:
           retiever: Document retriever instance
           llm: Language model instance
        """

        self.nodes = RAGNodes(retriever,llm)
        self.graph = None

    def build(self):
        """
        Build the RAG workflow graph

        Returns:
            Compiled graph instance
        """

        # Create state graph
        builder = StateGraph(RAGstate)

        ## Add nodes
        builder.add_node("retriever", self.nodes.retrieve_docs)
        builder.add_node("responder", self.nodes.generate_answer)

        # Add edges
        builder.add_edge(START,"retriever")
        builder.add_edge("retriever","responder")
        builder.add_edge("responder",END)

        # Compile Graph
        self.graph = builder.compile()
        return self.graph
    
    def run(self, question:str) -> dict:
        """
        Run the RAG workflow

        Args:
           question: Use question

        Return:
           Final state with answer

        """
        if self.graph is None:
            self.build()

        initial_state = RAGstate(question=question)
        return self.graph.invoke(initial_state)