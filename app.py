"""Streamlit UI for Agentic RAG System - File Upload Enabled Version"""

import streamlit as st
from pathlib import Path
import sys
import time
import tempfile
import os
import zipfile

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.config.config import Config
from src.document_ingestion.document_processor import DocumentProcessor
from src.vectorestore.vectorstore import VectorStore
from src.graph_builder.graph_builder import GraphBuilder

# Page configuration
st.set_page_config(
    page_title="🤖 RAG Search",
    page_icon="🔍",
    layout="centered"
)

st.markdown("""
    <style>
    .stButton > button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize session state variables"""
    if 'rag_system' not in st.session_state:
        st.session_state.rag_system = None
    if 'initialized' not in st.session_state:
        st.session_state.initialized = False
    if 'history' not in st.session_state:
        st.session_state.history = []


@st.cache_resource
def initialize_rag(file_paths):
    """Initialize the RAG system (cached)"""
    try:
        llm = Config.get_llm()
        doc_processor = DocumentProcessor(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP
        )
        vector_store = VectorStore()

        # Process uploaded documents
        documents = doc_processor.process_url(file_paths)

        # Create vector store
        vector_store.create_vectorstore(documents)

        # Build graph
        graph_builder = GraphBuilder(
            retriever=vector_store.get_retriever(),
            llm=llm
        )
        graph_builder.build()

        num_files = len(file_paths)
        return graph_builder, len(documents), num_files

    except Exception as e:
        st.error(f"❌ Failed to initialize: {str(e)}")
        return None, 0, 0


def main():
    """Main Streamlit app"""
    init_session_state()

    st.title("🔍 RAG Document Search")
    st.markdown("Upload your files or a folder, then ask questions.")

    # File uploader (supports multiple file types)
    uploaded_files = st.file_uploader(
        "Upload files (PDF, DOCX, XLSX, or folder):",
        type=["pdf", "docx", "xlsx", "txt"],
        accept_multiple_files=True
    )

    if uploaded_files and not st.session_state.initialized:
        with st.spinner("📂 Processing uploaded files..."):
            temp_dir = tempfile.mkdtemp()
            file_paths = []

            for file in uploaded_files:
                file_path = os.path.join(temp_dir, file.name)

                with open(file_path, "wb") as f:
                    f.write(file.getbuffer())

                # If the file is a ZIP (directory upload)
                if file.name.endswith(".zip"):
                    extract_dir = os.path.join(temp_dir, file.name.replace(".zip", ""))
                    with zipfile.ZipFile(file_path, "r") as zip_ref:
                        zip_ref.extractall(extract_dir)

                    # Collect all extracted files (PDF, DOCX, XLSX, etc.)
                    for root, _, files in os.walk(extract_dir):
                        for fname in files:
                            if fname.endswith((".pdf", ".docx", ".xlsx", ".txt")):
                                file_paths.append(os.path.join(root, fname))
                else:
                    file_paths.append(file_path)

            # Initialize RAG with uploaded files
            rag_system, num_chunks, num_documents = initialize_rag(file_paths)
            if rag_system:
                st.session_state.rag_system = rag_system
                st.session_state.initialized = True
                st.success(f"✅ System ready! ({num_chunks} document chunks loaded)")
                st.info(f"📁 {num_documents} documents processed")

    st.markdown("---")

    # Question input
    if st.session_state.initialized:
        with st.form("query_form"):
            question = st.text_input("Enter your question:")
            submit = st.form_submit_button("🔍 Search")

        if submit and question:
            with st.spinner("🧠 Searching..."):
                start = time.time()
                result = st.session_state.rag_system.run(question)
                elapsed = time.time() - start

                st.markdown("### 💡 Answer")
                st.success(result["answer"])
                st.caption(f"⏱️ Response time: {elapsed:.2f}s")

                with st.expander("📄 Source Documents"):
                    for i, doc in enumerate(result["retrieved_docs"], 1):
                        st.text_area(
                            f"Document {i}",
                            doc.page_content[:300] + "...",
                            height=100,
                            disabled=True
                        )

                st.session_state.history.append({
                    "question": question,
                    "answer": result["answer"],
                    "time": elapsed
                })

    if st.session_state.history:
        st.markdown("---")
        st.markdown("### 📜 Recent Queries")
        for item in reversed(st.session_state.history[-3:]):
            st.markdown(f"**Q:** {item['question']}")
            st.markdown(f"**A:** {item['answer'][:200]}...")
            st.caption(f"Time: {item['time']:.2f}s")


if __name__ == "__main__":
    main()
