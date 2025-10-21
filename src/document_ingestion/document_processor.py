"""Document Processing module for loading and splitting documents"""

from typing import List,Union
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.schema import Document
from pathlib import Path
import pandas as pd
from langchain_community.document_loaders import (
    WebBaseLoader,
    PyPDFLoader,
    TextLoader,
    PyPDFDirectoryLoader,
    Docx2txtLoader,
)

class DocumentProcessor:
    """Handle document loading and processing"""

    def __init__(self, chunk_size: int = 1000, chunk_overlap:int=200):
        """
        Intialize document processor

        Args:
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
        """

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
    
    def load_from_url(self,url:str)->List[Document]:
        """Load documents from URL's"""
        loader = WebBaseLoader(url)
        return loader.load()
    
    def load_from_pdf_dir(self, directory: Union[str, Path]) -> List[Document]:
        """Load documents from all PDFs inside a directory"""
        loader = PyPDFDirectoryLoader(str(directory))
        return loader.load()
    
    def load_from_text(self, file_path: Union[str, Path]) -> List[Document]:
        """Load document(s) from a TXT file"""
        loader = TextLoader(str(file_path), encoding="utf-8")
        return loader.load()
    
    def load_from_pdf(self, file_path:Union[str, Path]) -> List[Document]:
        """Load document(s) from a PDF file"""
        loader = PyPDFLoader(str(file_path))
        return loader.load()
    
    def load_from_word(self, file_path: Union[str, Path]) -> List[Document]:
        """Load document(s) from a Word (.docx) file"""
        loader = Docx2txtLoader(str(file_path))
        return loader.load()
    
    def load_from_excel(self, file_path: Union[str, Path], rows_per_chunk: int = 10) -> List[Document]:
        """
        Load documents from an Excel file, splitting by rows for better retrieval.
        Each chunk includes the column headers for context.
        """
        docs = []
        try:
            excel_data = pd.ExcelFile(file_path)
        except FileNotFoundError:
            print(f"Error: Excel file not found at {file_path}")
            return docs
        except Exception as e:
            print(f"Error loading Excel file {file_path}: {e}")
            return docs
    
        for sheet_name in excel_data.sheet_names:
            df = excel_data.parse(sheet_name)
            if df.empty:
                continue
    
            df = df.fillna("")  # handle NaN values
            headers = df.columns.tolist()
            header_csv = ",".join(headers)
    
            for i in range(0, len(df), rows_per_chunk):
                chunk_df = df.iloc[i:i + rows_per_chunk]
    
                row_data_csv = chunk_df.to_csv(header=False, index=False, lineterminator="\n")
    
                summary = f"Source: {file_path} | Sheet: {sheet_name} | Rows {i+1} to {i + len(chunk_df)}\n"
                full_text = f"{summary}{header_csv}\n{row_data_csv}"
    
                metadata = {
                    "source": str(file_path),
                    "sheet_name": sheet_name,
                    "row_start": i + 1,
                    "row_end": i + len(chunk_df),
                    "num_rows": len(chunk_df),
                    "columns": headers
                }
    
                docs.append(Document(page_content=full_text, metadata=metadata))
    
        return docs

    
    def load_documents(self, sources:List[str]) -> List[Document]:
        """
        Load documents formm URL's, PDF folder path, Word files or TXT file paths

        Args: 
            Sources: List of URL's, PDF folder paths, or TXT/Word file paths

        Returns:
            List of loaded documents
        """

        docs: List[Document] = []
        seen_files = set()
        for src in sources:
            if src.startswith("http://") or src.startswith("https://"):
                docs.extend(self.load_from_url(src))
                continue

            path = Path(src)
            if path.is_dir():
                for file in path.iterdir():
                    if file in seen_files:
                        continue
                    seen_files.add(file)

                    if file.suffix.lower() == ".pdf":
                        docs.extend(self.load_from_pdf(file))
                    elif file.suffix.lower() == ".docx":
                        docs.extend(self.load_from_word(file))
                    elif file.suffix.lower() == ".txt":
                        docs.extend(self.load_from_text(file))
                    elif file.suffix.lower() in [".xls", ".xlsx"]:
                        docs.extend(self.load_from_excel(file))
                    else:
                        # skip unsupported files silently in folder
                        continue
                # Handle single files
            
            elif path.is_file():
                if path in seen_files:
                    continue
                seen_files.add(path)

                if path.suffix.lower() == ".pdf":
                    docs.extend(self.load_from_pdf(path))
                elif path.suffix.lower() == ".docx":
                    docs.extend(self.load_from_word(path))
                elif path.suffix.lower() == ".txt":
                    docs.extend(self.load_from_text(path))
                elif path.suffix.lower() in [".xls", ".xlsx"]:
                    docs.extend(self.load_from_excel(path))
                else:
                    raise ValueError(
                        f"Unsupported source type: {src}. "
                        "Use URL, .txt file, .docx file, PDF file, .xls/.xlsx or PDF directory."
                    )
            else:
                raise ValueError(f"Source does not exist: {src}")
            
        self.seen_files = seen_files
        return docs
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks, but keep Excel files whole"""
        excel_docs = []
        other_docs = []
        
        for doc in documents:
            # Check if document is from Excel
            if doc.metadata.get("source", "").endswith((".xls", ".xlsx")):
                excel_docs.append(doc)
            else:
                other_docs.append(doc)
        
        # Split only non-Excel documents
        split_docs = self.splitter.split_documents(other_docs)
        
        # Return Excel docs whole + split other docs
        return excel_docs + split_docs
    
    def process_url(self, urls:List[str])->List[Document]:
        """
        Complete pipeline to load and split documets

        Args:
           urls: List of URLs to process

        Returns:
           List of processed document chunks 
        """
        docs = self.load_documents(urls)
        return self.splitter.split_documents(docs)