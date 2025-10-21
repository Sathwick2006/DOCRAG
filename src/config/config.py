"""Configuration module for Agentic RAG system"""

import os
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI

# Load environment variables
load_dotenv()

class Config:
    """Configuration class for RAG system"""
    
    # API Keys
    AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT")
    AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION")
    AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
    AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
    
    # Document Processing
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    
    # Default URLs
    DEFAULT_URLS = [
        "data/attention.pdf"
    ]
    
    @classmethod
    def get_llm(cls):
        """Initialize and return the LLM model"""
        return AzureChatOpenAI(
            deployment_name=cls.AZURE_OPENAI_DEPLOYMENT,
            openai_api_version=cls.AZURE_OPENAI_API_VERSION,
            azure_endpoint=cls.AZURE_OPENAI_ENDPOINT,
            api_key=cls.AZURE_OPENAI_API_KEY,
        )