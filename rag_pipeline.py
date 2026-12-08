"""LlamaIndex RAG pipeline over AfyaPlus knowledge manual."""
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from langchain_classic.tools.retriever import create_retriever_tool
from langchain_core.tools import BaseTool


def build_retriever_tool(knowledge_dir: str = "./knowledge_manual") -> BaseTool:
    """
    Load documents, build semantic index, wrap as LangChain retriever tool.
    
    Returns a tool the agent can invoke for policy questions.
    """
    # Load local guidelines
    documents = SimpleDirectoryReader(
        input_dir=knowledge_dir,
        recursive=True,
        required_exts=[".md", ".txt", ".pdf"]
    ).load_data()
    
    # Semantic chunking (not token-count splitting)
    splitter = SentenceSplitter(chunk_size=512, chunk_overlap=50)
    
    # Local embedding model (no cloud dependency)
    embed_model = HuggingFaceEmbedding(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    # Build vector index
    index = VectorStoreIndex.from_documents(
        documents,
        transformations=[splitter],
        embed_model=embed_model
    )
    
    # Retriever with top_k=3 for focused context
    retriever = index.as_retriever(similarity_top_k=3)
    
    # Wrap as LangChain tool with clear name and description
    tool = create_retriever_tool(
        retriever,
        name="afyaplus_policy_search",
        description=(
            "Search AfyaPlus insurance verification policies. "
            "Use for coverage questions, claim rules, pre-authorisation "
            "requirements, and clinical routing guidelines."
        )
    )
    
    return tool