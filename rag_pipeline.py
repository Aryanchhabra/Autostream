"""
RAG Pipeline for knowledge retrieval
Handles vector store creation and semantic search
"""

import json
from typing import List, Dict
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class RAGPipeline:
    """RAG pipeline for retrieving company knowledge"""
    
    def __init__(self, knowledge_base_path: str = "knowledge_base.json", api_key: str = None):
        """
        Initialize RAG pipeline
        
        Args:
            knowledge_base_path: Path to knowledge base JSON file
            api_key: Google API key for Gemini (if None, uses environment variable)
        """
        self.knowledge_base_path = knowledge_base_path
        self.api_key = api_key
        self.embeddings = None
        self.vector_store = None
        self._knowledge_base_data = None
        self._documents = None
        # Lazy initialization - only create embeddings when first query happens
    
    def _load_knowledge_base(self) -> Dict:
        """Load knowledge base from JSON file"""
        with open(self.knowledge_base_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def _convert_to_documents(self, kb_data: Dict) -> List[Document]:
        """Convert knowledge base to LangChain documents"""
        documents = []
        
        # Company description
        documents.append(Document(
            page_content=f"Company: {kb_data['company']}. {kb_data['description']}",
            metadata={"type": "company_info"}
        ))
        
        # Pricing information
        for plan_type, plan_data in kb_data['pricing'].items():
            plan_text = f"{plan_data['name']}: {plan_data['price']}. "
            plan_text += f"Videos per month: {plan_data['videos_per_month']}. "
            plan_text += f"Resolution: {plan_data['resolution']}. "
            plan_text += f"Features: {', '.join(plan_data['features'])}."
            documents.append(Document(
                page_content=plan_text,
                metadata={"type": "pricing", "plan": plan_type}
            ))
        
        # Policies
        for policy_type, policy_data in kb_data['policies'].items():
            policy_text = f"{policy_data['policy']}. {policy_data['details']}"
            documents.append(Document(
                page_content=policy_text,
                metadata={"type": "policy", "policy_type": policy_type}
            ))
        
        # Features
        features_text = "Features: " + ". ".join([f"{k}: {v}" for k, v in kb_data['features'].items()])
        documents.append(Document(
            page_content=features_text,
            metadata={"type": "features"}
        ))
        
        return documents
    
    def _ensure_vector_store(self):
        """Lazy initialization of vector store - only creates embeddings when needed"""
        if self.vector_store is not None:
            return
        
        # Load knowledge base if not already loaded
        if self._knowledge_base_data is None:
            self._knowledge_base_data = self._load_knowledge_base()
            self._documents = self._convert_to_documents(self._knowledge_base_data)
        
        # Initialize embeddings only when needed
        if self.embeddings is None:
            try:
                self.embeddings = GoogleGenerativeAIEmbeddings(
                    model="models/text-embedding-004",
                    google_api_key=self.api_key
                )
            except Exception as e:
                # Fallback to simple text matching if embeddings fail
                print(f"WARNING: Could not initialize embeddings ({e}). Using simple text matching.")
                self.embeddings = None
                return
        
        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )
        splits = text_splitter.split_documents(self._documents)
        
        # Create vector store
        try:
            self.vector_store = FAISS.from_documents(splits, self.embeddings)
        except Exception as e:
            print(f"WARNING: Could not create vector store ({e}). Using simple text matching.")
            self.vector_store = None
    
    def retrieve_relevant_info(self, query: str, k: int = 3) -> List[Document]:
        """
        Retrieve relevant information from knowledge base
        
        Args:
            query: User query
            k: Number of documents to retrieve
            
        Returns:
            List of relevant documents
        """
        # Lazy initialization
        self._ensure_vector_store()
        
        # If vector store failed to initialize, use simple text matching
        if self.vector_store is None:
            return self._simple_text_search(query, k)
        
        return self.vector_store.similarity_search(query, k=k)
    
    def _simple_text_search(self, query: str, k: int = 3) -> List[Document]:
        """Fallback simple text-based search when embeddings are unavailable"""
        if self._documents is None:
            self._knowledge_base_data = self._load_knowledge_base()
            self._documents = self._convert_to_documents(self._knowledge_base_data)
        
        query_lower = query.lower()
        scored_docs = []
        
        for doc in self._documents:
            content_lower = doc.page_content.lower()
            # Simple keyword matching score
            score = sum(1 for word in query_lower.split() if word in content_lower)
            if score > 0:
                scored_docs.append((score, doc))
        
        # Sort by score and return top k
        scored_docs.sort(key=lambda x: x[0], reverse=True)
        return [doc for _, doc in scored_docs[:k]]
    
    def get_context_for_query(self, query: str) -> str:
        """
        Get formatted context string for a query
        
        Args:
            query: User query
            
        Returns:
            Formatted context string
        """
        relevant_docs = self.retrieve_relevant_info(query, k=3)
        context_parts = [doc.page_content for doc in relevant_docs]
        return "\n\n".join(context_parts)

