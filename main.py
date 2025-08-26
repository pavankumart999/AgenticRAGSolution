from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Hugging Face embeddings
hf_embed = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Chroma vector store
vectordb = Chroma(
    collection_name="docs",
    embedding_function=hf_embed,
    persist_directory="./chroma_store"  # saves locally
)

# Add some docs
docs = [
    "Hugging Face provides free embedding models.",
    "Chroma is a simple vector database for RAG.",
    "Embeddings convert text into numerical vectors."
]
vectordb.add_texts(docs)

# Create retriever
retriever = vectordb.as_retriever(search_kwargs={"k": 2})

# Query
results = retriever.invoke("What are embeddings?")

# Extract only page_content
for doc in results:
    print(doc.page_content)