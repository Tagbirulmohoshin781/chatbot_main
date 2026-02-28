import os
from dotenv import load_dotenv
from src.helper import load_pdf_files, filter_to_minimal_docs, text_split, download_embeddings
from langchain_pinecone import PineconeVectorStore

# Load environment variables
load_dotenv()

# 1. Load your PDFs (Assuming they are in a folder named 'Data')
# Change 'Data' to whatever folder actually holds your PDF files
print("Loading PDFs...")
raw_docs = load_pdf_files("Data") 

# 2. Filter and split the text
print("Processing text...")
minimal_docs = filter_to_minimal_docs(raw_docs)
text_chunks = text_split(minimal_docs)

# 3. Download the embedding model
print("Loading embedding model...")
embeddings = download_embeddings()

# 4. Push to Pinecone
print("Uploading to Pinecone (this may take a minute)...")
index_name = "chatbot-store"

docsearch = PineconeVectorStore.from_documents(
    documents=text_chunks,
    index_name=index_name,
    embedding=embeddings
)

print("Upload complete! You can now run app.py")