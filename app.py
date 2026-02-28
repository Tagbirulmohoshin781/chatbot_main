from flask import Flask, render_template, request
from src.helper import download_embeddings, load_pdf_files, filter_to_minimal_docs, text_split
from langchain_pinecone import PineconeVectorStore
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv
from src.prompt import *
import os
import time
import json
import random

load_dotenv()

app = Flask(__name__)

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY")

os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
os.environ["HUGGINGFACE_API_KEY"] = HUGGINGFACE_API_KEY

# ==========================================
# 1. Load Intents Data (Rule-Based Fallback)
# ==========================================
try:
    with open('intents.json', 'r') as file:
        intents_data = json.load(file)
        print("Intents JSON loaded successfully.")
except FileNotFoundError:
    intents_data = {"intents": []}
    print("Warning: intents.json not found. Proceeding with LLM only.")

def get_intent_response(user_input):
    user_input_lower = user_input.lower()
    for intent in intents_data.get('intents', []):
        for pattern in intent.get('patterns', []):
            if pattern.lower() in user_input_lower or user_input_lower == pattern.lower():
                response = random.choice(intent['responses'])
                if intent['tag'] == 'resources_intent':
                    resources = intents_data.get('liver_disease_resources', {})
                    response += "<br><br><b>Patient-Friendly Guides:</b><br>"
                    for r in resources.get('patient_friendly', []):
                        response += f"• <a href='{r['url']}' target='_blank'>{r['title']}</a> - {r['description']}<br>"
                    response += "<br><b>Medical/Academic Texts:</b><br>"
                    for r in resources.get('medical_academic', []):
                        response += f"• <a href='{r['url']}' target='_blank'>{r['title']}</a> - {r['description']}<br>"
                return response
    return None

# ==========================================
# 2. Setup Pinecone & Langchain
# ==========================================
print("Loading embedding model...")
embedding = download_embeddings()

index_name = "chatbot-store"
pc = Pinecone(api_key=PINECONE_API_KEY)

if index_name not in pc.list_indexes().names():
    print(f"Index '{index_name}' not found. Creating it now...")
    pc.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )
    while not pc.describe_index(index_name).status['ready']:
        time.sleep(1)
        
    print("Index created. Processing PDFs...")
    raw_docs = load_pdf_files("Data")
    minimal_docs = filter_to_minimal_docs(raw_docs)
    text_chunks = text_split(minimal_docs)
    docsearch = PineconeVectorStore.from_documents(documents=text_chunks, index_name=index_name, embedding=embedding)
else:
    print(f"Index '{index_name}' found. Loading existing database...")
    docsearch = PineconeVectorStore.from_existing_index(index_name=index_name, embedding=embedding)

retriever = docsearch.as_retriever(search_type="similarity", search_kwargs={"k":3})

llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-V3.2-Exp",  
    task="text-generation",
    huggingfacehub_api_token=HUGGINGFACE_API_KEY,
    temperature=0.7,
    max_new_tokens=512,
    timeout=60
)

chatModel = ChatHuggingFace(llm=llm)
prompt = ChatPromptTemplate.from_messages([("system", system_prompt), ("human", "{input}")])
question_answer_chain = create_stuff_documents_chain(chatModel, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# ==========================================
# 3. Flask Routes (Simplified)
# ==========================================
@app.route("/")
def index():
    # We will serve ONE file that handles Login, Register, and Chat via JS
    return render_template('chat.html')

@app.route("/get", methods=["GET", "POST"])
def chat():
    msg = request.form["msg"]
    print("User Input:", msg)
    
    intent_response = get_intent_response(msg)
    if intent_response:
        return str(intent_response)

    try:
        docs = retriever.invoke(msg)
        if not docs or len(docs) == 0:
            return "Sorry, I couldn’t find any relevant information at the moment."
    except Exception as e:
        return "Apologies, there was an error retrieving data. Please try again later."

    try:
        response = rag_chain.invoke({"input": msg})
        return str(response["answer"])
    except Exception as e:
        return "Sorry, I encountered an issue while generating a response. Please try again shortly."

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=8080, debug=True)