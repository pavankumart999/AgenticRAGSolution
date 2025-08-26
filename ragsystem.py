import os
import json
import requests
from typing import List, TypedDict, Any

from dotenv import load_dotenv
load_dotenv()

# ---- LangChain / LangGraph ----
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition

# ---- Vector store (Chroma) + HF embeddings ----
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# ---------------------------
# Config
# ---------------------------
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_DIR = "./chroma_patient_assistant"


# ---------------------------
# Build vector store + retriever
# ---------------------------
hf_embed = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

# Create (or connect to) a persisted Chroma collection
vectordb = Chroma(
    collection_name="medical_knowledge",
    embedding_function=hf_embed,
    persist_directory=CHROMA_DIR,
)

# Seed sample content if collection is empty
if vectordb._collection.count() == 0:
    docs = [
        "Chest pain can be caused by heart attack (myocardial infarction), angina, acid reflux (GERD), anxiety/stress, or musculoskeletal issues. Seek emergency care if chest pain is severe, with shortness of breath, sweating, or radiation to arm/jaw.",
        "Shortness of breath can result from asthma, pneumonia, heart failure, anemia, or anxiety. Red flags include cyanosis, confusion, or chest pain.",
        "Fever can be due to infections (viral, bacterial), autoimmune disease, or heat-related illness. Hydration and rest are important; seek care if persistent or with severe symptoms.",
        "For chest pain, initial evaluation includes ECG, troponin blood tests, and risk assessment. Immediate medical attention is critical for suspected heart attack.",
        "Acidity/GERD often presents as burning chest discomfort after meals; lifestyle changes (smaller meals, avoiding late-night food) and PPIs may help."
    ]
    vectordb.add_texts(docs)

retriever = vectordb.as_retriever(search_kwargs={"k": 3})

# ---------------------------
# Tools
# ---------------------------

@tool
def medical_retriever(query: str) -> str:
    """Retrieve brief medical background for a user's symptoms from a vector DB."""
    print(f"\n🔧 Using medical_retriever tool with query: '{query}'\n")
    results = retriever.invoke(query)
    texts = [d.page_content for d in results]
    return "\n\n".join(texts)

from transformers import pipeline

translator_pipeline = pipeline("translation", model="Helsinki-NLP/opus-mt-en-hi")

@tool
def translator(text: str, language: str = "hi") -> str:
    """Translate text to a target language using Hugging Face model."""
    print(f"\n🔧 Using translator tool to translate to {language}\n")
    try:
        if language == "hi":
            result = translator_pipeline(text, max_length=512)
            return result[0]['translation_text']
        else:
            model_name = f"Helsinki-NLP/opus-mt-en-{language}"
            trans = pipeline("translation", model=model_name)
            result = trans(text, max_length=512)
            return result[0]['translation_text']
    except Exception as e:
        return f"[Translation error: {e}]\n{text}"

@tool
def hospital_finder(city: str) -> str:
    """Find hospitals in the given city using OpenStreetMap Nominatim (free, no key)."""
    print(f"\n🔧 Using hospital_finder tool for city: {city}\n")
    url = "https://nominatim.openstreetmap.org/search"
    params = {
        "q": f"hospital in {city}",
        "format": "json",
        "limit": 5
    }
    headers = {"User-Agent": "HospitalFinderApp"}
    
    response = requests.get(url, params=params, headers=headers)
    data = response.json()

    if not data:
        return f"⚠️ No hospitals found for {city}"

    hospitals = [f"- {item['display_name']}" for item in data]
    return f"🏥 Hospitals in {city}:\n" + "\n".join(hospitals)

# ---------------------------
# Agent (LLM) setup with tools
# ---------------------------
load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("OPENROUTER_API_KEY")
os.environ["OPENAI_API_BASE"] = "https://openrouter.ai/api/v1"

llm = ChatOpenAI(
    model="openai/gpt-3.5-turbo",
    temperature=0.3,
    max_tokens=1000
).bind_tools([medical_retriever, translator, hospital_finder])

# ---------------------------
# Graph definition
# ---------------------------
graph = StateGraph(MessagesState)

def agent_node(state: MessagesState):
    """Agent node that calls the LLM and prints tool usage info."""
    print("\n🤖 Agent is processing the request...")
    response = llm.invoke(state["messages"])
    
    # Print if tools are being called
    if hasattr(response, 'tool_calls') and response.tool_calls:
        print(f"\n🛠️ Agent decided to use tools: {[t['name'] for t in response.tool_calls]}")
    
    return {"messages": [response]}

def tools_condition(state: MessagesState):
    last_msg = state["messages"][-1]
    
    if hasattr(last_msg, 'tool_calls') and last_msg.tool_calls:
        return "tools"
    return END

# Add nodes
graph.add_node("agent", agent_node)
graph.add_node("tools", ToolNode([medical_retriever, translator, hospital_finder]))

# Edges
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", tools_condition)
graph.add_edge("tools", "agent")
graph.add_edge("agent", END)

# Compile app
app = graph.compile()

# ---------------------------
# Demo run
# ---------------------------
if __name__ == "__main__":
    user_city = "Rewa"
    user_prompt = f"""
    I have chest pain. Explain possible causes in Hindi and tell me nearby hospitals in {user_city}.
    Keep advice general; suggest seeing a doctor for emergencies.
    """

    print("\n--- Running Agentic RAG ---\n")
    print(f"User prompt: {user_prompt}\n")

    final = app.invoke({"messages": [("user", user_prompt)]})

    # Get the assistant's last response
    last_msg = final["messages"][-1]
    answer = last_msg.content if isinstance(last_msg.content, str) else str(last_msg.content)

    print("\n--- Final Answer ---\n")
    print(answer)
    print("\n⚠️ Note: This assistant only provides general info, not a medical diagnosis. "
          "Please see a doctor for emergencies.\n")