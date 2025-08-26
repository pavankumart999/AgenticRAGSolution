import streamlit as st
import json

# Import your LangGraph app (from your main file)
from ragsystem import app  # replace with your filename

# ---------------------------
# Streamlit UI
# ---------------------------

st.set_page_config(page_title="🩺 Agentic RAG Medical Assistant", layout="wide")

# Sidebar info
st.sidebar.title("ℹ️ About this Project")
st.sidebar.markdown("""
This **Agentic RAG Assistant** helps users get **general medical guidance**.  
It uses:
- 🧠 **LangGraph + LangChain** → for reasoning & tool orchestration  
- 📚 **ChromaDB + HuggingFace embeddings** → to store & retrieve medical knowledge  
- 🌐 **OpenStreetMap (Nominatim API)** → to find hospitals in your city (free, no key)  
- 🌍 **Hugging Face Translation Models** → offline translation (English ↔ Hindi)  
- 🤖 **OpenAI/OpenRouter LLMs** → reasoning and natural answers  

⚠️ **Disclaimer:** This is **not a substitute for professional medical advice**.  
If symptoms are severe, **see a doctor immediately**.
""")

# Main UI
st.title("🩺 Agentic RAG Medical Assistant")
st.write("Ask your medical query (e.g., *I have chest pain, explain causes in Hindi and nearby hospitals in Rewa*)")

# User input
user_city = st.text_input("Enter your city:", "Rewa")
user_query = st.text_area("Enter your symptoms or question:", "I have chest pain. Explain causes in Hindi and tell me nearby hospitals.")

if st.button("🔍 Get Advice"):
    with st.spinner("Thinking..."):
        user_prompt = f"{user_query} Please also find hospitals in {user_city}."
        
        # Run agent
        final = app.invoke({"messages": [("user", user_prompt)]})
        
        # Extract final answer
        last_msg = final["messages"][-1]
        answer = last_msg.content if isinstance(last_msg.content, str) else str(last_msg.content)

        # Display nicely
        st.subheader("💡 Assistant's Response")
        st.write(answer)

        st.warning("⚠️ Note: This assistant only provides general information, not a medical diagnosis. Please see a doctor for emergencies.")
