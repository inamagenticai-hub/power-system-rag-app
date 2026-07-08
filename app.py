import streamlit as st
import os
from dotenv import load_dotenv
from pinecone import Pinecone
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain.agents import create_agent

# ---------------------------
# Load environment variables (for local testing)
# ---------------------------
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# ---------------------------
# Page Config
# ---------------------------
st.set_page_config(
    page_title="Power System AI",
    page_icon="⚡",
    layout="wide"
)
# ---------------------------
# Cached Resources (loaded once, reused across reruns)
# ---------------------------
@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

@st.cache_resource
def load_pinecone_index():
    pc = Pinecone(api_key=PINECONE_API_KEY)
    return pc.Index("power-system-book")

@st.cache_resource
def load_agent():
    embedding_model = load_embedding_model()
    index = load_pinecone_index()

    def retrieve_context(query: str, top_k: int = 4):
        query_embedding = embedding_model.embed_query(query)
        results = index.query(vector=query_embedding, top_k=top_k, include_metadata=True)

        context_chunks = []
        sources = []
        for match in results["matches"]:
            text = match["metadata"].get("text", "")
            page = match["metadata"].get("page", "N/A")
            score = match.get("score", 0)
            context_chunks.append(f"[Page {page}]\n{text}")
            sources.append({"page": page, "text": text, "score": round(score, 3)})

        return "\n\n---\n\n".join(context_chunks), sources

    @tool
    def search_power_system_book(query: str) -> str:
        """
        Searches the 'Principles of Power System' book by V.K. Mehta
        and returns the most relevant text chunks for a given query.
        Use this tool whenever the user asks a question about electrical
        power systems, generation, transmission, distribution, or related topics.
        """
        context, sources = retrieve_context(query, top_k=4)
        # Store sources in session_state so the UI can display them after the answer
        st.session_state.last_sources = sources
        return context

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        groq_api_key=GROQ_API_KEY
    )

    agent = create_agent(model=llm, tools=[search_power_system_book])
    return agent

agent = load_agent()

# ---------------------------
# Sidebar
# ---------------------------
with st.sidebar:
    st.header("📘 Knowledge Base Info")
    st.markdown("**Book:** Principles of Power System")
    st.markdown("**Author:** V.K. Mehta")
    st.markdown("**Embedding Model:** all-MiniLM-L6-v2")
    st.markdown("**LLM:** Llama 3.3 70B Versatile (Groq)")
    st.markdown("**Vector DB:** Pinecone (Serverless)")

    st.divider()
    st.subheader("💡 Example Questions")

    example_questions = [
        "What is corona effect in transmission lines?",
        "Explain the causes of low power factor.",
        "What are the types of tariff methods?",
        "How is sag calculated in overhead lines?",
        "What is the difference between AC and DC transmission?"
    ]

    for q in example_questions:
        if st.button(q, use_container_width=True):
            st.session_state.pending_question = q

# ---------------------------
# Main Chat Interface
# ---------------------------
st.title("⚡ Power System AI")
st.caption("Ask questions based on the V.K. Mehta Power Systems textbook")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_sources" not in st.session_state:
    st.session_state.last_sources = []

# Display past messages (with sources if available)
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("📄 View Sources"):
                for src in msg["sources"]:
                    st.markdown(f"**Page {src['page']}** (relevance score: {src['score']})")
                    st.caption(src["text"][:300] + "...")
                    st.divider()

# Handle example question button clicks
if "pending_question" in st.session_state:
    user_input = st.session_state.pop("pending_question")
else:
    user_input = st.chat_input("Ask a question about the Power System book...")

# Process user input
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Searching the book and thinking..."):
            st.session_state.last_sources = []  # reset before new query
            response = agent.invoke({
                "messages": [{"role": "user", "content": user_input}]
            })
            answer = response["messages"][-1].content
            st.markdown(answer)

            sources = st.session_state.last_sources
            if sources:
                with st.expander("📄 View Sources"):
                    for src in sources:
                        st.markdown(f"**Page {src['page']}** (relevance score: {src['score']})")
                        st.caption(src["text"][:300] + "...")
                        st.divider()

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })