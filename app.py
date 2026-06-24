import streamlit as st
import tempfile
import os
import asyncio
from dotenv import load_dotenv
from groq import Groq

# ---------------- FIX EVENT LOOP ----------------
try:
    asyncio.get_running_loop()
except RuntimeError:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

# ---------------- LOAD ENV ----------------
load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="QueryLeaf AI",
    page_icon="🍃",
    layout="wide"
)

# ---------------- PASTEL UI ----------------
st.markdown("""
<style>

.stApp{
    background: linear-gradient(
        135deg,
        #FFF7F5 0%,
        #F8F4FF 30%,
        #F2FAFF 70%,
        #F7FFF8 100%
    );
}

.block-container{
    max-width: 950px;
    padding-top: 1rem;
}

/* Main Title */
.main-title{
    text-align:center;
    font-size:4rem;
    font-weight:800;
    background: linear-gradient(
        90deg,
        #7C83FD,
        #A685E2,
        #FF8FAB,
        #FFB870
    );
    -webkit-background-clip:text;
    -webkit-text-fill-color:transparent;
    margin-top:40px;
}

/* Subtitle */
.subtitle{
    text-align:center;
    color:#6B7280;
    font-size:1.15rem;
    margin-bottom:40px;
}

/* Sidebar */
section[data-testid="stSidebar"]{
    background: rgba(255,255,255,0.75);
    backdrop-filter: blur(20px);
    border-right: 1px solid #EDE9FE;
}

/* Chat Messages */
.stChatMessage{
    border-radius:24px;
    padding:16px;
    background: rgba(255,255,255,0.7);
    backdrop-filter: blur(12px);
    box-shadow: 0 4px 15px rgba(0,0,0,0.05);
    margin-bottom:10px;
}

/* Chat Input */
[data-testid="stChatInput"]{
    border:none;
    border-radius:35px;
    background: rgba(255,255,255,0.9);
    box-shadow: 0 8px 20px rgba(124,131,253,0.12);
}

/* Buttons */
.stButton > button{
    width:100%;
    border-radius:18px;
    border:none;
    background: linear-gradient(
        90deg,
        #E9D5FF,
        #DBEAFE
    );
    color:#374151;
    transition:0.3s;
}

.stButton > button:hover{
    transform:translateY(-2px);
    box-shadow:0 8px 18px rgba(0,0,0,0.08);
}

/* File uploader */
[data-testid="stFileUploader"]{
    background: rgba(255,255,255,0.8);
    padding:15px;
    border-radius:20px;
    border:2px dashed #D8B4FE;
}

/* Alerts */
.stAlert{
    border-radius:18px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- IMPORTS ----------------
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

# ---------------- SESSION STATE ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "recent_chats" not in st.session_state:
    st.session_state.recent_chats = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

# ---------------- SIDEBAR ----------------
with st.sidebar:

    st.title("🍃 QueryLeaf AI")

    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.text_input(
        "🔍 Search Chats",
        placeholder="Search conversations..."
    )

    st.markdown("### 🕒 Recent Chats")

    if len(st.session_state.recent_chats) == 0:
        st.caption("No recent chats")

    for i, chat in enumerate(reversed(st.session_state.recent_chats[-5:])):
        st.button(
            f"💬 {chat[:30]}...",
            key=f"chat_{i}",
            use_container_width=True
        )

# ---------------- HEADER ----------------
if len(st.session_state.messages) == 0:

    st.markdown(
        """
        <div class='main-title'>🍃 QueryLeaf AI</div>
        <div class='subtitle'>
            Transform PDFs into Conversations
        </div>
        """,
        unsafe_allow_html=True
    )

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader(
    "📎 Upload PDF",
    type=["pdf"]
)

if uploaded_file:

    with st.spinner("Processing PDF..."):

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as tmp:

            tmp.write(uploaded_file.read())
            pdf_path = tmp.name

        pages = PyPDFLoader(pdf_path).load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(pages)

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        st.session_state.vector_store = (
            QdrantVectorStore.from_documents(
                documents=chunks,
                embedding=embeddings,
                url="http://localhost:6333",
                collection_name="pdf_collection",
                force_recreate=True
            )
        )

    st.success("✅ PDF uploaded successfully")

# ---------------- CHAT HISTORY ----------------
for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# ---------------- CHAT INPUT ----------------
query = st.chat_input("Message QueryLeaf AI...")

# ---------------- CHAT ----------------
if query:

    if st.session_state.vector_store is None:
        st.warning("Please upload a PDF first.")
        st.stop()

    st.session_state.messages.append(
        {
            "role": "user",
            "content": query
        }
    )

    st.session_state.recent_chats.append(query)

    with st.chat_message("user"):
        st.write(query)

    docs = st.session_state.vector_store.similarity_search(
        query,
        k=3
    )

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "system",
                "content":
                "You are a helpful assistant. Answer only from the provided context."
            },
            {
                "role": "user",
                "content":
                f"Context:\n{context}\n\nQuestion:\n{query}"
            }
        ]
    )

    answer = response.choices[0].message.content

    with st.chat_message("assistant"):

        placeholder = st.empty()
        full_text = ""

        for word in answer.split():
            full_text += word + " "
            placeholder.markdown(full_text + "▌")

        placeholder.markdown(full_text)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )