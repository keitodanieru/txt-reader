import streamlit as st
import os
import csv
import io
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# Load .env for local development
load_dotenv()

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="📄 Document Q&A",
    page_icon="📄",
    layout="centered"
)

# --- CUSTOM CSS ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

* { font-family: 'Inter', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #1a1a2e 50%, #16213e 100%);
}

/* Header styling */
h1 {
    background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 700;
    letter-spacing: -0.5px;
}

/* Upload area */
[data-testid="stFileUploader"] {
    border: 2px dashed rgba(102, 126, 234, 0.4);
    border-radius: 16px;
    padding: 20px;
    background: rgba(255, 255, 255, 0.03);
    transition: all 0.3s ease;
}
[data-testid="stFileUploader"]:hover {
    border-color: rgba(102, 126, 234, 0.8);
    background: rgba(102, 126, 234, 0.05);
}

/* Chat input */
[data-testid="stChatInput"] textarea {
    background: rgba(255, 255, 255, 0.05) !important;
    border: 1px solid rgba(102, 126, 234, 0.3) !important;
    border-radius: 12px !important;
    color: #e0e0e0 !important;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 8px;
    backdrop-filter: blur(10px);
}

/* Success/warning/info boxes */
.stAlert {
    border-radius: 12px;
    border: none;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: rgba(15, 12, 41, 0.95);
    border-right: 1px solid rgba(102, 126, 234, 0.2);
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 8px 24px;
    font-weight: 500;
    transition: all 0.3s ease;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(102, 126, 234, 0.35);
}

/* Spinner */
.stSpinner > div {
    border-top-color: #667eea !important;
}

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(102, 126, 234, 0.3); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ────────────────────────────────────────────
# SIDEBAR
# ────────────────────────────────────────────
st.sidebar.markdown("## ⚙️ Settings")

# API key: prefer env var, fall back to sidebar input
env_key = os.getenv("GROQ_API_KEY", "")
api_key = st.sidebar.text_input(
    "Groq API Key",
    value=env_key,
    type="password",
    help="Get a free key at console.groq.com/keys",
)

model_choice = st.sidebar.selectbox(
    "Model",
    ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "gemma2-9b-it", "mixtral-8x7b-32768"],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.caption("Built with Streamlit · Groq · LangChain")


# ────────────────────────────────────────────
# SESSION STATE
# ────────────────────────────────────────────
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "file_name" not in st.session_state:
    st.session_state.file_name = None


# ────────────────────────────────────────────
# HELPER FUNCTIONS
# ────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_embeddings():
    """Load the free HuggingFace embedding model (runs locally)."""
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


def extract_text(uploaded_file) -> str:
    """Read the uploaded file and return its text content."""
    name = uploaded_file.name.lower()

    if name.endswith(".txt"):
        return uploaded_file.getvalue().decode("utf-8", errors="replace")

    elif name.endswith(".csv"):
        content = uploaded_file.getvalue().decode("utf-8", errors="replace")
        reader = csv.reader(io.StringIO(content))
        rows = list(reader)
        # Convert CSV rows to a readable text representation
        if not rows:
            return ""
        text_parts = []
        headers = rows[0]
        text_parts.append("Columns: " + ", ".join(headers))
        text_parts.append(f"Total rows: {len(rows) - 1}")
        text_parts.append("")
        for i, row in enumerate(rows[1:], 1):
            row_text = " | ".join(
                f"{headers[j]}: {val}" if j < len(headers) else val
                for j, val in enumerate(row)
            )
            text_parts.append(f"Row {i}: {row_text}")
        return "\n".join(text_parts)

    elif name.endswith(".pdf"):
        try:
            from PyPDF2 import PdfReader
            reader = PdfReader(uploaded_file)
            pages = []
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    pages.append(text)
            return "\n\n".join(pages)
        except ImportError:
            st.error("PyPDF2 is not installed. Run `pip install PyPDF2`.")
            return ""
    else:
        st.error(f"Unsupported file type: {name}")
        return ""


def build_vectorstore(text: str):
    """Chunk the text and build a FAISS vector store."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(text)
    docs = [Document(page_content=chunk) for chunk in chunks]
    embeddings = load_embeddings()
    vectorstore = FAISS.from_documents(docs, embeddings)
    return vectorstore


# ────────────────────────────────────────────
# MAIN UI
# ────────────────────────────────────────────
st.title("Document Q&A")
st.caption("Upload a document, then ask questions about it")

# --- FILE UPLOAD ---
uploaded_file = st.file_uploader(
    "Upload your document",
    type=["txt", "csv", "pdf"],
    help="Supported formats: .txt, .csv, .pdf",
)

if uploaded_file is not None:
    # Only re-process if a new file is uploaded
    if st.session_state.file_name != uploaded_file.name:
        if not api_key:
            st.warning("⚠️ Please enter your Groq API key in the sidebar first.")
            st.stop()

        with st.spinner("📖 Reading and indexing your document…"):
            raw_text = extract_text(uploaded_file)
            if not raw_text.strip():
                st.error("Could not extract any text from this file.")
                st.stop()

            st.session_state.vectorstore = build_vectorstore(raw_text)
            st.session_state.file_name = uploaded_file.name
            st.session_state.chat_history = []  # reset chat on new file

        st.success(
            f"✅ **{uploaded_file.name}** processed — "
            f"{len(raw_text):,} characters indexed. Ask away!"
        )

    # --- CHAT INTERFACE ---
    if st.session_state.vectorstore and api_key:
        # Display chat history
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        # Chat input
        user_question = st.chat_input("Ask a question about your document…")

        if user_question:
            # Show user message
            with st.chat_message("user"):
                st.markdown(user_question)
            st.session_state.chat_history.append(
                {"role": "user", "content": user_question}
            )

            # Retrieve relevant chunks and ask LLM
            with st.chat_message("assistant"):
                with st.spinner("Thinking…"):
                    try:
                        llm = ChatGroq(
                            temperature=0,
                            groq_api_key=api_key,
                            model_name=model_choice,
                        )
                        # Retrieve the 4 most relevant chunks
                        docs = st.session_state.vectorstore.similarity_search(
                            user_question, k=4
                        )
                        context = "\n\n".join(doc.page_content for doc in docs)
                        prompt = (
                            "Use the following document excerpts to answer the question. "
                            "If the answer is not in the excerpts, say so.\n\n"
                            f"--- DOCUMENT EXCERPTS ---\n{context}\n\n"
                            f"--- QUESTION ---\n{user_question}"
                        )
                        response = llm.invoke(prompt)
                        answer = response.content
                        st.markdown(answer)
                        st.session_state.chat_history.append(
                            {"role": "assistant", "content": answer}
                        )
                    except Exception as e:
                        error_msg = f"❌ Error: {e}"
                        st.error(error_msg)
                        st.session_state.chat_history.append(
                            {"role": "assistant", "content": error_msg}
                        )
    elif not api_key:
        st.warning("👈 Enter your Groq API key in the sidebar to start chatting.")

else:
    # No file uploaded yet — show a friendly prompt
    st.markdown(
        """
        <div style="
            text-align: center;
            padding: 60px 20px;
            color: rgba(255,255,255,0.5);
        ">
            <p style="font-size: 48px; margin-bottom: 16px;">📂</p>
            <p style="font-size: 18px; font-weight: 500;">
                Drop a file above to get started
            </p>
            <p style="font-size: 14px; margin-top: 8px;">
                Supports <b>.txt</b>, <b>.csv</b>, and <b>.pdf</b> files
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
