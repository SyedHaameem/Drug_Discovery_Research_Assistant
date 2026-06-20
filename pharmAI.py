import streamlit as st
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_pinecone import PineconeVectorStore
from langchain_classic.chains  import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.tools import DuckDuckGoSearchRun
from research_sources import get_research_context
import pdfplumber

# ── load env ──────────────────────────────────────────────
load_dotenv()
GROQ_API_KEY    = os.getenv("GROQ_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")

# ── page config ───────────────────────────────────────────
st.set_page_config(
    page_title="PharmAI - Intelligent Drug Discovery Research Assistant ",
    page_icon="🧬",
    layout="wide"
)

# ── custom CSS ────────────────────────────────────────────
st.markdown("""
<style>
/* ---- global background ---- */
.stApp {
    background: linear-gradient(135deg, #0a1f0a 0%, #0d2b0d 50%, #0a1a1f 100%);
    color: #e0ffe0;
}

/* ---- sidebar ---- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #061406 0%, #0a1f0a 100%);
    border-right: 1px solid #1a4d1a;
}

/* ---- header banner ---- */
.pharmai-header {
    background: linear-gradient(90deg, #0d3d0d, #1a5c1a, #0d3d0d);
    border: 1px solid #2d8a2d;
    border-radius: 15px;
    padding: 25px;
    text-align: center;
    margin-bottom: 25px;
    box-shadow: 0 0 30px rgba(45, 138, 45, 0.3);
}

.pharmai-title {
    font-size: 2.8em;
    font-weight: 800;
    color: #4dff4d;
    text-shadow: 0 0 20px rgba(77, 255, 77, 0.5);
    margin: 0;
}

.pharmai-subtitle {
    font-size: 1.1em;
    color: #90ee90;
    margin-top: 8px;
}

/* ---- molecule icons row ---- */
.molecule-row {
    display: flex;
    justify-content: center;
    gap: 30px;
    font-size: 2em;
    margin: 15px 0;
}

/* ---- info cards ---- */
.info-card {
    background: rgba(13, 61, 13, 0.6);
    border: 1px solid #2d8a2d;
    border-radius: 10px;
    padding: 15px;
    margin: 10px 0;
    backdrop-filter: blur(10px);
}

.info-card h4 {
    color: #4dff4d;
    margin: 0 0 8px 0;
}

.info-card p {
    color: #90ee90;
    margin: 0;
    font-size: 0.9em;
}

/* ---- source badges ---- */
.source-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 12px;
    font-size: 0.8em;
    font-weight: 600;
    margin: 3px;
}

.badge-pdf    { background: #1a4d1a; color: #4dff4d; border: 1px solid #4dff4d; }
.badge-web    { background: #1a3d4d; color: #4ddfff; border: 1px solid #4ddfff; }
.badge-arxiv  { background: #4d1a1a; color: #ff8080; border: 1px solid #ff8080; }
.badge-wiki   { background: #3d3d1a; color: #ffff80; border: 1px solid #ffff80; }

/* ---- chat messages ---- */
.chat-user {
    background: rgba(13, 61, 13, 0.7);
    border: 1px solid #2d8a2d;
    border-radius: 15px 15px 5px 15px;
    padding: 12px 16px;
    margin: 8px 0;
    color: #e0ffe0;
}

.chat-assistant {
    background: rgba(10, 30, 10, 0.8);
    border: 1px solid #1a5c1a;
    border-radius: 15px 15px 15px 5px;
    padding: 12px 16px;
    margin: 8px 0;
    color: #c8ffc8;
}

/* ---- buttons ---- */
.stButton > button {
    background: linear-gradient(90deg, #1a5c1a, #2d8a2d);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    transition: all 0.3s;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #2d8a2d, #4daa4d);
    box-shadow: 0 0 15px rgba(45, 138, 45, 0.5);
    transform: translateY(-1px);
}

/* ---- file uploader ---- */
[data-testid="stFileUploader"] {
    background: rgba(13, 61, 13, 0.4);
    border: 2px dashed #2d8a2d;
    border-radius: 10px;
    padding: 10px;
}

/* ---- text input ---- */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    background: rgba(13, 61, 13, 0.4);
    border: 1px solid #2d8a2d;
    color: #e0ffe0;
    border-radius: 8px;
}

/* ---- spinner ---- */
.stSpinner > div {
    border-top-color: #4dff4d !important;
}

/* ---- success/info boxes ---- */
.stSuccess { background: rgba(13, 61, 13, 0.6) !important; }
.stInfo    { background: rgba(10, 30, 40, 0.6) !important; }
</style>
""", unsafe_allow_html=True)


# ── helper functions ──────────────────────────────────────
def read_pdf(uploaded_file):
    docs = []
    with pdfplumber.open(uploaded_file) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            tables = page.extract_tables()
            table_text = "\n".join([
                "\n".join(["\t".join(cell if cell is not None else "" for cell in row) for row in table])
                for table in tables if table
            ]) if tables else ""
            content = f"{text}\n\n{table_text}".strip()
            if content:
                docs.append(Document(page_content=content, metadata={"page": i + 1}))
    return docs


def make_chunks(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    return [Document(page_content=c.page_content, metadata=c.metadata) for c in chunks]


@st.cache_resource(show_spinner=False)
def build_chain(_uploaded_file_content, filename):
    # build the full RAG chain - cached so it only runs once per PDF
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    import tempfile, io
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(_uploaded_file_content)
        tmp_path = tmp.name

    with pdfplumber.open(tmp_path) as pdf:
        docs = []
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            content = text.strip()
            if content:
                docs.append(Document(page_content=content, metadata={"page": i+1}))

    chunks = make_chunks(docs)

    vectorstore = PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        index_name=PINECONE_INDEX_NAME
    )

    llm = ChatGroq(
        model_name="llama-3.1-8b-instant",
        temperature=0.75,
        api_key=GROQ_API_KEY
    )

    system_prompt = """You are PharmAI, an expert AI research assistant specializing in 
    drug discovery, pharmaceutical research, and biomedical sciences.
    
    Use the provided context from multiple sources to give accurate, detailed answers.
    Always mention which source your information comes from.
    If information conflicts between sources, highlight the differences.
    If you don't know something, say so clearly.
    
    Retrieved Context: {context}
    Additional Context (Web + arXiv + Wikipedia): {additional_context}
    """

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}\n\nRetrieved Context: {context}\n\nAdditional Context: {additional_context}"),
    ])

    qa_chain = create_stuff_documents_chain(llm, prompt)
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})
    return create_retrieval_chain(retriever, qa_chain)


def check_search_needed(chain, question):
    prompt = f"""Determine if this question needs external web search beyond the document.
    If yes, output <SEARCH> followed by keywords.
    If no, output nothing.
    Question: {question}"""

    result = chain.invoke({"input": prompt, "additional_context": ""})
    answer = result["answer"]

    if "<SEARCH>" in answer:
        terms = answer.split("<SEARCH>")[1].strip().replace('"', '')
        return True, terms
    return False, None


# ── session state ─────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chain" not in st.session_state:
    st.session_state.chain = None


# ── HEADER ────────────────────────────────────────────────
st.markdown("""
<div class="pharmai-header">
    <div class="molecule-row">🧬 💊 🔬 🧪 🦠 🔭 💉 🧫</div>
    <p class="pharmai-title">PharmAI</p>
    <p class="pharmai-subtitle">
        Intelligent Drug Discovery Research Assistant<br>
        <small>Powered by RAG • arXiv • Wikipedia • Web Search • Groq LLM</small>
    </p>
</div>
""", unsafe_allow_html=True)


# ── SIDEBAR ───────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🧬 PharmAI Control Panel")
    st.markdown("---")

    # model selection
    st.markdown("#### 🤖 Select LLM Model")
    model = st.selectbox("", [
        "llama-3.1-8b-instant",
        "llama-3.3-70b-versatile",
        "gemma2-9b-it",
        "mixtral-8x7b-32768",
        "deepseek-r1-distill-llama-70b"
    ], label_visibility="collapsed")

    st.markdown("---")

    # pdf upload
    st.markdown("#### 📄 Upload Research Paper")
    uploaded_file = st.file_uploader(
        "Upload PDF",
        type="pdf",
        label_visibility="collapsed"
    )

    st.markdown("---")

    # info cards
    st.markdown("""
    <div class="info-card">
        <h4>🔍 Knowledge Sources</h4>
        <p>
        <span class="source-badge badge-pdf">📄 PDF</span>
        <span class="source-badge badge-web">🌐 Web</span>
        <span class="source-badge badge-arxiv">📚 arXiv</span>
        <span class="source-badge badge-wiki">📖 Wiki</span>
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card">
        <h4>💡 Example Questions</h4>
        <p>
        • What is QSAR analysis?<br>
        • Latest deep learning for drug discovery?<br>
        • How does AlphaFold help drug design?<br>
        • What are biomarkers in clinical trials?
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()


# ── MAIN AREA ─────────────────────────────────────────────
col1, col2, col3 = st.columns([1, 2, 1])

with col2:

    # process uploaded PDF
    if uploaded_file:
        if st.session_state.chain is None:
            with st.spinner("🔬 Processing your research paper..."):
                file_content = uploaded_file.read()
                st.session_state.chain = build_chain(file_content, uploaded_file.name)
            st.success(f"✅ **{uploaded_file.name}** loaded successfully!")

        # display chat history
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                st.markdown(f'<div class="chat-user">🔬 <b>You:</b> {msg["content"]}</div>',
                           unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="chat-assistant">🧬 <b>PharmAI:</b> {msg["content"]}</div>',
                           unsafe_allow_html=True)

        # question input
        question = st.chat_input("Ask PharmAI about drug discovery...")

        if question and st.session_state.chain:
            # show user message
            st.markdown(f'<div class="chat-user">🔬 <b>You:</b> {question}</div>',
                       unsafe_allow_html=True)
            st.session_state.messages.append({"role": "user", "content": question})

            with st.spinner("🧬 PharmAI is researching..."):

                # check if web search needed
                needs_search, search_terms = check_search_needed(
                    st.session_state.chain, question
                )

                additional_context = ""
                sources_used = ["📄 PDF"]

                if needs_search:
                    # web search
                    try:
                        search_tool = DuckDuckGoSearchRun()
                        web_results = search_tool.run(search_terms)
                        additional_context += web_results
                        sources_used.append("🌐 Web")
                    except:
                        pass

                    # arXiv + Wikipedia
                    try:
                        research = get_research_context(search_terms)
                        if research:
                            additional_context += f"\n\n{research}"
                            sources_used.append("📚 arXiv")
                            sources_used.append("📖 Wikipedia")
                    except:
                        pass

                # get answer
                result = st.session_state.chain.invoke({
                    "input": question,
                    "additional_context": additional_context
                })
                answer = result["answer"]

            # show answer
            st.markdown(f'<div class="chat-assistant">🧬 <b>PharmAI:</b> {answer}</div>',
                       unsafe_allow_html=True)
            st.session_state.messages.append({"role": "assistant", "content": answer})

            # show sources used
            sources_html = " ".join([f'<span style="background:#1a4d1a;padding:2px 8px;border-radius:10px;font-size:0.8em;color:#90ee90">{s}</span>' for s in sources_used])
            st.markdown(f"<p style='color:#4d8a4d;font-size:0.8em'>Sources used: {sources_html}</p>",
                       unsafe_allow_html=True)

    else:
        # welcome screen when no PDF uploaded
        st.markdown("""
        <div style="text-align:center; padding: 60px 20px;">
            <div style="font-size:5em">🧬</div>
            <h2 style="color:#4dff4d">Welcome to PharmAI</h2>
            <p style="color:#90ee90; font-size:1.1em">
                Your intelligent drug discovery research assistant
            </p>
            <br>
            <div style="display:grid; grid-template-columns:1fr 1fr; gap:15px; text-align:left">
                <div style="background:rgba(13,61,13,0.6);border:1px solid #2d8a2d;border-radius:10px;padding:15px">
                    <h4 style="color:#4dff4d">📄 PDF Analysis</h4>
                    <p style="color:#90ee90;font-size:0.9em">Upload any research paper and ask questions about it</p>
                </div>
                <div style="background:rgba(13,61,13,0.6);border:1px solid #2d8a2d;border-radius:10px;padding:15px">
                    <h4 style="color:#4dff4d">🌐 Web Search</h4>
                    <p style="color:#90ee90;font-size:0.9em">Automatically searches the web for latest information</p>
                </div>
                <div style="background:rgba(13,61,13,0.6);border:1px solid #2d8a2d;border-radius:10px;padding:15px">
                    <h4 style="color:#4dff4d">📚 arXiv Papers</h4>
                    <p style="color:#90ee90;font-size:0.9em">Finds relevant academic research papers automatically</p>
                </div>
                <div style="background:rgba(13,61,13,0.6);border:1px solid #2d8a2d;border-radius:10px;padding:15px">
                    <h4 style="color:#4dff4d">📖 Wikipedia</h4>
                    <p style="color:#90ee90;font-size:0.9em">Pulls background knowledge from Wikipedia</p>
                </div>
            </div>
            <br>
            <p style="color:#4d8a4d">👈 Upload a PDF from the sidebar to get started!</p>
        </div>
        """, unsafe_allow_html=True)