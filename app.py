
import streamlit as st
import os
import time
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_community.embeddings import HuggingFaceEmbeddings

# ====================================
# Load Environment Variables
# ====================================

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
print("KEY:", groq_api_key[:10])

# ====================================
# Streamlit Configuration
# ====================================

st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📚",
    layout="wide"
)

st.title("📚 PDF RAG Chatbot using Groq + HuggingFace Embeddings")

# ====================================
# Validate API Key
# ====================================

if not groq_api_key:
    st.error("GROQ_API_KEY not found in .env file")
    st.stop()

# ====================================
# LLM
# ====================================

llm = ChatGroq(
    groq_api_key=groq_api_key,
    model_name="llama-3.1-8b-instant"
)

# ====================================
# Prompt Template
# ====================================

prompt = ChatPromptTemplate.from_template(
    """
Answer the question based only on the provided context.

If the answer is not available in the context,
say:

"I could not find the answer in the provided documents."

<context>
{context}
</context>

Question:
{input}
"""
)

# ====================================
# Create Embeddings and Vector Store
# ====================================

def vector_embedding():

    if "vectors" not in st.session_state:

        with st.spinner("Loading PDFs and Creating Embeddings..."):

            pdf_folder = "./appsc_syll"

            if not os.path.exists(pdf_folder):
                st.error(f"Folder '{pdf_folder}' not found.")
                return

            # HuggingFace Embeddings
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )

            loader = PyPDFDirectoryLoader(pdf_folder)

            docs = loader.load()

            if len(docs) == 0:
                st.error("No PDF files found in folder.")
                return

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )

            final_documents = text_splitter.split_documents(docs)

            vectors = FAISS.from_documents(
                final_documents,
                embeddings
            )

            st.session_state.embeddings = embeddings
            st.session_state.docs = docs
            st.session_state.final_documents = final_documents
            st.session_state.vectors = vectors

        st.success(
            f"Vector Store Created Successfully! Total Chunks: {len(final_documents)}"
        )

# ====================================
# User Question
# ====================================

user_question = st.text_input(
    "Ask a question from your PDF documents"
)

# ====================================
# Create Embeddings Button
# ====================================

if st.button("Create Document Embeddings"):
    vector_embedding()

# ====================================
# Question Answering
# ====================================

if user_question:

    if "vectors" not in st.session_state:
        st.warning(
            "Please click 'Create Document Embeddings' first."
        )
        st.stop()

    document_chain = create_stuff_documents_chain(
        llm,
        prompt
    )

    retriever = st.session_state.vectors.as_retriever(
        search_kwargs={"k": 4}
    )

    retrieval_chain = create_retrieval_chain(
        retriever,
        document_chain
    )

    start = time.process_time()

    response = retrieval_chain.invoke(
        {"input": user_question}
    )

    end = time.process_time()

    st.subheader("Answer")

    st.write(response["answer"])

    st.info(
        f"Response Time: {end-start:.2f} seconds"
    )

    with st.expander("Retrieved Context Chunks"):

        for i, doc in enumerate(
            response["context"],
            start=1
        ):

            st.markdown(f"### Chunk {i}")

            st.write(doc.page_content)

            if "source" in doc.metadata:
                st.caption(
                    f"Source: {doc.metadata['source']}"
                )

            st.write("---")
