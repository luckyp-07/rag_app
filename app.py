import streamlit as st
import os
from dotenv import load_dotenv
 
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
 
 
# Step 1: Load Gemini API Key
 
load_dotenv()
 
api_key = os.getenv("GEMINI_API_KEY")
 
if not api_key:
    st.error("Gemini API key not found in .env file")
    st.stop()
 
 
# Step 2: Streamlit Configuration
 
st.set_page_config(
    page_title="College Handbook Chatbot",
    page_icon="📚"
)
 
st.title("📚 College Handbook RAG Chatbot")
 
st.write(
    "Ask questions about your college handbook using Gemini AI."
)
 
 
# Step 3: Load PDF from Codespaces
 
PDF_PATH = "Sample_College_Student_Handbook.pdf"
 
 
@st.cache_resource
def initialize_rag():
 
    # Load PDF
 
    loader = PyPDFLoader(PDF_PATH)
 
    documents = loader.load()
 
    # Step 4: Split Documents
 
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )
 
    chunks = text_splitter.split_documents(documents)
 
    # Step 5: Gemini Embeddings
 
    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        google_api_key=api_key
    )
 
    # Step 6: FAISS Vector Store
 
    vector_store = FAISS.from_documents(
        chunks,
        embedding=embeddings
    )
 
    # Step 7: Retriever
 
    retriever = vector_store.as_retriever(
        search_kwargs={"k": 2}
    )
 
    # Step 8: Gemini LLM
 
    llm = ChatGoogleGenerativeAI(
        model="gemini-flash-lite-latest",
        google_api_key=api_key
    )
 
    # Step 9: Prompt Template
 
    prompt = ChatPromptTemplate.from_template("""
    Answer the question using only the context below.
 
    If the answer is not available in the context,
    say "Answer not found in the document."
 
    Context:
    {context}
 
    Question:
    {question}
    """)
 
    # Step 10: RAG Chain
 
    rag_chain = (
        {
            "context": retriever | (
                lambda docs: "\n\n".join(
                    d.page_content for d in docs
                )
            ),
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )
 
    return rag_chain
 
 
# Step 11: Initialize RAG
 
try:
 
    rag_chain = initialize_rag()
 
    st.success("College Handbook Loaded Successfully!")
 
except Exception as e:
 
    st.error(f"Error loading document: {e}")
    st.stop()
 
 
# Step 12: Chat History
 
if "messages" not in st.session_state:
 
    st.session_state.messages = []
 
 
# Display Previous Messages
 
for message in st.session_state.messages:
 
    with st.chat_message(message["role"]):
 
        st.write(message["content"])
 
 
# Step 13: User Question
 
query = st.chat_input(
    "Ask a question about your college handbook..."
)
 
 
if query:
 
    st.session_state.messages.append({
        "role": "user",
        "content": query
    })
 
    with st.chat_message("user"):
 
        st.write(query)
 
 
    # Step 14: Generate Answer
 
    with st.chat_message("assistant"):
 
        with st.spinner("Generating answer..."):
 
            try:
 
                answer = rag_chain.invoke(query)
 
                st.write(answer)
 
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })
 
            except Exception as e:
 
                st.error(f"Error generating answer: {e}")
 
