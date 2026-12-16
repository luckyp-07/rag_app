%%writefile app.py
import streamlit as st
import os
import tempfile
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Page Configuration
st.set_page_config(page_title="Gemini PDF RAG Chatbot", layout="wide")
st.title("📚 Interactive PDF RAG Chatbot")
st.write("Upload a PDF, automatically index it, and ask questions with Gemini!")

# Sidebar for Configuration
with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input("Enter Gemini API Key:", type="password")
    uploaded_file = st.file_uploader("Upload your PDF:", type=["pdf"])

# Initialize Session States
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Process Uploaded PDF File
if uploaded_file and api_key:
    if st.session_state.vector_store is None:
        with st.spinner("Processing and indexing PDF... Please wait."):
            # Save file to temporary path
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.read())
                tmp_path = tmp_file.name

            try:
                # 1. Load PDF
                loader = PyPDFLoader(tmp_path)
                documents = loader.load()

                # 2. Split Document
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
                chunks = text_splitter.split_documents(documents)

                # 3. Create Embeddings and FAISS DB
                embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001", google_api_key=api_key)
                vector_store = FAISS.from_documents(chunks, embedding=embeddings)
                st.session_state.vector_store = vector_store
                st.success("PDF successfully indexed! You can now start querying.")
            except Exception as e:
                st.error(f"Error processing PDF: {str(e)}")
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

elif not api_key:
    st.warning("⚠️ Please provide your Gemini API Key in the sidebar to get started.")

# Chat Interface
if st.session_state.vector_store is not None:
    st.write("--- ")
    query = st.chat_input("Ask something about the document...")

    if query:
        with st.spinner("Thinking..."):
            try:
                # Setup Chain Components
                retriever = st.session_state.vector_store.as_retriever(search_kwargs={"k": 3})
                llm = ChatGoogleGenerativeAI(model="gemini-flash-lite-latest", google_api_key=api_key)
                prompt = ChatPromptTemplate.from_template("""
                Answer the question using only the context below:
                Context: {context}
                Question: {question}
                """)

                # Simple LCEL Chain
                rag_chain = (
                    {
                        "context": retriever | (lambda docs: "\n\n".join(d.page_content for d in docs)),
                        "question": RunnablePassthrough()
                    }
                    | prompt
                    | llm
                    | StrOutputParser()
                )

                # Generate Response
                response = rag_chain.invoke(query)

                # Retrieve source pages
                retrieved_docs = retriever.invoke(query)
                sources = [str(doc.metadata.get('page', 0) + 1) for doc in retrieved_docs]
                unique_sources = ", ".join(sorted(list(set(sources))))

                # Append to Chat History
                st.session_state.chat_history.append(("User", query, None))
                st.session_state.chat_history.append(("Assistant", response, unique_sources))
            except Exception as e:
                st.error(f"An error occurred: {str(e)}")

    # Display Chat History
    for role, text, source in reversed(st.session_state.chat_history):
        if role == "User":
            st.markdown(f"**👤 You**: {text}")
        else:
            st.markdown(f"**🤖 Assistant**: {text}")
            if source:
                st.markdown(f"*Source pages: {source}* ")
            st.markdown("--- ")
