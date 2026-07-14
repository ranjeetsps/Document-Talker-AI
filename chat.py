import os
import streamlit as st
from dotenv import load_dotenv
from langchain_pinecone import PineconeVectorStore
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain import hub
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain

load_dotenv()

# Streamlit UI setup
st.set_page_config(page_title="DocuTalker", page_icon="🔍")
st.title("🔍 DocuTalker")


# Load available filenames from local file
filename_options = []
if os.path.exists("uploaded_files.txt"):
    with open("uploaded_files.txt", "r") as f:
        filename_options = sorted(list(set([line.strip() for line in f if line.strip()])))

# User Inputs
selected_filename = st.selectbox("Select a PDF file to narrow your query (optional):", options=["-- All Files --"] + filename_options)
query = st.text_input("Enter your query:")
youtube = st.checkbox('youtube?')


# Run query
if query:
    with st.spinner("Searching..."):
        index_number = 'youtube' if youtube else os.environ['INDEX_NAME']
        
        # Vector DB setup
        embeddings = OpenAIEmbeddings()
        vectorstore = PineconeVectorStore(
            index_name=index_number,
            embedding=embeddings
        )

        # Retrieval setup
        retrieval_prompt = hub.pull("langchain-ai/retrieval-qa-chat")
        combine_docs_chain = create_stuff_documents_chain(ChatOpenAI(), retrieval_prompt)

        # Use filter only if filename is provided
        search_kwargs = {}
        if selected_filename != '-- All Files --':
            search_kwargs["filter"] = {"source_file": selected_filename}

        retriever = vectorstore.as_retriever(search_kwargs=search_kwargs)
        retrieval_chain = create_retrieval_chain(retriever=retriever, combine_docs_chain=combine_docs_chain)

        result = retrieval_chain.invoke({"input": query})

        # Display answer
        st.markdown("### 💡 Answer")
        st.write(result.get("answer", "No answer returned."))

        # Optional: Show retrieved context and sources
        if "context" in result:
            with st.expander("📄 Retrieved Context with Sources"):
                for i, doc in enumerate(result["context"], 1):
                    source = doc.metadata.get("source_file", "Unknown source")
                    st.markdown(f"**Document {i}:**")
                    st.write(doc.page_content)
                    st.markdown(f"*Source:* `{source}`")
                    st.markdown("---")


