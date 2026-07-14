import os
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
import tempfile

load_dotenv()

st.title("📥 Your Data")

index_name = os.environ["INDEX_NAME"]

with st.container(border=True):
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
    col1, col2 = st.columns([2, 2])
    with col2:
        with st.expander('Upload configuration (Advance)'):
            chunk_size = st.text_input("Enter chunk_size:", 1000)
            chunk_overlap = st.text_input("Enter chunk_overlap:", 0)


if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    loader = PyPDFLoader(tmp_path)
    documents = loader.load()

    # Add filename as metadata
    for doc in documents:
        doc.metadata["source_file"] = uploaded_file.name
    text_splitter = CharacterTextSplitter(
        separator="\n", chunk_size=int(chunk_size), chunk_overlap=int(chunk_overlap)
    )
    texts = text_splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings()

    try:
        PineconeVectorStore.from_documents(texts, embeddings, index_name=index_name)
        st.success(f"✅ Uploaded and indexed `{uploaded_file.name}`.")
        with open("uploaded_files.txt", "a") as f:
            f.write(f"{uploaded_file.name}\n")
    except Exception as e:
        st.error(f"❌ Error: {e}")


uploaded_file_path = "uploaded_files.txt"

# Load uploaded file names for dropdown
uploaded_files = []
if os.path.exists(uploaded_file_path):
    with open(uploaded_file_path, "r") as f:
        uploaded_files = list(set(line.strip() for line in f if line.strip()))

if uploaded_files:
    with st.expander('🗂️ Uploaded Files'):
        for f in sorted(uploaded_files):
            st.markdown(f"- `{f}`")
    with st.expander('Delete Files'):
        vectorstore = PineconeVectorStore(index_name=index_name, embedding=OpenAIEmbeddings())
        
        # Select a file to delete
        selected_file = st.selectbox("Select a source file to delete from the index:", options=["-- All Files --"] + uploaded_files)

        # Confirm action checkbox
        confirm = st.checkbox(f"Yes, I really want to delete {'all vectors' if selected_file == '-- All Files --' else f'vectors from `{selected_file}`'}")

        # Delete button
        if st.button("🗑️ Delete Vectors"):
            if confirm:
                with st.spinner("Deleting vectors..."):
                    if selected_file == "-- All Files --":
                        vectorstore.delete(delete_all=True)
                        # Remove all entries from file
                        if os.path.exists(uploaded_file_path):
                            os.remove(uploaded_file_path)

                        st.success("✅ All vectors deleted from index.")
                    else:
                        vectorstore.delete(filter={"source_file": selected_file})
                        # Remove only the selected file entry
                        if os.path.exists(uploaded_file_path):
                            with open(uploaded_file_path, "r") as f:
                                lines = f.readlines()
                            with open(uploaded_file_path, "w") as f:
                                for line in lines:
                                    if line.strip() != selected_file:
                                        f.write(line)
                        st.success(f"✅ Vectors from `{selected_file}` deleted.")
            else:
                st.warning("⚠️ Please confirm the deletion by checking the box.")


else:
    st.warning('No data found!')