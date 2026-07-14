import os
import streamlit as st
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
import traceback

load_dotenv()

st.title("📺 YouTube Transcript Uploader")

index_name = 'youtube'

uploaded_file_path = "uploaded_files.txt"
embeddings = OpenAIEmbeddings()

youtube_url = st.text_input("🎥 Enter a YouTube video URL:")

with st.expander('📐 Configuration'):
    chunk_size = st.number_input("Enter chunk size:", value=1000, step=100)
    chunk_overlap = st.number_input("Enter chunk overlap:", value=0, step=50)

def extract_video_id(url):
    from urllib.parse import urlparse, parse_qs
    query = urlparse(url)
    if query.hostname == 'youtu.be':
        return query.path[1:]
    if query.hostname in ['www.youtube.com', 'youtube.com']:
        if query.path == '/watch':
            return parse_qs(query.query).get('v', [None])[0]
        elif query.path.startswith('/embed/'):
            return query.path.split('/')[2]
        elif query.path.startswith('/v/'):
            return query.path.split('/')[2]
    return None

def save_uploaded_source(name):
    with open(uploaded_file_path, "a") as f:
        f.write(f"{name}\n")

def split_and_store(documents, source_name):
    for doc in documents:
        doc.metadata["source_file"] = source_name

    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    texts = splitter.split_documents(documents)

    PineconeVectorStore.from_documents(texts, embeddings, index_name=index_name)
    st.success(f"✅ Uploaded and indexed `{source_name}`.")
    save_uploaded_source(source_name)

if youtube_url:
    with st.spinner("📤 Loading transcript..."):
        try:
            video_id = extract_video_id(youtube_url)
            print(f"{video_id=}")
            transcript_list = YouTubeTranscriptApi.get_transcript(video_id)
            print(f"{transcript_list=} ")
            content = "\n".join([item['text'] for item in transcript_list])
            document = Document(page_content=content, metadata={"source_file": video_id})
            split_and_store([document], video_id)
        except Exception as e:
            traceback.print_exc()

            st.error(f"❌ Failed to fetch transcript: {e}")
            st.info("📌 Make sure the video has subtitles and is not private.")

# Uploaded history
uploaded_files = []
if os.path.exists(uploaded_file_path):
    with open(uploaded_file_path, "r") as f:
        uploaded_files = list(set(line.strip() for line in f if line.strip()))

if uploaded_files:
    with st.expander('🗂️ Uploaded YouTube Videos'):
        for f in sorted(uploaded_files):
            st.markdown(f"- `{f}`")

    with st.expander('🗑️ Delete from Index'):
        vectorstore = PineconeVectorStore(index_name=index_name, embedding=embeddings)
        selected_file = st.selectbox("Select a video to delete:", ["-- All Videos --"] + uploaded_files)
        confirm = st.checkbox(f"Yes, I want to delete {'all videos' if selected_file == '-- All Videos --' else f'`{selected_file}`'}")

        if st.button("🗑️ Delete"):
            if confirm:
                with st.spinner("Deleting vectors..."):
                    if selected_file == "-- All Videos --":
                        vectorstore.delete(delete_all=True)
                        if os.path.exists(uploaded_file_path):
                            os.remove(uploaded_file_path)
                        st.success("✅ All videos deleted from index.")
                    else:
                        vectorstore.delete(filter={"source_file": selected_file})
                        if os.path.exists(uploaded_file_path):
                            with open(uploaded_file_path, "r") as f:
                                lines = f.readlines()
                            with open(uploaded_file_path, "w") as f:
                                for line in lines:
                                    if line.strip() != selected_file:
                                        f.write(line)
                        st.success(f"✅ `{selected_file}` deleted from index.")
            else:
                st.warning("⚠️ Please confirm the deletion.")
else:
    st.warning("No YouTube videos found in index.")
