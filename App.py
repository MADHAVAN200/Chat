import streamlit as st
from io import BytesIO

# Custom avatars URLs or paths
AI_AVATAR_URL = "C:\\Users\\madha\\Downloads\\Chat with PDF\\avatars\\image.png"
USER_AVATAR_URL = "C:\\Users\\madha\\Downloads\\Chat with PDF\\avatars\\Patrick.jpg"

# Import your backend logic for PDF processing, embedding, vector store, querying
from src.ingest import extract_text_from_pdf, clean_text, chunk_text
from src.embed import Embedder
from src.vector_store import FaissVectorStore
from src.query import QueryProcessor

st.set_page_config(page_title="Multi-Chat with Multiple PDFs", layout="wide")
st.title("Chat With PDFs")

# Initialize session state
if "chats" not in st.session_state:
    st.session_state.chats = {}  # {chat_id: {...}}

if "current_chat_id" not in st.session_state:
    st.session_state.current_chat_id = None


def create_new_chat():
    chat_id = str(len(st.session_state.chats) + 1)
    st.session_state.chats[chat_id] = {
        "name": f"Chat {chat_id}",
        "messages": [
            {"role": "assistant", "content": "Hello! Upload PDFs and start chatting."}
        ],
        "chunks": None,
        "vector_store": None,
        "query_processor": None,
    }
    st.session_state.current_chat_id = chat_id


# Sidebar: chat list, rename, new chat, multi pdf upload
st.sidebar.header("Chats")

if st.sidebar.button("New Chat"):
    create_new_chat()

if not st.session_state.chats:
    create_new_chat()

chat_ids = list(st.session_state.chats.keys())
chat_names = [st.session_state.chats[cid]["name"] for cid in chat_ids]

# Select current chat
current_index = chat_ids.index(st.session_state.current_chat_id) if st.session_state.current_chat_id in chat_ids else 0
selected_index = st.sidebar.radio(
    "Select Chat",
    options=range(len(chat_ids)),
    index=current_index,
    format_func=lambda i: st.session_state.chats[chat_ids[i]]["name"],
)

current_chat_id = chat_ids[selected_index]
st.session_state.current_chat_id = current_chat_id
current_chat = st.session_state.chats[current_chat_id]

# Rename current chat input
new_name = st.sidebar.text_input(
    "Rename current chat",
    value=current_chat["name"],
    max_chars=30,
    key=f"rename_{current_chat_id}"
)
if new_name != current_chat["name"]:
    current_chat["name"] = new_name

# Multiple PDF upload slot
if current_chat["chunks"] is None:
    uploaded_files = st.sidebar.file_uploader(
        "Upload one or more PDF files", type=["pdf"], accept_multiple_files=True
    )
    if uploaded_files:
        with st.spinner("Processing PDFs..."):
            all_chunks = []
            for uploaded_file in uploaded_files:
                raw_text = extract_text_from_pdf(BytesIO(uploaded_file.read()))
                cleaned_text = clean_text(raw_text)
                chunks = chunk_text(cleaned_text, chunk_size=200)
                all_chunks.extend(chunks)

        st.sidebar.success(f"Processed {len(uploaded_files)} PDFs, {len(all_chunks)} chunks created.")

        with st.spinner("Building vector store..."):
            embedder = Embedder()
            embeddings = embedder.embed_text(all_chunks)
            vector_store = FaissVectorStore()
            vector_store.add(embeddings, all_chunks)
        st.sidebar.success("Vector store built.")

        query_processor = QueryProcessor()
        query_processor.vector_store = vector_store

        # Save combined data into current chat
        current_chat["chunks"] = all_chunks
        current_chat["vector_store"] = vector_store
        current_chat["query_processor"] = query_processor
        current_chat["messages"].append(
            {"role": "assistant", "content": f"{len(uploaded_files)} PDFs processed successfully, you can start asking questions now."}
        )
else:
    query_processor = current_chat["query_processor"]

# Main chat area
st.markdown("---")
st.markdown(f"### {current_chat['name']}")

for msg in current_chat["messages"]:
    if msg["role"] == "user":
        st.chat_message("user", avatar=USER_AVATAR_URL).write(msg["content"])
    else:
        st.chat_message("assistant", avatar=AI_AVATAR_URL).write(msg["content"])

if current_chat["chunks"] is None:
    st.info("Please upload one or more PDF files in the sidebar to start chatting.")
    user_input = None
else:
    user_input = st.chat_input("Type your message here...")

if user_input:
    # Append user message
    current_chat["messages"].append({"role": "user", "content": user_input})
    st.chat_message("user", avatar=USER_AVATAR_URL).write(user_input)

    with st.spinner("Retrieving and summarizing..."):
        answer = query_processor.process_query(user_input)
    current_chat["messages"].append({"role": "assistant", "content": answer})
    st.chat_message("assistant", avatar=AI_AVATAR_URL).write(answer)
