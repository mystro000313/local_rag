"""Streamlit UI for local-rag."""

from pathlib import Path

import streamlit as st

from local_rag.pipeline import ask, ingest
from local_rag.store import count, delete_document, list_documents, reset

st.set_page_config(
    page_title="local-rag",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- session state ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "last_error" not in st.session_state:
    st.session_state.last_error = None


# ---------- sidebar ----------
with st.sidebar:
    st.header("📚 Documents")

    # Live chunk counter
    try:
        chunk_count = count()
    except (OSError, ValueError, RuntimeError, KeyError) as e:
        chunk_count = 0
        st.session_state.last_error = f"Could not read store: {e}"

    st.metric("Chunks in store", chunk_count)

    st.divider()

    # ----- Upload & Ingest -----
    st.subheader("Add document")
    uploaded = st.file_uploader(
        "Upload PDF or TXT",
        type=["pdf", "txt"],
        accept_multiple_files=False,
        help="Supported formats: PDF and plain text.",
    )

    if uploaded is not None and st.button("🚀 Ingest document", 
                                          type="primary", use_container_width=True):
            save_dir = Path("data/pdfs")
            save_dir.mkdir(parents=True, exist_ok=True)
            fpath = save_dir / uploaded.name

            try:
                fpath.write_bytes(uploaded.getbuffer())

                with st.spinner(f"Ingesting **{uploaded.name}** …"):
                    n_chunks = ingest(fpath)

                if n_chunks > 0:
                    st.toast(
                        f"Successfully ingested {n_chunks} chunks from {uploaded.name}",
                        icon="✅",
                    )
                else:
                    st.toast(
                        f"No usable content found in {uploaded.name}",
                        icon="⚠️",
                    )

                st.session_state.last_error = None
                st.rerun()

            except (OSError, ValueError, RuntimeError, FileNotFoundError, TypeError) as e:
                st.session_state.last_error = f"Ingestion failed: {e}"
                st.error(st.session_state.last_error)

    st.divider()

    # ----- Document list + delete -----
    st.subheader("In the store")

    try:
        docs = list_documents()
    except (OSError, ValueError, RuntimeError, KeyError) as e:
        docs = []
        st.session_state.last_error = f"Could not list documents: {e}"

    if not docs:
        st.caption("_No documents yet._")
    else:
        for doc in docs:
            name = doc.get("document_name", "unknown")
            n_chunks = doc.get("chunk_count", "?")

            col1, col2 = st.columns([5, 1])
            with col1:
                st.markdown(f"📄 **{name}** (`{n_chunks} chunks`)")
            with col2:
                if st.button("🗑️", key=f"delete_{name}", help=f"Delete {name}"):
                    try:
                        delete_document(name)
                        st.toast(f"Deleted **{name}**", icon="🗑️")
                        st.rerun()
                    except (OSError, ValueError, RuntimeError, KeyError) as e:
                        st.session_state.last_error = f"Delete failed: {e}"
                        st.error(st.session_state.last_error)

    st.divider()

    # ----- Dangerous actions -----
    st.subheader("Danger zone")

    col_a, col_b = st.columns(2)

    with col_a:
        if st.button("🧹 Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.toast("Chat history cleared", icon="🧹")
            st.rerun()

    with col_b:
        if st.button("⚠️ Reset store", use_container_width=True):
            st.session_state.confirm_reset = True

    if st.session_state.get("confirm_reset"):
        st.warning("This will permanently delete **all** documents and chat history.")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Yes, reset everything", type="primary"):
                try:
                    reset()
                    st.session_state.messages = []
                    st.session_state.confirm_reset = False
                    st.toast("Store has been reset", icon="⚠️")
                    st.rerun()
                except (OSError, ValueError, RuntimeError, KeyError) as e:
                    st.session_state.last_error = f"Reset failed: {e}"
                    st.error(st.session_state.last_error)
        with c2:
            if st.button("Cancel"):
                st.session_state.confirm_reset = False
                st.rerun()


# ---------- main: chat interface ----------
st.title("📄 local-rag")
st.caption("Ask questions about your documents. Everything runs fully local.")

# Show last error (if any) at the top
if st.session_state.last_error:
    st.error(st.session_state.last_error)
    if st.button("Dismiss error"):
        st.session_state.last_error = None
        st.rerun()

# Replay existing chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
if question := st.chat_input("Ask a question about your documents…"):
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            answer = st.write_stream(ask(question))
            st.session_state.messages.append(
                {"role": "assistant", "content": answer}
            )
            st.session_state.last_error = None
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, StopIteration) as e:
            error_msg = f"Failed to generate answer: {e}"
            st.session_state.last_error = error_msg
            st.error(error_msg)