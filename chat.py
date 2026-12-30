"""Streamlit chat UI for the Legal/Finance Document Intelligence system."""
import streamlit as st

from query import answer

st.set_page_config(page_title="Legal/Finance Document Intelligence",
                   page_icon="⚖️", layout="centered")
st.title("⚖️ Legal/Finance Document Intelligence")
st.caption("Ask questions about 5 real SEC 10-K filings (Apple, Microsoft, JPMorgan, "
           "Walmart, Pfizer). Fully local: qwen2.5:3b + nomic-embed-text + ChromaDB. Zero API cost.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if q := st.chat_input("e.g. What risks does Apple identify related to its supply chain?"):
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving chunks + generating on local CPU (~30–60s)..."):
            text, retrieved = answer(q, history=st.session_state.messages[:-1])
        st.markdown(text)
        with st.expander("🔍 View sources"):
            for doc, m, d in retrieved:
                st.markdown(f"**{m['source']} · chunk {m['chunk_index']} · relevance {d:.3f}**")
                st.caption(doc[:300] + " ...")
    st.session_state.messages.append({"role": "assistant", "content": text})