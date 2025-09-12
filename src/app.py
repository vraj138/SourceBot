#!/usr/bin/env python3
"""
streamlit_app.py

Streamlit UI for IRS RAG Chatbot.
"""

import os
import streamlit as st
from rag_chatbot import IRSRagChatbot

# --- Page config ---
st.set_page_config(page_title="IRS RAG Chatbot", page_icon="🤖", layout="wide")

# --- Sidebar config ---
st.sidebar.title("⚙️ Chatbot Settings")
chroma_dir = st.sidebar.text_input("Chroma DB Directory", "data/chroma_db_sectioned")
model = st.sidebar.text_input("Model ID", "gemini-1.5-flash")
top_k = st.sidebar.slider("Top K (retrieved chunks)", 2, 12, 6)
temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.1)
part_hint = st.sidebar.text_input("Force Part Filter (optional, e.g. part20)", "")

if "bot" not in st.session_state:
    try:
        st.session_state.bot = IRSRagChatbot(
            chroma_dir=chroma_dir,
            model=model,
            temperature=temperature,
        )
    except Exception as ex:
        st.error(f"Failed to initialize chatbot: {ex}")

# --- Chat history ---
if "history" not in st.session_state:
    st.session_state.history = []

st.title("🤖 IRS RAG Chatbot")
st.markdown("Ask questions about the IRS Internal Revenue Manual (IRM).")

# --- Chat input ---
user_input = st.chat_input("Type your question here...")
if user_input:
    bot: IRSRagChatbot = st.session_state.bot
    with st.spinner("Searching IRS manual..."):
        response = bot.ask(
            question=user_input,
            top_k=top_k,
            part_hint=part_hint or None,
        )
    st.session_state.history.append((user_input, response))

# --- Display chat history ---
for q, resp in st.session_state.history:
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        st.markdown(resp["answer"])
        st.caption(f"Confidence: {resp['confidence']:.1%}")

        # Sources
        if resp.get("sources"):
            with st.expander("Sources"):
                for s in resp["sources"]:
                    sec = f" (Section {s.get('section')})" if s.get("section") else ""
                    url = f" - [link]({s['url']})" if s.get("url") else ""
                    st.markdown(f"- **{s['title']}**{sec}{url}")

# --- Extra sidebar actions ---
if st.sidebar.button("Clear History"):
    st.session_state.history.clear()
    st.experimental_rerun()
