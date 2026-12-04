import streamlit as st
from rag_engine import answer
st.set_page_config(page_title="Knowledge Assistant", page_icon="📚")
st.title("📚 Knowledge Assistant")
st.caption("Ask questions grounded in the documents you add to the data folder.")
q = st.text_input("Your question")
if st.button("Get answer") and q.strip():
    with st.spinner("Searching documents and generating an answer..."):
        try:
            result = answer(q)
            st.markdown(result["answer"])
            with st.expander("Retrieved context"):
                st.write(result["context"])
                st.json(result["sources"])
        except Exception as exc:
            st.error(str(exc))
