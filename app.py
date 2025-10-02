import streamlit as st
from transformers import pipeline


@st.cache_resource
def load_model():
    return pipeline("question-answering", model="deepset/roberta-base-squad2")

model = load_model()

st.set_page_config(page_title="Question Answering App", page_icon="🤖", layout="centered")

st.title("🤖 Question Answering App")
st.markdown("Enter a text passage and ask a question about it.")


context = st.text_area("Context:", height=200, placeholder="Paste your text here...")

question = st.text_input("Question:", placeholder="Type your question here...")

if st.button("Get Answer"):
    if context.strip() == "" or question.strip() == "":
        st.warning("Please provide both context and a question.")
    else:
        with st.spinner("Processing..."):
            result = model(question=question, context=context)
        st.success("Answer:")
        st.write(result["answer"])
        st.caption(f"Score: {round(result['score'], 3)}")
