

import streamlit as st
from PIL import Image
import base64
from io import BytesIO
from RAG import multimodal_rag
import streamlit.components.v1 as components
import os
os.environ["CHROMA_TELEMETRY_ENABLED"] = "false"


def multimodal_rag_qa(query):
    multimodal_rag_w_sources = multimodal_rag()
    response = multimodal_rag_w_sources.invoke({'input': query})
    return response



def show_base64_image(base64_string, thumb_width=200):
    try:
        image_data = base64.b64decode(base64_string)
        image = Image.open(BytesIO(image_data))

        # Convert to base64 URI
        buffered = BytesIO()
        image.save(buffered, format="PNG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode()
        img_uri = f"data:image/png;base64,{img_base64}"

        # Render thumbnail with click-to-open full image
        st.markdown(
            f"""
            <a href="{img_uri}" target="_blank">
                <img src="{img_uri}" width="{thumb_width}" style="border:1px solid #ccc; border-radius:10px; margin-bottom:10px;" />
            </a>
            """,
            unsafe_allow_html=True
        )

    except Exception as e:
        st.warning(f"Image failed to load: {e}")


def get_sample_base64_image():
    img = Image.new("RGB", (512, 512), color="skyblue")
    draw = ImageDraw.Draw(img)
    draw.text((50, 250), "Sample Image", fill="black")

    buffered = BytesIO()
    img.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode()

from PIL import ImageDraw
SAMPLE_BASE64_IMAGE = get_sample_base64_image()



# --- Streamlit Page Config ---
st.set_page_config(page_title="Multimodal RAG Chatbot", layout="wide")
st.set_page_config(page_title="Multimodal RAG Chatbot", layout="wide")

with st.sidebar:
    st.header("📘 Info")
    st.markdown("Lexi is a **Multimodal RAG System** created using the following documents:")

    st.markdown("---")
    st.markdown("### 📄 Source PDFs")
    components.iframe(
        "https://drive.google.com/file/d/1kDoApwqnxJOETluFptjZA43OubU2LvKb/preview",
        height=300,
        scrolling=True
    )



st.title("🤖 Lexi - Multimodal RAG Chatbot")

# --- Initialize chat history ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --- Chat input ---
query = st.chat_input("Ask a question...")

# --- Handle new query ---
if query:
    response = multimodal_rag_qa(query)
    answer = response["answer"]
    text_sources = response["context"]["texts"]
    img_sources = response["context"]["images"]

    st.session_state.chat_history.append({
        "query": query,
        "answer": answer,
        "text_sources": text_sources,
        "img_sources": img_sources,
    })

# --- Render chat history ---
for chat in st.session_state.chat_history:
    with st.chat_message("user"):
        st.markdown(chat["query"])

    with st.chat_message("assistant"):
        st.markdown("#### Answer:")
        st.markdown(chat["answer"])
        st.markdown("---")
        if chat["img_sources"]:
            with st.expander("📄 Show Img Sources"):
                st.markdown("**Image Sources:**")
                for img in chat["img_sources"]:
                    show_base64_image(img)

        with st.expander("📄 Show Sources"):
            if chat["text_sources"]:
                st.markdown("**Text Sources:**")
                for t in chat["text_sources"]:
                    st.markdown(t)


# from flask import Flask, request, jsonify
# from RAG import multimodal_rag

# app = Flask(__name__)

# @app.route('/api/multimodal-rag', methods=['POST'])
# def rag_endpoint():
#     query = request.json['query']
#     multimodal_rag_w_sources = multimodal_rag()
#     response = multimodal_rag_w_sources.invoke({'input': query})
#     return jsonify(response)

