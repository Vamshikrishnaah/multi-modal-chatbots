import sys
import os
import tempfile

# ---------------- PATH FIX ----------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ---------------- IMPORTS ----------------
import streamlit as st
from app.groq_client import GroqClient
from models.vision.clip_encoder import encode_image
from models.vision.amazon_indexer import AmazonFashionIndexer
from models.text.text_intent import extract_intent_entities
from models.audio.whisper_stt import transcribe_audio

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Retail Product Discovery & Recommendation Chatbot",
    layout="wide"
)

st.title("Retail Product Discovery & Recommendation Chatbot")
st.caption("Multimodal product discovery using text, image, and voice input")

groq = GroqClient()

# ---------------- TABS ----------------
tab1, tab2, tab3 = st.tabs(
    ["Text Search", "Image Search", "Voice Search"]
)

# =====================================================
# TEXT SEARCH
# =====================================================
with tab1:
    st.subheader("Text-Based Product Search")

    query = st.text_input("Describe the product you are looking for")

    if query:
        intent, entities = extract_intent_entities(query)
        response = groq.chat(
            f"User intent: {intent}, entities: {entities}. Recommend suitable fashion products."
        )
        st.info(response)

# =====================================================
# IMAGE SEARCH
# =====================================================
with tab2:
    st.subheader("Image-Based Product Discovery (Amazon Fashion)")

    image_file = st.file_uploader(
        "Upload a fashion product image",
        type=["jpg", "png", "jpeg"]
    )

    if image_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(image_file.read())
            query_image_path = tmp.name

        st.image(query_image_path, caption="Uploaded Image", width=300)

        indexer = AmazonFashionIndexer("data/amazon_fashion")
        indexer.build_index()

        query_embedding = encode_image(query_image_path)
        results = indexer.search(query_embedding, k=5)

        st.subheader("Recommended Products")

        cols = st.columns(len(results))

        for col, item in zip(cols, results):
            with col:
                product = item["product"]
                confidence = item["confidence"]

                img_path = os.path.join(
                    "data/amazon_fashion/images",
                    product["image"]
                )

                st.image(img_path, width=220)

                st.markdown(f"### {product['category']}")
                st.markdown(f"**Brand:** {product['brand']}")
                st.markdown(f"**Gender:** {product['gender']}")
                st.markdown(f"**Color:** {product['color']}")
                st.markdown(f"**Price:** €{product['price']}")
                st.markdown(f"**Similarity Confidence:** {confidence}%")
                st.caption(product["description"])

# =====================================================
# VOICE SEARCH
# =====================================================
with tab3:
    st.subheader("Voice-Based Product Search")

    audio_file = st.file_uploader(
        "Upload a voice query (.wav / .mp3)",
        type=["wav", "mp3"]
    )

    if audio_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(audio_file.read())
            audio_path = tmp.name

        st.audio(audio_file)

        with st.spinner("Transcribing voice input..."):
            text = transcribe_audio(audio_path)

        st.success("Transcription Complete")
        st.write("Recognized Text:", text)

        response = groq.chat(
            f"User voice query: {text}. Recommend suitable fashion products."
        )
        st.info(response)
