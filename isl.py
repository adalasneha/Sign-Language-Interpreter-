import streamlit as st
import cv2
from PIL import Image
import numpy as np
import os
import time
from ultralytics import YOLO
import torch

# --- Configuration ---
MODEL_DIR = "."
FLASHCARD_DIR = "flashcard"
ASL_MODEL_PATH = os.path.join(MODEL_DIR, "best_asl.pt")
BSL_MODEL_PATH = os.path.join(MODEL_DIR, "best_BSL_1.pt")
ISL_MODEL_PATH = os.path.join(MODEL_DIR, "best_ISL_1.pt")

# --- Model Loading ---
@st.cache_resource
def load_yolo_model(model_path):
    if not os.path.exists(model_path):
        st.error(f"Model file not found: {model_path}.")
        return None
    try:
        model = YOLO(model_path)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        st.success(f"Model loaded from {model_path} ({device.upper()})")
        return model
    except Exception as e:
        st.error(f"Failed to load model {model_path}: {e}")
        return None

# --- Style ---
st.set_page_config(layout="wide", page_title="Sign Language App", page_icon="🤟")
st.markdown("""
<style>
    .stApp { background-color: #f5f5dc; color: black; }
    .stButton>button {
        background-color: #007bff;
        color: white;
        border-radius: 20px;
        padding: 10px 24px;
        border: none;
        font-weight: bold;
    }
    h1, h2, h3, h4, h5, h6 {
        color: #004080;
        font-family: 'Helvetica Neue', sans-serif;
        text-align: center;
    }
    .flashcard {
        background-color: #007bff;
        color: white;
        width: 200px;
        height: 200px;
        text-align: center;
        vertical-align: middle;
        display: flex;
        justify-content: center;
        align-items: center;
        font-size: 3em;
        border-radius: 15px;
        cursor: pointer;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# --- Sidebar Navigation ---
st.sidebar.title("📘 Navigation")
section = st.sidebar.radio("Go to:", ["Flashcards", "Quizzes", "Detection"])

# --- Session State ---
if 'stop' not in st.session_state:
    st.session_state.stop = True
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False
if 'selected_model_path' not in st.session_state:
    st.session_state.selected_model_path = None
if 'model' not in st.session_state:
    st.session_state.model = None
if 'quiz_index' not in st.session_state:
    st.session_state.quiz_index = 0
if 'flipped_cards' not in st.session_state:
    st.session_state.flipped_cards = {}

# --- Flashcards ---
if section == "Flashcards":
    st.title("📚 Flashcards")
    st.info("Click on a card to flip it and see the sign description.")

    flashcards = {
        "A": "Flat hand",
        "B": "Palm out, fingers together",
        "C": "Curved hand like a C",
        "D": "Index up, other fingers down"
    }

    cols = st.columns(4)
    for i, (letter, description) in enumerate(flashcards.items()):
        with cols[i % 4]:
            flipped = st.session_state.flipped_cards.get(letter, False)
            if st.button("Show" if not flipped else description, key=f"btn_{letter}"):
                st.session_state.flipped_cards[letter] = not flipped
            image_path = None
            for ext in ['.jpg', '.jpeg', '.png', '.JPG']:
                try_path = os.path.join(FLASHCARD_DIR, f"{letter}{ext}")
                if os.path.exists(try_path):
                    image_path = try_path
                    break
            if image_path:
                st.image(image_path, width=150)
            else:
                st.warning(f"Image for {letter} not found.")

# --- Quizzes ---
elif section == "Quizzes":
    st.title("🧠 Quizzes")
    st.info("Test your knowledge of sign language.")

    quiz_letters = ["A", "B", "C"]
    idx = st.session_state.quiz_index
    current_letter = quiz_letters[idx % len(quiz_letters)]
    image_path = None
    for ext in ['.jpg', '.jpeg', '.png', '.JPG']:
        try_path = os.path.join(FLASHCARD_DIR, f"{current_letter}{ext}")
        if os.path.exists(try_path):
            image_path = try_path
            break
    if image_path:
        st.image(image_path, width=150)
    else:
        st.warning(f"Image for {current_letter} not found.")

    answer = st.radio("What letter does this sign represent?", ["A", "B", "C", "D"], key=f"quiz_{idx}")

    if st.button("Submit Answer"):
        if answer == current_letter:
            st.success("✅ Correct!")
        else:
            st.error("❌ Try again.")

    col1, col2 = st.columns(2)
    if col1.button("⬅️ Previous"):
        st.session_state.quiz_index = (idx - 1) % len(quiz_letters)
        st.rerun()
    if col2.button("➡️ Next"):
        st.session_state.quiz_index = (idx + 1) % len(quiz_letters)
        st.rerun()

# --- Detection Dropdown ---
elif section == "Detection":
    st.title("🧪 Real-Time Detection")
    lang = st.selectbox("Choose Language Model:", ["ASL", "BSL", "ISL"])

    model_paths = {
        "ASL": ASL_MODEL_PATH,
        "BSL": BSL_MODEL_PATH,
        "ISL": ISL_MODEL_PATH
    }

    model_path = model_paths[lang]

    if st.session_state.selected_model_path != model_path:
        with st.spinner(f"Loading {lang} model..."):
            model = load_yolo_model(model_path)
            if model:
                st.session_state.model_loaded = True
                st.session_state.selected_model_path = model_path
                st.session_state.model = model
                st.session_state.stop = True
                st.rerun()
            else:
                st.session_state.model_loaded = False
                st.session_state.selected_model_path = None
                st.session_state.model = None

    st.header(f"🤟 {lang} Detection")
    st.caption("Start the webcam to begin detection")

    start_button = st.button("▶️ Start Webcam", disabled=not st.session_state.model_loaded or not st.session_state.stop)
    stop_button = st.button("⏹️ Stop Webcam", disabled=st.session_state.stop)

    if start_button and st.session_state.model_loaded:
        st.session_state.stop = False
        st.rerun()
    if stop_button:
        st.session_state.stop = True
        st.rerun()

    FRAME_WINDOW = st.image([])

    if 'model' in st.session_state and st.session_state.model and not st.session_state.stop:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("Could not open webcam")
            st.session_state.stop = True
            st.rerun()
        else:
            st.info(f"Webcam running with {lang} model")
            model = st.session_state.model
            while not st.session_state.stop:
                ret, frame = cap.read()
                if not ret:
                    st.warning("Failed to capture frame")
                    st.session_state.stop = True
                    break
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                try:
                    results = model.predict(frame_rgb, imgsz=640, conf=0.25, verbose=False)
                    res = results[0]
                    frame_with_boxes = res.plot()
                    frame_display = cv2.cvtColor(frame_with_boxes, cv2.COLOR_BGR2RGB)
                    FRAME_WINDOW.image(frame_display)
                except Exception as e:
                    st.error(f"Error during detection: {e}")
                    st.session_state.stop = True
                    break
            cap.release()
            FRAME_WINDOW.empty()
            st.info("Webcam stopped.")
    elif not st.session_state.model_loaded:
        st.warning("Please select a model to load.")
    elif st.session_state.stop:
        st.info("Webcam is currently stopped. Press 'Start Webcam' to begin.")
