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
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Poppins&display=swap" rel="stylesheet">

<style>
    /* Universal Poppins font for all elements */
    * {
        font-family: 'Poppins', sans-serif !important;
    }

    html, body, [class*="css"] {
        font-family: 'Poppins', sans-serif !important;
    }

    /* App background */
    .stApp {
        background-color: #f5f5dc;
        color: black;
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #504B38 !important;
        color: #F8F3D9;
    }
    [data-testid="stSidebar"] * {
        color: #F8F3D9 !important;
    }

    /* Button styling */
    .stButton>button {
        background-color: #504B38;
        color: white;
        border-radius: 20px;
        padding: 10px 24px;
        border: none;
        font-weight: bold;
    }

    /* Heading styling */
    h1, h2, h3, h4, h5, h6 {
        color: #504B38;
        text-align: center;
    }

    /* Flashcard style */
    .flashcard {
        background-color: #504B38;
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

    /* Quiz radio buttons */
    .stRadio label, .stSelectbox label {
        font-weight: 500;
    }

    /* Captions, Info, Warning, etc. */
    .stCaption, .stAlert, .stMarkdown {
        font-family: 'Poppins', sans-serif !important;
    }
</style>
""", unsafe_allow_html=True)

# --- Sidebar Navigation ---
st.sidebar.title("Navigation")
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
    st.title("Flashcards")
    st.info("Click on a card to flip it and see the sign description.")
    
    # Dropdown to select category
    category = st.selectbox("Choose a category", ["ASL", "BSL", "ISL"])
    st.write(f"### Flashcards for: {category}")

    # Define flashcards based on the category selected
    if category == "ASL":
        flashcards = {
            "die": "Sign for Die", 
            "doctor": "Sign for Doctor", 
            "buy": "Sign for Buy", 
            "before": "Sign for Before", 
            "all_day": "Sign for All Day", 
            "afternoon": "Sign for Afternoon"
        }
    elif category == "BSL":
        flashcards = {
            "address": "Sign for Address", 
            "bank": "Sign for Bank", 
            "bath": "Sign for Bath", 
            "bird": "Sign for Bird", 
            "cake": "Sign for Cake", 
            "bridge": "Sign for Bridge"
        }
    else:  # ISL
        flashcards = {
            "nice": "Sign for Nice", 
            "sorry": "Sign for Sorry", 
            "please": "Sign for Please", 
            "namaste": "Sign for Namaste", 
            "hi": "Sign for Hi", 
            "hello": "Sign for  Hello"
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
    st.title("Quizzes")
    st.info("Test your knowledge of sign language.")
    
    # Dropdown to select quiz type
    quiz_type = st.selectbox("Select Quiz Type", ["ASL", "BSL", "ISL"])
    st.write(f"### Quiz on: {quiz_type}")

    # Define quiz letters/numbers/words based on selected quiz type
    if quiz_type == "ASL":
        quiz_letters = ["A", "B", "C"]
    elif quiz_type == "BSL":
        quiz_letters = ["bank", "bird", "address"]
    else:  # ISL
        quiz_letters = ["nice", "sorry", "please"]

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

    # Initialize answer as None
    answer = st.radio("What does this sign represent?", quiz_letters, key=f"quiz_{idx}", index=None)

    if st.button("Submit Answer"):
        if answer is None:
            st.warning("Please select an answer before submitting.")
        elif answer == current_letter:
            st.success("Correct!")
        else:
            st.error("Incorrect. Try again.")

    col1, col2 = st.columns(2)
    if col1.button("⬅️ Previous"):
        st.session_state.quiz_index = (idx - 1) % len(quiz_letters)
        st.rerun()
    if col2.button("➡️ Next"):
        st.session_state.quiz_index = (idx + 1) % len(quiz_letters)
        st.rerun()
        
# --- Detection Dropdown ---
elif section == "Detection":
    st.title("Real-Time Detection")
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

    st.header(f" {lang} Detection")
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
