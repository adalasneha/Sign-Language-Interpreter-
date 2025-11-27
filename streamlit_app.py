import streamlit as st
import cv2
# Remove torch import if not used elsewhere, YOLOv8 handles it internally
# import torch
# NOTE: If you encounter errors related to 'torch.classes' and 'streamlit.watcher',
# it might be due to Streamlit's file watcher interacting with the torch library.
# Try running Streamlit with the file watcher disabled:
# streamlit run your_script_name.py --server.fileWatcherType none
# Or create a .streamlit/config.toml file with:
# [server]
# fileWatcherType = "none"

from PIL import Image
import numpy as np
import os
import time # For potential delays or FPS control
from ultralytics import YOLO # Import YOLO from ultralytics
import torch # Import torch to check for CUDA availability

# --- Configuration ---
# Assume models are in the same directory as the script or specify a path
# Ensure this path is correct relative to where you run the streamlit app
MODEL_DIR = "."
ASL_MODEL_PATH = os.path.join(MODEL_DIR, "best_asl.pt")
BSL_MODEL_PATH = os.path.join(MODEL_DIR, "best_BSL_1.pt")
ISL_MODEL_PATH = os.path.join(MODEL_DIR, "best_ISL_1.pt")

# --- Model Loading ---
@st.cache_resource # Cache the loaded model for efficiency
def load_yolo_model(model_path):
    """Loads a YOLOv8 model from the specified path."""
    if not os.path.exists(model_path):
        st.error(f"Model file not found: {model_path}. Please ensure it's in the directory '{os.path.abspath(MODEL_DIR)}'.")
        return None
    try:
        # Load YOLOv8 model using the ultralytics package
        # Let Ultralytics/PyTorch automatically select the device (GPU if available and configured)
        model = YOLO(model_path)

        # Determine the device the model was loaded onto
        # Note: This check might happen after loading, YOLO might internally handle device placement.
        # A more robust check involves checking torch.cuda.is_available() *before* loading.
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        # model.to(device) # Explicitly move if needed, but YOLO usually handles this.

        st.success(f"YOLOv8 model loaded successfully from {model_path} (using {device.upper()}).")
        return model
    except ModuleNotFoundError:
         st.error("Ultralytics requirement not found. Please install it: pip install ultralytics")
         return None
    except Exception as e:
        # Provide more specific error info if possible
        st.error(f"Error loading YOLOv8 model {model_path}: {e}")
        # Add instructions for potential issues
        st.info("Ensure the model file is a valid YOLOv8 model (.pt), the ultralytics library is correctly installed, and PyTorch with CUDA support is installed if using GPU.")
        # Add info about potential CUDA/NMS error
        if "torchvision::nms" in str(e) and "CUDA" in str(e):
             st.warning("Detected a CUDA NMS error. This might indicate an issue with your PyTorch/torchvision/CUDA setup. Try reinstalling PyTorch with the correct CUDA version from the official PyTorch website.")
        elif not torch.cuda.is_available():
             st.warning("CUDA not available. Model will run on CPU. Ensure NVIDIA drivers, CUDA Toolkit, and PyTorch with CUDA support are correctly installed for GPU acceleration.")
        return None

# --- Streamlit App UI ---
st.set_page_config(layout="wide", page_title="Sign Language Interpreter", page_icon="🤟")

# Custom CSS for styling
st.markdown("""
<style>
    .stApp {
        /* Change background back to light red */
        background-color: #ffe6e6; /* Light red background */
        color: black; /* Default text color to black */
    }
    .stButton>button {
        background-color: #007bff; /* Blue */
        color: white; /* Keep button text white */
        border-radius: 20px; /* Rounded buttons */
        padding: 10px 24px;
        border: none;
        transition: background-color 0.3s ease; /* Smooth hover effect */
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #0056b3; /* Darker blue on hover */
    }
    .stButton>button:disabled {
        background-color: #cccccc; /* Grey out disabled buttons */
        color: #666666; /* Keep disabled button text grey */
    }
    .stSelectbox label {
        font-weight: bold;
        color: black !important; /* Black label text */
    }
    /* General Headers - set to black */
    h1, h2, h3, h4, h5, h6 {
        color: black !important; /* Black headers */
        text-align: center;
        font-family: 'Helvetica Neue', sans-serif; /* Modern font */
    }
    .stCaption {
        text-align: center;
        color: black !important; /* Black caption */
        font-size: 1.1em;
    }
    .stImage > img {
        border-radius: 10px; /* Rounded corners for the video feed */
        box-shadow: 0 4px 8px rgba(0,0,0,0.1); /* Subtle shadow */
        border: 1px solid #ddd; /* Light border */
    }
    .sidebar .sidebar-content {
        background: linear-gradient(to bottom, #f8f9fa, #e9ecef); /* Sidebar gradient */
    }
    /* Keep Sidebar Headers Blue */
    .stSidebar h1, .stSidebar h2, .stSidebar h3, .stSidebar h4, .stSidebar h5, .stSidebar h6 {
        color: #007bff !important; /* Keep Blue headers in sidebar */
        text-align: left; /* Align sidebar headers left */
    }
    /* Ensure messages are visible - set to black */
    .stAlert, .stException {
        color: black !important; /* Black text for alerts/errors */
    }
    .stAlert a { /* Keep links in alerts blue */
        color: #0056b3 !important;
    }
    .stWarning {
        color: black !important; /* Black warning text */
    }
    .stError {
        color: black !important; /* Black error text */
    }
    /* Keep info messages black (already set) */
    .stInfo {
        color: black !important; /* Black text for info messages */
    }
    /* Remove general success override - sidebar success will use default color */
    /* .stSuccess { color: black !important; } */ /* Removed */


</style>
""", unsafe_allow_html=True)


st.title("🤟 Real-Time Sign Language Interpreter 🤟")
# Caption will be black due to CSS rule above
st.caption("Select a sign language model and start the webcam to see live detection.")
st.markdown("---")

# --- Session State Initialization ---
# Initialize session state variables if they don't exist to prevent errors on first run
if 'stop' not in st.session_state:
    st.session_state.stop = True # Start in stopped state
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False
if 'selected_model_path' not in st.session_state:
    st.session_state.selected_model_path = None
if 'model' not in st.session_state:
    st.session_state.model = None # Store the actual loaded model object

# --- Sidebar for Controls ---
# Sidebar header will be blue due to CSS rule above
st.sidebar.header("⚙️ Controls")

# Model Selection in Sidebar
model_options = {
    "American Sign Language (ASL)": ASL_MODEL_PATH,
    "British Sign Language (BSL)": BSL_MODEL_PATH,
    "Indian Sign Language (ISL)": ISL_MODEL_PATH
}
# Selectbox label will be black due to CSS rule above
selected_model_name = st.sidebar.selectbox(
    "Choose Sign Language Model:",
    list(model_options.keys()),
    key="model_select",
    help="Select the sign language model to use for detection."
)
model_path = model_options[selected_model_name]

# Load model if selection changed or not loaded yet
# This prevents reloading the same model unnecessarily
if st.session_state.selected_model_path != model_path:
    # Display spinner while loading
    with st.spinner(f"Loading {selected_model_name} model... Please wait."):
        model = load_yolo_model(model_path)
        if model:
            st.session_state.model_loaded = True
            st.session_state.selected_model_path = model_path
            st.session_state.model = model # Store loaded model in session state
            # This success message in the sidebar will retain its default color (not black)
            st.sidebar.success(f"{selected_model_name} model loaded!")
            # Automatically stop webcam if model is changed while running for safety
            if not st.session_state.stop:
                 st.session_state.stop = True
                 st.rerun() # Rerun to reflect stopped state and prevent errors
        else:
            # If loading fails, reset state
            st.session_state.model_loaded = False
            st.session_state.selected_model_path = None
            st.session_state.model = None
            # Error message will be black due to CSS rule above
            st.sidebar.error(f"Failed to load {selected_model_name} model.")

# Webcam Control Buttons in Sidebar
# Button text will be white/grey due to CSS rules above
start_button = st.sidebar.button("▶️ Start Webcam", key="start", disabled=not st.session_state.model_loaded or not st.session_state.stop)
stop_button = st.sidebar.button("⏹️ Stop Webcam", key="stop_btn", disabled=st.session_state.stop)

# Handle button clicks to update session state
if start_button and st.session_state.model_loaded:
    st.session_state.stop = False
    st.rerun() # Rerun script to start the loop below

if stop_button:
    st.session_state.stop = True
    st.rerun() # Rerun script to stop the loop

# --- Main Area for Video Feed ---
st.header("📹 Live Webcam Feed")
# Placeholder for the video frame
FRAME_WINDOW = st.image([])

# --- Main Processing Loop ---
# This block runs only if a model is loaded and the 'stop' state is False
if 'model' in st.session_state and st.session_state.model and not st.session_state.stop:
    # Attempt to open the webcam
    cap = cv2.VideoCapture(0) # Use 0 for default webcam, change if needed

    if not cap.isOpened():
        st.error("Error: Could not open webcam. Please ensure it's connected and not in use by another application.")
        st.session_state.stop = True # Ensure state is stopped if webcam fails
        # Rerun to update button states and show error correctly
        st.rerun()
    else:
        # Determine device for status message
        device_info = "GPU" if torch.cuda.is_available() else "CPU"
        st.info(f"Webcam started successfully. Using {selected_model_name} model for detection on {device_info}.")
        model = st.session_state.model # Get the loaded model from session state

        # Loop while the state is not 'stop'
        while not st.session_state.stop:
            ret, frame = cap.read() # Read a frame from the webcam
            if not ret:
                st.warning("Failed to capture frame from webcam. Stopping.")
                st.session_state.stop = True # Stop processing if frame capture fails
                break # Exit the loop

            # Convert frame from BGR (OpenCV default) to RGB (yolov8 often expects RGB)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Perform inference using the loaded YOLO model
            try:
                # YOLOv8 inference using model.predict()
                # Remove device='cpu' to let Ultralytics choose automatically (GPU if available)
                results = model.predict(frame_rgb, imgsz=640, conf=0.25, verbose=False) # Removed device='cpu'

                # Get the first result object (assuming single image input)
                res = results[0]

                # --- Accessing Raw Box Data (Optional Example) ---
                # boxes = res.boxes  # Get the Boxes object
                # if boxes: # Check if any boxes were detected
                #     num_detections = len(boxes)
                #     print(f"Detected {num_detections} objects.") # Check terminal output
                #     # You could iterate through boxes here for custom logic:
                #     # for box in boxes:
                #     #     class_id = box.cls # Get class ID
                #     #     confidence = box.conf # Get confidence score
                #     #     bbox_coords = box.xyxy # Get coordinates
                #     #     print(f"  Class: {class_id}, Conf: {confidence}, Coords: {bbox_coords}")
                # else:
                #      print("No objects detected.")
                # --- End Optional Example ---

                # Plot results on the frame (returns a BGR numpy array)
                # This uses the 'res' object internally to draw detections
                frame_with_boxes = res.plot()

                # Convert back to RGB for Streamlit display
                frame_display = cv2.cvtColor(frame_with_boxes, cv2.COLOR_BGR2RGB)

                # Display the processed frame in the Streamlit app
                FRAME_WINDOW.image(frame_display)
            except Exception as e:
                 st.error(f"An error occurred during model inference: {e}")
                 # Add specific check for CUDA errors during inference
                 if "CUDA" in str(e):
                     st.warning("A CUDA error occurred during inference. Falling back to CPU might be necessary if this persists. Check your GPU setup.")
                 st.session_state.stop = True # Stop on inference error
                 break

            # Small delay to prevent high CPU usage and control frame rate (optional)
            # time.sleep(0.01)

            # Streamlit automatically handles checking the 'stop' state on the next rerun,
            # which happens if the user interacts (like pressing the stop button).

        # Release the webcam resource when the loop terminates
        cap.release()
        if st.session_state.stop: # Show stopped message only if explicitly stopped or error occurred
             st.info("Webcam stopped.")
             FRAME_WINDOW.empty() # Clear the image placeholder

# --- Status Messages When Webcam is Off ---
elif not st.session_state.model_loaded:
     # Warning message will be black due to CSS rule above
     # Update library name in warning message
     st.warning("👈 Please select a valid model from the sidebar. Ensure the model file exists and required libraries (like ultralytics) are installed.")
elif st.session_state.stop:
    # Info message will be black due to CSS rule above
    st.info("👈 Webcam is currently stopped. Select a model and press 'Start Webcam' in the sidebar to begin.")


# --- Footer ---
st.markdown("---")
# Update footer text color to black directly in the style attribute
# Update library name in footer
st.markdown("<div style='text-align: center; color: black;'>Developed with ❤️ using Streamlit and YOLOv8</div>", unsafe_allow_html=True)
