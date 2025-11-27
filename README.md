# 🤟 Real-Time Sign Language Interpreter 🤟

This project is a real-time sign language interpreter application built using Python, Streamlit, OpenCV, and YOLOv8. It captures video feed from a webcam, performs object detection using a pre-trained YOLOv8 model specific to a chosen sign language (ASL, BSL, or ISL), and displays the detected signs with bounding boxes on the live video stream.

## Features

*   **Real-Time Detection:** Interprets sign language gestures directly from a live webcam feed.
*   **Multiple Sign Languages:** Supports models for:
    *   American Sign Language (ASL)
    *   British Sign Language (BSL)
    *   Indian Sign Language (ISL)
*   **User-Friendly Interface:** Simple web interface built with Streamlit for easy model selection and webcam control.
*   **Efficient Model Loading:** Uses `@st.cache_resource` to load models efficiently and prevent reloading on every interaction.
*   **Clear Controls:** Start/Stop buttons for webcam control and a dropdown menu for model selection.
*   **Customizable Styling:** Uses custom CSS for a visually appealing interface.

## Technology Stack

*   **Python:** Core programming language.
*   **Streamlit:** Web application framework for creating the user interface.
*   **OpenCV (cv2):** Library for computer vision tasks, primarily webcam access and image processing.
*   **Ultralytics YOLOv8:** State-of-the-art object detection model used for sign language recognition.
*   **Pillow (PIL):** Image processing library (often used implicitly by Streamlit/OpenCV).
*   **NumPy:** Library for numerical operations.

## Models

The application relies on pre-trained YOLOv8 models (`.pt` files) for detecting signs. Ensure you have the following model files in the same directory as the `streamlit_app.py` script, or update the `MODEL_DIR` variable in the script:

*   `best_asl.pt`: Model trained for American Sign Language.
*   `best_bsl.pt`: Model trained for British Sign Language.
*   `best_isl.pt`: Model trained for Indian Sign Language.

*(Note: These models need to be obtained or trained separately)*

## Setup and Installation

1.  **Clone the repository or download the source code.**
2.  **Ensure Python 3.8+ is installed.**
3.  **Install required libraries:**
    ```bash
    pip install streamlit opencv-python ultralytics numpy Pillow
    ```
4.  **Place the pre-trained model files** (`best_asl.pt`, `best_bsl.pt`, `best_isl.pt`) in the project directory (where `streamlit_app.py` is located).

## How to Run

1.  **Navigate to the project directory** in your terminal:
    ```bash
    cd path\to\your\project\directory # e.g., cd "c:\Users\adala\OneDrive\Desktop\Major Project"
    ```
2.  **Run the Streamlit application:**
    ```bash
    streamlit run streamlit_app.py
    ```
3.  The application will open in your default web browser.
4.  **Select a sign language model** from the sidebar dropdown. Wait for the confirmation message that the model has loaded.
5.  **Click "Start Webcam"** in the sidebar. Grant permission if your browser asks for webcam access.
6.  The live video feed with sign language detections should appear.
7.  **Click "Stop Webcam"** to end the stream.

## Potential Issues

*   **Webcam Not Found/Opening:** Ensure your webcam is connected, drivers are installed, and no other application is using it. You might need to change `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)` (or another index) if you have multiple cameras.
*   **Model Not Found:** Verify that the `.pt` model files are in the correct directory and their names match the paths specified in the script (`ASL_MODEL_PATH`, `BSL_MODEL_PATH`, `ISL_MODEL_PATH`).
*   **`torch.classes` / `streamlit.watcher` Error:** This can sometimes occur due to Streamlit's file watcher interacting with the underlying PyTorch library used by YOLOv8. To fix this, run Streamlit with the file watcher disabled:
    ```bash
    streamlit run streamlit_app.py --server.fileWatcherType none
    ```
    Alternatively, create a `.streamlit` folder in your project directory and add a `config.toml` file inside it with the following content:
    ```toml
    [server]
    fileWatcherType = "none"
    ```
*   **Low Performance:** Real-time object detection can be computationally intensive. Performance depends on your hardware (CPU/GPU).

## Future Improvements

*   Add confidence threshold slider.
*   Implement tracking for smoother sign sequence interpretation.
*   Translate detected signs into text or speech.
*   Support for uploading video files for interpretation.
*   Training interface for custom signs.
