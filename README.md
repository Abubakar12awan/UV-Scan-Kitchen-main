
# UV Scan – Table Heatmap Generator

This application generates heatmaps from table interaction videos using a pre-trained GMM (Gaussian Mixture Model). It supports calibration-based camera views and allows training new views.

## Features

- Upload video and generate heatmap of table interactions.
- Camera view calibration check before processing.
- Train GMM model for new camera angles using manual annotation.
- Transparent background keyframe extraction.
- Web-based UI built using Gradio.

---

## Folder Structure

```text
.
├── assets/                      # Static assets like heatmap scale images
├── models/                      # Contains camera-specific models
│   ├── cam1/
│   │   ├── first_frame.png      # First frame of training video
│   │   ├── gmm_model.joblib     # Trained GMM model
│   │   ├── mask.png             # Binary mask of table region
│   │   └── size_info.json       # Crop size info
│   └── ...
├── video_inputs/                # Sample videos for demo
├── video_outputs/               # Temporary files and final outputs
│   ├── extracted_frames/        # Keyframes from input video
│   ├── masked_frames/           # RGBA cropped frames
│   ├── output_image_heatmap/    # Final heatmap output
├── temp_training/               # Temporary files during model training
├── prediction_outputs/          # Table prediction overlay outputs
├── extract_frames.py            # Extract keyframes
├── apply_mask.py                # Mask and crop frames
├── run_gmm.py                   # Run GMM on masked input
├── compose_video.py             # Compose heatmap result
├── homography.py                # Calibration and transformation
├── GMM.py                       # GMM model class
├── main.py / app.py             # Entrypoint for Gradio interface
```


---

## How It Works

1. **Upload a Video:** Choose a sample or upload your own video showing interaction over a table.
2. **Select Camera View:** Choose a pre-calibrated model (`cam1`, `cam2`, etc.).
3. **Generate Heatmap:** The system verifies calibration and runs inference.
4. **Train New View (Optional):**
    - Upload 5–15 sec video showing empty table.
    - Click 4 table corners.
    - Start training. A new camera model will be created.

---

## Dependencies

- Python 3.7+
- OpenCV
- Numpy
- PIL
- Scikit-learn
- Gradio
- Joblib

Install dependencies:
```bash
pip install -r requirements.txt


## Running the App
python app.py

---

Gradio app will start at http://localhost:7862/ or your specified port.




Background subtraction algorithm by Gaussian Mixture Model based on Stauffer-Grimson Method.
The paper is "Adaptive background mixture models for real-time tracking".

The dataset comes from https://www.microsoft.com/en-us/research/publication/wallflower-principles-and-practice-of-background-maintenance/ paper.
We could get data in https://www.microsoft.com/en-us/download/details.aspx?id=54651.
