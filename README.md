# LeafScan: Plant Leaf Disease Recognition App

An interactive Streamlit application that detects and analyzes plant leaf diseases
using OpenCV, texture analysis powered by scikit image GLCM, and
a feature based classifier.

## Features

**Input** Upload JPG/PNG/BMP/TIFF leaf images 
**Preprocessing** Bilateral denoising -> CLAHE contrast enhancement
**Segmentation** HSV + LAB green-range masking -> leaf mask, multi-cue disease spot detection 
**Feature Extraction** HSV/LAB color stats, GLCM texture, spot morphology 
**Classification** Rule based scoring engine against 6 disease profiles 
**Output** Disease name, severity gauge, 6 panel pipeline view, feature radar, diagnostic report 


## Supported Diseases

- Healthy
- Bacterial Blight
- Leaf Rust
- Late Blight
- Powdery Mildew
- Leaf Spot


## Setup & Run

# 1. Install dependencies
pip install -r requirements.txt

# 2 run --raw-dirs
python dataset_download.py --raw-dirs raw_data/PlantVillage

# 3. Launch the app
streamlit run app.py

## Project Structure

```
leaf_disease_app/
├── app.py              # Streamlit UI, upload, tabs, metrics
├── processing.py       # Preprocessing, leaf segmentation, spot detection, features
├── model.py            # Disease classifier
├── visualization.py    # Matplotlib figures: pipeline, radar, gauge
├── raw_data            # Images used for trainging the AI
└── requirements.txt
```


## Notes

- The app runs **fully offline** — no external API calls.
- Segmentation works best on clean, well-lit leaf images with a plain background.