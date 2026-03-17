# 🎵 Real-Time Emotion Detection Platform

A Streamlit-based web application for detecting emotions from audio files using deep learning and self-supervised learning features.

## Features

- **Multiple Input Methods**: Upload your own audio files or use the included sample
- **Real-Time Inference**: Fast emotion detection using pre-trained models
- **Emotion Probabilities**: Visual distribution of predicted emotions
- **Arousal & Valence Metrics**: Understand the emotional dimensions beyond just the emotion label
- **Support Multiple Formats**: WAV, MP3, OGG, FLAC audio files
- **GPU Support**: Automatic GPU acceleration if available

## Supported Emotions

The model can detect the following 7 emotions:
1. Anger
2. Disgust
3. Fear
4. Happiness
5. Neutral
6. Sadness
7. Surprise

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup Steps

1. **Clone/Navigate to the project directory:**
```bash
cd emotion-detect
```

2. **Create a virtual environment (recommended):**
```bash
python -m venv venv
```

3. **Activate the virtual environment:**

**On Windows:**
```bash
venv\Scripts\activate
```

**On macOS/Linux:**
```bash
source venv/bin/activate
```

4. **Install dependencies:**
```bash
pip install -r requirements.txt
```

## Running the Application

Once the setup is complete, run the Streamlit app:

```bash
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`

## Usage

### Via Upload
1. Click on the **"Upload Audio"** tab
2. Upload an audio file (WAV, MP3, OGG, FLAC)
3. The audio player will display
4. Click **"Analyze Emotion"** to run inference
5. View results including:
   - Detected emotion
   - Arousal level (0-1 scale)
   - Valence level (0-1 scale)
   - Emotion probability distribution

### Via Sample Audio
1. Click on the **"Test with Sample"** tab
2. Click **"Analyze Sample Audio"** to test with the included `sad-test.wav`

## Model Architecture

The platform uses:
- **Feature Extraction**: Facebook's wav2vec2-base model (self-supervised learning)
- **Emotion Classification**: Custom deep neural network with:
  - Emotion classifier (multi-class)
  - Arousal predictor (regression)
  - Valence predictor (regression)

## Understanding the Results

### Emotions
The model predicts one of 7 discrete emotions with probability scores for each.

### Arousal
- **Value range**: 0 to 1
- **Low (0)**: Calm, relaxed
- **High (1)**: Excited, energetic

### Valence  
- **Value range**: 0 to 1
- **Low (0)**: Negative, unpleasant
- **High (1)**: Positive, pleasant

### Arousal-Valence Quadrants
- **Active-Positive**: High arousal + High valence (e.g., happy, excited)
- **Active-Negative**: High arousal + Low valence (e.g., angry, frustrated)
- **Passive-Positive**: Low arousal + High valence (e.g., content, satisfied)
- **Passive-Negative**: Low arousal + Low valence (e.g., sad, tired)

## Files

- `app.py` - Main Streamlit application
- `emotion_model.pth` - Pre-trained model weights
- `sad-test.wav` - Sample audio file for testing
- `requirements.txt` - Python dependencies
- `README.md` - This file

## Hardware Requirements

- **CPU**: Works on most modern processors
- **GPU**: Optional but recommended for faster inference (CUDA-capable NVIDIA GPU)
- **RAM**: 8GB minimum, 16GB recommended
- **Storage**: ~2GB for models and dependencies

## Troubleshooting

### Model file not found
Ensure `emotion_model.pth` is in the same directory as `app.py`

### CUDA/GPU issues
The app automatically falls back to CPU. If you want GPU support:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Audio format not supported
Ensure your audio file is in one of the supported formats: WAV, MP3, OGG, FLAC

### Out of memory error
Reduce the audio file size or use CPU inference by setting `device = torch.device("cpu")`

## Performance Tips

1. **Shorter audio files** are faster to process
2. **GPU acceleration** can be 10-100x faster than CPU
3. The model caches loaded models using `@st.cache_resource` for faster subsequent runs

## License

This project uses pre-trained models from Hugging Face Transformers.

## Support

For issues or questions, please ensure:
- All dependencies are correctly installed
- The model file is present in the directory
- Audio files are in a supported format
- You have sufficient RAM/storage available
