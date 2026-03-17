import streamlit as st
import torch
import torchaudio
import numpy as np
from transformers import Wav2Vec2Model
import matplotlib.pyplot as plt
from pathlib import Path
import os

# Disable torchcodec to avoid FFmpeg dependency issues
os.environ['TORCHAUDIO_USE_TORCHCODEC'] = '0'

# Set page config
st.set_page_config(
    page_title="Emotion Detection Platform",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Define device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define emotions (must match the trained model)
EMOTIONS = ['anger', 'disgust', 'fear', 'happiness', 'neutral', 'sadness']

# Load or cache the wav2vec model
@st.cache_resource
def load_wav2vec_model():
    wav2vec = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base").to(device)
    wav2vec.eval()
    return wav2vec

# Cache the EmotionModel architecture
@st.cache_resource
def load_emotion_model():
    # Define custom transformer encoder layer with attention weight tracking
    class CustomTransformerEncoderLayer(torch.nn.TransformerEncoderLayer):
        def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
            x = src
            norm_x = self.norm1(x)
            attn_output, attn_weights = self.self_attn(
                norm_x, norm_x, norm_x,
                attn_mask=src_mask,
                key_padding_mask=src_key_padding_mask,
                need_weights=True
            )
            x = x + self.dropout1(attn_output)
            norm_x = self.norm2(x)
            x = x + self.dropout2(self.linear2(self.dropout(self.activation(self.linear1(norm_x)))))
            return x, attn_weights

    # Define custom transformer encoder
    class CustomTransformerEncoder(torch.nn.Module):
        def __init__(self, encoder_layer, num_layers):
            super().__init__()
            self.layers = torch.nn.ModuleList([encoder_layer for _ in range(num_layers)])
            self.num_layers = num_layers

        def forward(self, src, src_mask=None, src_key_padding_mask=None, return_attention_weights=False):
            output = src
            all_attention_weights = []
            for layer in self.layers:
                output, attn_weights = layer(output, src_mask=src_mask, src_key_padding_mask=src_key_padding_mask)
                if return_attention_weights:
                    all_attention_weights.append(attn_weights)
            if return_attention_weights:
                return output, all_attention_weights
            else:
                return output

    # Define the EmotionModel architecture
    class EmotionModel(torch.nn.Module):
        def __init__(self, num_emotions, d_model=768, nhead=8, num_encoder_layers=4, dim_feedforward=2048, dropout=0.1):
            super().__init__()
            encoder_layer = CustomTransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True
            )
            self.transformer_encoder = CustomTransformerEncoder(
                encoder_layer,
                num_layers=num_encoder_layers
            )
            self.emotion_classifier = torch.nn.Sequential(
                torch.nn.Linear(d_model, 256),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.3),
                torch.nn.Linear(256, num_emotions)
            )
            self.arousal_head = torch.nn.Linear(d_model, 1)
            self.valence_head = torch.nn.Linear(d_model, 1)

        def forward(self, x, return_attention_weights=False):
            if return_attention_weights:
                transformer_out, all_attention_weights = self.transformer_encoder(x, return_attention_weights=True)
            else:
                transformer_out = self.transformer_encoder(x, return_attention_weights=False)
            pooled_output = torch.mean(transformer_out, dim=1)
            emotion_logits = self.emotion_classifier(pooled_output)
            arousal_pred = self.arousal_head(pooled_output).squeeze(-1)
            valence_pred = self.valence_head(pooled_output).squeeze(-1)
            if return_attention_weights:
                return emotion_logits, arousal_pred, valence_pred, pooled_output, all_attention_weights
            else:
                return emotion_logits, arousal_pred, valence_pred, pooled_output
    
    # Instantiate the model
    model = EmotionModel(num_emotions=len(EMOTIONS)).to(device)
    
    # Load the saved state dictionary
    model_path = Path(__file__).parent / 'emotion_model.pth'
    if not model_path.exists():
        st.error(f"Model file not found at {model_path}")
        return None
    
    model.load_state_dict(torch.load(str(model_path), map_location=device))
    model.eval()
    
    return model

# Audio loading function with fallback
def load_audio(path, target_sr=16000):
    try:
        # Try with torchaudio first
        waveform, sr = torchaudio.load(path)
    except Exception as e:
        # Fallback: use scipy for WAV files
        try:
            from scipy.io import wavfile
            sr, data = wavfile.read(path)
            waveform = torch.from_numpy(data.astype(np.float32))
            if len(waveform.shape) == 1:
                waveform = waveform.unsqueeze(0)
            else:
                waveform = waveform.T
        except Exception as fallback_error:
            raise RuntimeError(f"Failed to load audio: {str(e)}. Fallback also failed: {str(fallback_error)}")
    
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
    
    # Convert stereo to mono
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
    
    return waveform.squeeze(0)

# SSL feature extraction
def extract_ssl_features(audio, wav2vec_model):
    with torch.no_grad():
        features = wav2vec_model(audio.unsqueeze(0).to(device))
    return features

# Real-time inference function
def realtime_inference(audio_path, model, wav2vec_model):
    # Load the audio file
    audio = load_audio(audio_path)
    
    # Extract SSL features
    features = extract_ssl_features(audio, wav2vec_model)
    
    # Pass features through the model
    with torch.no_grad():
        emotion_logits, arousal_pred, valence_pred, _ = model(features.last_hidden_state)
    
    # Determine the predicted emotion
    predicted_emotion_id = torch.argmax(emotion_logits, dim=-1).item()
    predicted_emotion = EMOTIONS[predicted_emotion_id]
    
    # Get emotion probabilities
    emotion_probs = torch.softmax(emotion_logits, dim=-1).cpu().numpy()[0]
    
    # Apply sigmoid to arousal and valence to ensure 0-1 range
    arousal_value = torch.sigmoid(arousal_pred).item()
    valence_value = torch.sigmoid(valence_pred).item()
    
    # Return the predictions
    return {
        "emotion": predicted_emotion,
        "arousal": arousal_value,
        "valence": valence_value,
        "emotion_probabilities": emotion_probs,
        "emotion_logits": emotion_logits.cpu().numpy()[0]
    }

# Main app
def main():
    st.title("🎵 Real-Time Emotion Detection Platform")
    st.markdown("---")
    
    # Sidebar for information
    with st.sidebar:
        st.header("ℹ️ About")
        st.write("""
        This platform detects emotions from audio using:
        - **wav2vec2** for feature extraction
        - **Deep Learning Model** for emotion prediction
        
        **Supported Emotions:**
        """)
        for i, emotion in enumerate(EMOTIONS, 1):
            st.write(f"{i}. {emotion.capitalize()}")
        
        st.markdown("---")
        st.write("**Device:** " + str(device).upper())
        if torch.cuda.is_available():
            st.write(f"**GPU Memory:** {torch.cuda.get_device_name(0)}")
    
    # Load models
    with st.spinner("Loading models..."):
        wav2vec_model = load_wav2vec_model()
        model = load_emotion_model()
    
    if model is None:
        st.error("Failed to load the emotion model. Please ensure 'emotion_model.pth' is in the correct directory.")
        return
    
    st.success("✅ Models loaded successfully!")
    st.markdown("---")
    
    # Create tabs for different input methods
    tab1, tab2 = st.tabs(["📤 Upload Audio", "🎤 Test with Sample"])
    
    with tab1:
        st.subheader("Upload an Audio File")
        uploaded_file = st.file_uploader(
            "Choose an audio file",
            type=["wav", "mp3", "ogg", "flac"],
            help="Supported formats: WAV, MP3, OGG, FLAC"
        )
        
        if uploaded_file is not None:
            # Save the uploaded file temporarily
            temp_path = f"temp_{uploaded_file.name}"
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            # Display audio player
            st.audio(uploaded_file)
            
            # Run inference
            if st.button("🔍 Analyze Emotion", key="analyze_upload"):
                try:
                    with st.spinner("Analyzing audio..."):
                        results = realtime_inference(temp_path, model, wav2vec_model)
                    
                    # Display results in columns
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric(
                            "🎭 Detected Emotion",
                            results["emotion"].upper(),
                            delta="Primary Emotion"
                        )
                    
                    with col2:
                        st.metric(
                            "⚡ Arousal",
                            f"{results['arousal']:.3f}",
                            delta="0 (low) to 1 (high)"
                        )
                    
                    with col3:
                        st.metric(
                            "💫 Valence",
                            f"{results['valence']:.3f}",
                            delta="0 (negative) to 1 (positive)"
                        )
                    
                    st.markdown("---")
                    
                    # Emotion probability distribution
                    st.subheader("Emotion Distribution")
                    emotion_df = {
                        "Emotion": [e.capitalize() for e in EMOTIONS],
                        "Probability": results["emotion_probabilities"]
                    }
                    
                    # Create bar chart
                    fig, ax = plt.subplots(figsize=(10, 6))
                    colors = ['#FF6B6B' if e == results["emotion"] else '#4ECDC4' 
                              for e in EMOTIONS]
                    ax.barh([e.capitalize() for e in EMOTIONS], results["emotion_probabilities"], color=colors)
                    ax.set_xlabel("Probability")
                    ax.set_title("Emotion Probability Distribution")
                    ax.set_xlim([0, 1])
                    
                    for i, v in enumerate(results["emotion_probabilities"]):
                        ax.text(v + 0.02, i, f'{v:.3f}', va='center')
                    
                    st.pyplot(fig)
                    
                    # Display detailed statistics
                    st.subheader("Detailed Analysis")
                    stats_col1, stats_col2 = st.columns(2)
                    
                    with stats_col1:
                        st.write("**Top 3 Emotions:**")
                        top_3_idx = np.argsort(results["emotion_probabilities"])[-3:][::-1]
                        for rank, idx in enumerate(top_3_idx, 1):
                            st.write(f"{rank}. {EMOTIONS[idx].capitalize()}: {results['emotion_probabilities'][idx]:.1%}")
                    
                    with stats_col2:
                        st.write("**Arousal-Valence Quadrant:**")
                        if results["arousal"] > 0.5 and results["valence"] > 0.5:
                            quadrant = "Active-Positive"
                        elif results["arousal"] > 0.5 and results["valence"] <= 0.5:
                            quadrant = "Active-Negative"
                        elif results["arousal"] <= 0.5 and results["valence"] > 0.5:
                            quadrant = "Passive-Positive"
                        else:
                            quadrant = "Passive-Negative"
                        st.write(f"**{quadrant}**")
                
                except Exception as e:
                    st.error(f"Error during analysis: {str(e)}")
                finally:
                    # Clean up temp file
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
    
    with tab2:
        st.subheader("Test with Sample Audio")
        sample_path = Path(__file__).parent / "sad-test.wav"
        
        if sample_path.exists():
            st.write("Click the button below to analyze the sample audio file.")
            if st.button("🔍 Analyze Sample Audio", key="analyze_sample"):
                try:
                    with st.spinner("Analyzing sample audio..."):
                        results = realtime_inference(str(sample_path), model, wav2vec_model)
                    
                    # Display audio player
                    audio_data, sr = torchaudio.load(str(sample_path))
                    st.audio(str(sample_path))
                    
                    # Display results in columns
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric(
                            "🎭 Detected Emotion",
                            results["emotion"].upper(),
                            delta="Primary Emotion"
                        )
                    
                    with col2:
                        st.metric(
                            "⚡ Arousal",
                            f"{results['arousal']:.3f}",
                            delta="0 (low) to 1 (high)"
                        )
                    
                    with col3:
                        st.metric(
                            "💫 Valence",
                            f"{results['valence']:.3f}",
                            delta="0 (negative) to 1 (positive)"
                        )
                    
                    st.markdown("---")
                    
                    # Emotion probability distribution
                    st.subheader("Emotion Distribution")
                    emotion_df = {
                        "Emotion": [e.capitalize() for e in EMOTIONS],
                        "Probability": results["emotion_probabilities"]
                    }
                    
                    # Create bar chart
                    fig, ax = plt.subplots(figsize=(10, 6))
                    colors = ['#FF6B6B' if e == results["emotion"] else '#4ECDC4' 
                              for e in EMOTIONS]
                    ax.barh([e.capitalize() for e in EMOTIONS], results["emotion_probabilities"], color=colors)
                    ax.set_xlabel("Probability")
                    ax.set_title("Emotion Probability Distribution")
                    ax.set_xlim([0, 1])
                    
                    for i, v in enumerate(results["emotion_probabilities"]):
                        ax.text(v + 0.02, i, f'{v:.3f}', va='center')
                    
                    st.pyplot(fig)
                    
                except Exception as e:
                    st.error(f"Error during analysis: {str(e)}")
        else:
            st.info("No sample audio file found. Please upload an audio file in the 'Upload Audio' tab.")

if __name__ == "__main__":
    main()
