import streamlit as st
import joblib
import librosa
import numpy as np

# Page configuration
st.set_page_config(page_title="Deepfake Audio Detector", page_icon="🎙️")

st.title("🎙️ Deepfake Audio Detector")
st.write("Upload an audio file to check its authenticity.")

# Load trained model
model = joblib.load('deepfake_audio_detector.pkl')

uploaded_file = st.file_uploader("Upload an audio file:", type=["wav", "mp3"])

if uploaded_file is not None:
    st.audio(uploaded_file)
    
    if st.button("Predict"):
        try:
            # 1. Load uploaded audio file using librosa
            signal, sr = librosa.load(uploaded_file, sr=None)
            
            # 2. Extract 13 MFCCs and take mean across time
            mfccs = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=13)
            features = np.mean(mfccs.T, axis=0).reshape(1, -1)
            
            # 3. Predict class and probabilities
            prediction = model.predict(features)[0]
            
            # Check if model supports probability outputs
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(features)[0]
                confidence = probabilities[prediction] * 100
            else:
                confidence = None

            st.markdown("---")
            
            # 4. Display Results with custom styling
            if prediction == 0:
                st.success("### Result: 🟢 REAL AUDIO")
            else:
                st.error("### Result: 🔴 DEEPFAKE AUDIO")

            if confidence is not None:
                st.info(f"**Confidence:** {confidence:.1f}%")
                
        except Exception as e:
            st.error(f"Error processing audio: {e}")
