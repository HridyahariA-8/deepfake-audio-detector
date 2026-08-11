import streamlit as st
import joblib
import librosa
import numpy as np

st.title("Audio Authenticity Detector")

# Load trained model
model = joblib.load('deepfake_audio_detector.pkl')

st.write("Upload an audio file to classify:")
uploaded_file = st.file_uploader("Choose an audio file", type=["wav", "mp3"])

if uploaded_file is not None:
    st.audio(uploaded_file)

    if st.button("Classify Audio"):
        try:
            # 1. Load uploaded audio file using librosa
            signal, sr = librosa.load(uploaded_file, sr=None)

            # 2. Extract 13 MFCCs and take mean across time (axis=1)
            mfccs = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=13)
            features = np.mean(mfccs.T, axis=0) # shape: (13,)

            # 3. Reshape for single prediction: (1, 13)
            features = features.reshape(1, -1)

            # 4. Predict using the loaded model
            prediction = model.predict(features)[0]

            # 5. Display results (0 = Real, 1 = Fake)
            if prediction == 0:
                st.success(f"Prediction: REAL Audio ({prediction})")
            else:
                st.error(f"Prediction: FAKE / DEEPFAKE Audio ({prediction})")

        except Exception as e:
            st.error(f"Error processing audio: {e}")
