{\rtf1\ansi\ansicpg1252\cocoartf2870
\cocoatextscaling0\cocoaplatform0{\fonttbl\f0\fswiss\fcharset0 Helvetica;}
{\colortbl;\red255\green255\blue255;}
{\*\expandedcolortbl;;}
\paperw11900\paperh16840\margl1440\margr1440\vieww11520\viewh8400\viewkind0
\pard\tx720\tx1440\tx2160\tx2880\tx3600\tx4320\tx5040\tx5760\tx6480\tx7200\tx7920\tx8640\pardirnatural\partightenfactor0

\f0\fs24 \cf0 import os\
import numpy as np\
import librosa\
from sklearn.model_selection import train_test_split\
from sklearn.neural_network import MLPClassifier\
from sklearn.preprocessing import StandardScaler\
from sklearn.metrics import classification_report, accuracy_score\
\
def extract_features(file_path, mock=False):\
    """Extracts 40 MFCC features from audio, or mocks them for testing."""\
    if mock:\
        return np.random.randn(40)  # Simulates 40 audio frequency features\
    \
    # Real audio feature extraction\
    audio, sample_rate = librosa.load(file_path, res_type='kaiser_fast')\
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)\
    return np.mean(mfccs.T, axis=0)  # Average features over time matrix\
\
# 1. Generate synthetic dataset representing 150 audio samples\
# Target Labels: 0 = Sad, 1 = Happy, 2 = Angry\
np.random.seed(42)\
total_samples = 150\
X = np.array([extract_features(None, mock=True) for _ in range(total_samples)])\
y = np.random.choice([0, 1, 2], size=total_samples)\
\
# 2. Split into training (80%) and testing (20%) sets\
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)\
\
# 3. Scale features so the Neural Network converges effectively\
scaler = StandardScaler()\
X_train_scaled = scaler.fit_transform(X_train)\
X_test_scaled = scaler.transform(X_test)\
\
# 4. Initialize and configure the Neural Network Classifier\
model = MLPClassifier(alpha=0.01, batch_size=16, hidden_layer_sizes=(128, 64), \
                      learning_rate='adaptive', max_iter=400, random_state=42)\
\
# 5. Train the model\
print("Training Speech Emotion Recognition Neural Network...")\
model.fit(X_train_scaled, y_train)\
\
# 6. Evaluate accuracy metrics\
y_pred = model.predict(X_test_scaled)\
print(f"Test Set Accuracy: \{accuracy_score(y_test, y_pred) * 100:.2f\}%")\
print("\\nDetailed Performance Report:")\
print(classification_report(y_test, y_pred, target_names=['Sad', 'Happy', 'Angry']))\
\
# 7. Execution pipeline to predict a single file\
def predict_emotion(file_path):\
    if not os.path.exists(file_path):\
        print(f"\\n[Warning] '\{file_path\}' not found. Simulating pipeline with dummy audio...")\
        features = extract_features(None, mock=True)\
    else:\
        features = extract_features(file_path, mock=False)\
        \
    scaled_features = scaler.transform([features])\
    emotion_mapping = \{0: "Sad", 1: "Happy", 2: "Angry"\}\
    return emotion_mapping[model.predict(scaled_features)[0]]\
\
# Run a test prediction\
print(f"Predicted Emotion for 'live_speech.wav': \{predict_emotion('live_speech.wav')\}")}