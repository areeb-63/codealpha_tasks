{\rtf1\ansi\ansicpg1252\cocoartf2870
\cocoatextscaling0\cocoaplatform0{\fonttbl\f0\fswiss\fcharset0 Helvetica;}
{\colortbl;\red255\green255\blue255;}
{\*\expandedcolortbl;;}
\paperw11900\paperh16840\margl1440\margr1440\vieww11520\viewh8400\viewkind0
\pard\tx720\tx1440\tx2160\tx2880\tx3600\tx4320\tx5040\tx5760\tx6480\tx7200\tx7920\tx8640\pardirnatural\partightenfactor0

\f0\fs24 \cf0 import numpy as np\
from sklearn.model_selection import train_test_split\
from sklearn.preprocessing import StandardScaler\
from sklearn.linear_model import LogisticRegression\
from sklearn.metrics import accuracy_score\
\
# Features: Income($k), Debt($k), Credit_Years, Past_Defaults | Target: 1=Approve, 0=Deny\
X = np.array([[60, 20, 5, 0], [30, 40, 2, 3], [120, 10, 15, 0], [45, 30, 3, 1], \
              [85, 25, 8, 0], [25, 35, 1, 2], [150, 15, 20, 0], [55, 10, 6, 0]])\
y = np.array([1, 0, 1, 0, 1, 0, 1, 1])\
\
# 1. Split data into training and testing sets to evaluate real-world performance\
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)\
\
# 2. Scale features (crucial so large numbers like income don't overpower small numbers like defaults)\
scaler = StandardScaler()\
X_train_scaled = scaler.fit_transform(X_train)\
X_test_scaled = scaler.transform(X_test)\
\
# 3. Train and test the model\
model = LogisticRegression()\
model.fit(X_train_scaled, y_train)\
accuracy = accuracy_score(y_test, model.predict(X_test_scaled))\
print(f"Model Evaluation Accuracy: \{accuracy * 100:.1f\}%")\
\
# 4. Predict for a new profile: $70k income, $15k debt, 6 years history, 0 defaults\
new_profile = scaler.transform([[70, 15, 6, 0]]) # New data must also be scaled!\
prediction = model.predict(new_profile)\
\
print(f"New Applicant Prediction: \{'Approved' if prediction[0] == 1 else 'Denied'\}")}