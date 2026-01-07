import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report

# App title
st.title("Naive Bayes Classification App")
st.subheader("Play Tennis Dataset")

# Load dataset
df = pd.read_csv("naive_bayes_dataset.csv")

# Show dataset
st.write("### Dataset Preview")
st.dataframe(df)

# Separate features and target
X = df.drop("PlayTennis", axis=1)
y = df["PlayTennis"]

# Convert categorical data to numeric
X_encoded = pd.get_dummies(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.3, random_state=42
)

# Train Naive Bayes model
model = GaussianNB()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

st.write("### Model Accuracy")
st.success(f"Accuracy: {accuracy:.2f}")

# Classification report
st.write("### Classification Report")
st.text(classification_report(y_test, y_pred))

# User input section
st.write("### Predict Play Tennis")

outlook = st.selectbox("Outlook", df["Outlook"].unique())
temperature = st.selectbox("Temperature", df["Temperature"].unique())
humidity = st.selectbox("Humidity", df["Humidity"].unique())
wind = st.selectbox("Wind", df["Wind"].unique())

# Create input dataframe
input_data = pd.DataFrame({
    "Outlook": [outlook],
    "Temperature": [temperature],
    "Humidity": [humidity],
    "Wind": [wind]
})

# Encode input
input_encoded = pd.get_dummies(input_data)

# Align columns with training data
input_encoded = input_encoded.reindex(columns=X_encoded.columns, fill_value=0)

# Predict button
if st.button("Predict"):
    result = model.predict(input_encoded)
    st.success(f"Prediction: {result[0]}")
