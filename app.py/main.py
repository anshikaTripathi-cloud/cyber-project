import streamlit as st
st.write("Hello World! My project is working!")

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# --- Page Configuration ---
st.set_page_config(page_title="AI Phishing Detector", page_icon="🛡️", layout="centered")

# --- UI Header ---
st.title("🛡️ AI-Powered Phishing & Spam Detector")
st.markdown("### IIT Patna | Capstone Project-I | BSc in CS & AI")
st.write("This application uses Machine Learning (Naive Bayes) to classify emails as Phishing/Spam or Safe (Ham).")

# --- Function to Load Dataset ---
@st.cache_data
def load_and_preprocess_data():
    # Load the Kaggle Spam Dataset
    df = pd.read_csv("spam.csv", encoding='latin-1')
    df = df[['v1', 'v2']] # Selecting relevant columns
    df.columns = ['label', 'message']
    # Mapping labels: ham = 0, spam = 1
    df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})
    return df

try:
    # 1. Prepare Data
    df = load_and_preprocess_data()
    
    # 2. Split Data for Training and Testing
    X_train, X_test, y_train, y_test = train_test_split(df.message, df.label_num, test_size=0.2, random_state=42)
    
    # 3. Feature Extraction (Convert Text to Numbers)
    cv = CountVectorizer()
    X_train_count = cv.fit_transform(X_train.values)
    
    # 4. Model Training (Naive Bayes Algorithm)
    model = MultinomialNB()
    model.fit(X_train_count, y_train)

    # --- User Input Section ---
    st.divider()
    user_input = st.text_area("Paste the Email/Message Content Here:", height=200, placeholder="e.g., Congratulations! You have won a $1000 prize...")

    if st.button("Analyze Security Risk"):
        if user_input.strip():
            # Transform input and predict
            vectorized_input = cv.transform([user_input]).toarray()
            prediction = model.predict(vectorized_input)
            
            # Show Result
            if prediction[0] == 1:
                st.error("🚨 **CRITICAL RISK:** This message is identified as **PHISHING/SPAM**.")
                st.warning("Recommendation: Do not click any links or provide personal data.")
            else:
                st.success("✅ **SAFE:** This message appears to be **LEGITIMATE (HAM)**.")
        else:
            st.info("Please enter text content to begin analysis.")

except FileNotFoundError:
    st.error("Missing Dataset: Please ensure 'spam.csv' is in the same folder as this script.")
except Exception as e:
    st.error(f"An unexpected error occurred: {e}")

# --- Footer ---
st.sidebar.markdown("---")
st.sidebar.title("About Project")
st.sidebar.info("Methodology: Multinomial Naive Bayes\n\nDataset: SMS Spam Collection (Kaggle)")
