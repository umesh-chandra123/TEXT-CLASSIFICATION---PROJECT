import streamlit as st
import pandas as pd
import pickle

# Load model and vectorizer
with open("sentiment_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# App Config
st.set_page_config(page_title="Text Sentiment Classifier", layout="wide")
st.sidebar.title("📝 Text Sentiment Classifier")
selected = st.sidebar.radio("Navigate", [
    "🏠 Introduction",
    "📚 About Project",
    "📊 EDA Summary",
    "⚙️ Model Overview",
    "🧪 Predict"
])

# Pages

if selected == "🏠 Introduction":
    st.title("📢 Sentiment Classification App — Project Overview")
    st.markdown("""
    ### 🧠 Project Goal:
    Automatically classify YouTube comments or any text input into **Positive**, **Negative**, or **Neutral** sentiments using NLP and machine learning.

    ### 🔧 Key Features:
    - **Text Preprocessing:** Lowercasing, punctuation & stopword removal, lemmatization  
    - **Labeling:** Sentiment polarity using TextBlob  
    - **TF-IDF Vectorization:** Converts text into feature vectors  
    - **Model Building:** Logistic Regression chosen after comparing with SVM & Random Forest  
    - **Class Balancing:** Downsampling applied  
    - **Deployment:** Streamlit web interface
    """)

elif selected == "📚 About Project":
    st.title("📚 NLP Concepts & Techniques Used")
    st.markdown("""
    ### 1️⃣ Text Cleaning
    - Lowercasing, punctuation removal
    - Stopword removal using NLTK
    - Lemmatization

    ### 2️⃣ Feature Extraction
    - TF-IDF Vectorizer to convert text into numerical format
    - Focus on word importance across documents

    ### 3️⃣ Sentiment Labeling
    - TextBlob was used to label 10,000 YouTube comments:
        - **Positive** → Polarity > 0  
        - **Negative** → Polarity < 0  
        - **Neutral** → Polarity = 0

    ### 4️⃣ Model Training
    - Algorithms tried: Logistic Regression, SVM, Random Forest
    - Best performing model was saved as `.pkl` files
    """)

elif selected == "📊 EDA Summary":
    st.title("📊 Exploratory Data Analysis (EDA)")
    st.markdown("""
    EDA helps explore data characteristics and shapes how we build our models.

    ### 🔍 Key EDA Steps:
    1. **Sentiment Distribution:**  
       Identified imbalance in sentiment labels and applied downsampling.

    2. **Text Length Analysis:**  
       Examined comment lengths to understand structure and remove extreme outliers.

    3. **Word Frequency:**  
       Most frequent words were explored across sentiment categories using WordClouds/bar charts.

    4. **Stopword Analysis:**  
       Measured and removed uninformative stopwords that don’t contribute to sentiment.

    5. **N-gram Patterns:**  
       Bigrams and trigrams helped detect common phrases indicating sentiment.

    These insights shaped the preprocessing pipeline and model inputs.
    """)

elif selected == "⚙️ Model Overview":
    st.title("⚙️ Model Summary")
    st.markdown("""
    ### ✅ Final Pipeline Workflow

    **🧹 Text Cleaning & Preprocessing**  
    - Lowercasing, punctuation removal  
    - Stopword removal with NLTK  
    - Lemmatization for base form extraction  

    **🔡 TF-IDF Vectorizer**  
    - Converts text to numerical feature matrix  
    - Emphasizes important terms across comments  

    **🤖 Classifier: Logistic Regression**  
    - Tried Logistic Regression, SVM, Random Forest  
    - Logistic Regression selected for best performance and efficiency  
    - Trained on a **balanced dataset** (downsampling used)

    ### 📦 Deployment Assets
    - `sentiment_model.pkl` → Trained model
    - `tfidf_vectorizer.pkl` → Trained vectorizer

    These files are used in this Streamlit app for real-time predictions.
    """)

elif selected == "🧪 Predict":
    st.title("🧪 Predict Sentiment")
    st.markdown("Enter any text comment below to classify its sentiment:")

    user_input = st.text_area("✍️ Enter your comment", placeholder="e.g. This video is amazing and very helpful!")

    if st.button("🔍 Classify"):
        if user_input.strip() == "":
            st.warning("Please enter some text.")
        else:
            X = vectorizer.transform([user_input])
            prediction = model.predict(X)[0].lower()

            st.subheader("🔎 Prediction Result")

            if prediction == "positive":
                st.markdown(f"""
                <div style="background-color:#e6f4ea;padding:20px;border-radius:10px;border-left:6px solid #34a853;">
                    <h3 style="color:#0c5132;">✅ Positive Sentiment</h3>
                    <p style="font-size:17px;color:#1e4620;">"{user_input}"</p>
                    <ul style="color:#1e4620;">
                        <li>This comment expresses a favorable opinion or emotion.</li>
                        <li>Words like “amazing”, “helpful”, or “great” influence this classification.</li>
                        <li>Useful for identifying satisfied users or supportive feedback.</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)

            elif prediction == "negative":
                st.markdown(f"""
                <div style="background-color:#f8d7da;padding:20px;border-radius:10px;border-left:6px solid #dc3545;">
                    <h3 style="color:#842029;">⚠️ Negative Sentiment</h3>
                    <p style="font-size:17px;color:#842029;">"{user_input}"</p>
                    <ul style="color:#842029;">
                        <li>This comment reflects dissatisfaction, criticism, or a negative emotion.</li>
                        <li>Common negative triggers include “bad”, “worst”, or “disappointing”.</li>
                        <li>Useful for flagging feedback that may need attention or improvement.</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)

            else:
                st.markdown(f"""
                <div style="background-color:#fff3cd;padding:20px;border-radius:10px;border-left:6px solid #ffc107;">
                    <h3 style="color:#664d03;">📌 Neutral Sentiment</h3>
                    <p style="font-size:17px;color:#664d03;">"{user_input}"</p>
                    <ul style="color:#664d03;">
                        <li>This comment is informational, objective, or emotionally balanced.</li>
                        <li>No strong emotional keywords were detected.</li>
                        <li>Neutral comments are useful for understanding factual or unclear opinions.</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("""---  
            ℹ️ **Sentiment Labels:**  
            - ✅ Positive: Expresses praise or happiness  
            - ⚠️ Negative: Indicates dissatisfaction or criticism  
            - 📌 Neutral: Balanced, factual, or unclear in emotion
            """)

