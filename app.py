import streamlit as st
import pickle
import re
import nltk
import numpy as np
from nltk.corpus import stopwords

# download stopwords
nltk.download("stopwords")

# page settings
st.set_page_config(
    page_title="AI Email Security Analyzer",
    page_icon="📧",
    layout="centered"
)

# load trained model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# stopwords
stop_words = set(stopwords.words("english"))

# suspicious keywords
keywords = [
    "urgent",
    "verify",
    "bank",
    "password",
    "click",
    "free"
]

# trusted domains
trusted_domains = [
    "google.com",
    "spotify.com",
    "amazon.com",
    "microsoft.com"
]

# suspicious domains
suspicious_domains = [
    "bit.ly",
    "tinyurl",
    "xyz",
    "ru"
]

# styles
st.markdown("""
<style>

.stApp {
    background-color: #0f172a;
    color: white;
}

.block-container {
    padding-top: 2rem;
    max-width: 850px;
}

h1 {
    text-align: center;
    color: white;
    font-size: 40px;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #94a3b8;
    margin-bottom: 30px;
    font-size: 16px;
}

.stTextInput input,
.stTextArea textarea {
    background-color: #1e293b;
    color: white;
    border-radius: 10px;
    border: 1px solid #334155;
}

.stSelectbox div[data-baseweb="select"] {
    background-color: #1e293b;
    border-radius: 10px;
}

.stButton button {
    background-color: #2563eb;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 22px;
    font-weight: 600;
}

.stButton button:hover {
    background-color: #1d4ed8;
    color: white;
}

.safe-box {
    background-color: #14532d;
    padding: 15px;
    border-radius: 10px;
    text-align: center;
    font-weight: bold;
    margin-top: 15px;
}

.phishing-box {
    background-color: #7f1d1d;
    padding: 15px;
    border-radius: 10px;
    text-align: center;
    font-weight: bold;
    margin-top: 15px;
}

.details-box {
    background-color: #111827;
    padding: 18px;
    border-radius: 12px;
    margin-top: 20px;
    border: 1px solid #1f2937;
}

</style>
""", unsafe_allow_html=True)

# title
st.markdown("<h1>AI Email Security Analyzer</h1>", unsafe_allow_html=True)

st.markdown(
    "<p class='subtitle'>Analyze suspicious emails using machine learning and security checks</p>",
    unsafe_allow_html=True
)

# choose mode
mode = st.selectbox(
    "Choose Detection Mode",
    ["Full Email", "Content Only", "Sender Only"]
)

subject = ""
body = ""
sender = ""

# input fields
if mode == "Full Email":

    subject = st.text_input("Subject")

    body = st.text_area(
        "Email Body",
        height=180
    )

    sender = st.text_input("Sender Email")

elif mode == "Content Only":

    body = st.text_area(
        "Email Body",
        height=180
    )

else:

    sender = st.text_input("Sender Email")


# preprocess function
def preprocess(subject, body, sender, mode):

    text = ""
    sender_flag = 0

    if mode == "Content Only":

        text = body

    elif mode == "Sender Only":

        sender = sender.lower()

        for domain in suspicious_domains:
            if domain in sender:
                sender_flag = 1

        for domain in trusted_domains:
            if domain in sender:
                sender_flag = 0

    else:

        text = subject + " " + body

        sender = sender.lower()

        for domain in suspicious_domains:
            if domain in sender:
                sender_flag = 1

        for domain in trusted_domains:
            if domain in sender:
                sender_flag = 0

    text = text.lower()

    # find urls
    urls = re.findall(r"http\S+|www\S+", text)

    url_count = len(urls)

    # count keywords
    keyword_count = 0

    for word in keywords:
        if word in text:
            keyword_count += 1

    # clean text
    text = re.sub(r"http\S+|www\S+", "url", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)

    words = text.split()

    clean_words = []

    for word in words:
        if word not in stop_words:
            clean_words.append(word)

    clean_text = " ".join(clean_words)

    return clean_text, url_count, keyword_count, sender_flag, urls


# calculate risk score
def calculate_risk(url_count, keyword_count, sender_flag):

    score = 0

    score += url_count * 20
    score += keyword_count * 15
    score += sender_flag * 30

    if score > 100:
        score = 100

    return score


# analyze button
if st.button("Analyze Email"):

    clean_text, url_count, keyword_count, sender_flag, urls = preprocess(
        subject,
        body,
        sender,
        mode
    )

    # convert text
    X_text = vectorizer.transform([clean_text]).toarray()

    # combine features
    X = np.hstack((
        X_text,
        [[url_count, keyword_count, sender_flag]]
    ))

    # prediction
    if mode == "Sender Only":

        if sender_flag == 1:
            prediction = "phishing"
        else:
            prediction = "safe"

    else:

        prediction = model.predict(X)[0]

    # show result
    if prediction == "phishing":

        st.markdown(
            "<div class='phishing-box'>⚠️ Phishing Email Detected</div>",
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            "<div class='safe-box'>✅ Safe Email</div>",
            unsafe_allow_html=True
        )

    # risk score
    risk_score = calculate_risk(
        url_count,
        keyword_count,
        sender_flag
    )

    st.subheader("Risk Score")

    st.progress(risk_score / 100)

    if risk_score < 30:

        st.success(f"Low Risk - {risk_score}%")

    elif risk_score < 70:

        st.warning(f"Medium Risk - {risk_score}%")

    else:

        st.error(f"High Risk - {risk_score}%")

    # details
    st.markdown("<div class='details-box'>", unsafe_allow_html=True)

    st.subheader("Analysis Details")

    st.write(f"Detection Mode: {mode}")
    st.write(f"URLs Found: {url_count}")
    st.write(f"Suspicious Keywords: {keyword_count}")
    st.write(f"Suspicious Sender: {'Yes' if sender_flag else 'No'}")

    if len(urls) > 0:

        st.write("Detected URLs:")

        for url in urls:
            st.code(url)

    st.markdown("</div>", unsafe_allow_html=True)