import pandas as pd
import re
import nltk
import pickle
import numpy as np

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix

# download stopwords
nltk.download("stopwords")

# load dataset
data = pd.read_csv("emails.csv")

# stopwords
stop_words = set(stopwords.words("english"))

# suspicious keywords
keywords = [
    "urgent",
    "bank",
    "verify",
    "password",
    "click",
    "free"
]

# suspicious domains
suspicious_domains = [
    "bit.ly",
    "tinyurl",
    "xyz",
    "ru"
]

# preprocess emails
def preprocess(subject, body, sender):

    text = str(subject) + " " + str(body)
    text = text.lower()

    # find urls
    urls = re.findall(r"http\S+|www\S+", text)

    url_count = len(urls)

    # count keywords
    keyword_count = 0

    for word in keywords:
        if word in text:
            keyword_count += 1

    # sender check
    sender = str(sender).lower()

    sender_flag = 0

    for domain in suspicious_domains:
        if domain in sender:
            sender_flag = 1

    # clean text
    text = re.sub(r"http\S+|www\S+", "url", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)

    words = text.split()

    clean_words = []

    for word in words:
        if word not in stop_words:
            clean_words.append(word)

    clean_text = " ".join(clean_words)

    return clean_text, url_count, keyword_count, sender_flag


# preprocess all rows
processed = data.apply(
    lambda row: preprocess(
        row["subject"],
        row["body"],
        row["sender"]
    ),
    axis=1
)

# add new columns
data["clean_text"] = processed.apply(lambda x: x[0])

data["url_count"] = processed.apply(lambda x: x[1])

data["keyword_count"] = processed.apply(lambda x: x[2])

data["sender_flag"] = processed.apply(lambda x: x[3])

# convert text to vectors
vectorizer = TfidfVectorizer(max_features=5000)

X_text = vectorizer.fit_transform(
    data["clean_text"]
).toarray()

# combine all features
X = np.hstack((
    X_text,
    data[[
        "url_count",
        "keyword_count",
        "sender_flag"
    ]].values
))

# labels
y = data["label"]

# split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2
)

# train model
model = MultinomialNB()

model.fit(X_train, y_train)

# prediction
y_pred = model.predict(X_test)

# accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

# confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:")
print(cm)

# save files
pickle.dump(
    model,
    open("model.pkl", "wb")
)

pickle.dump(
    vectorizer,
    open("vectorizer.pkl", "wb")
)

pickle.dump(
    (X_test, y_test),
    open("test_data.pkl", "wb")
)

print("Model trained successfully")