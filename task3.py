import re
import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import gensim.downloader as api

# Task 3 - Classical NLP Baseline and Embeddings

categories = [
    "rec.sport.baseball",
    "sci.med",
    "comp.graphics"
]
print("Loading text dataset...")
data = fetch_20newsgroups(
    subset="all",
    categories=categories,
    remove=("headers", "footers", "quotes")
)
texts = data.data
labels = data.target
class_names = data.target_names
print("Total records:", len(texts))
print("Categories:", class_names)
selected_texts = []
selected_labels = []

for category in range(len(class_names)):

    count = 0

    for text, label in zip(texts, labels):

        if label == category and count < 500:

            selected_texts.append(text)
            selected_labels.append(label)

            count += 1
def clean_text(text):

    text = text.lower()

    words = re.findall(r"\b[a-z]+\b", text)

    words = words[:80]

    return " ".join(words)

cleaned_texts = []

for text in selected_texts:

    cleaned_texts.append(clean_text(text))

print("\nDATASET DETAILS")
print("Total cleaned texts:", len(cleaned_texts))

for i, name in enumerate(class_names):
    print(name, ":", selected_labels.count(i))

X_train, X_test, y_train, y_test = train_test_split(
    cleaned_texts,
    selected_labels,
    test_size=0.2,
    random_state=42,
    stratify=selected_labels
)
print("\nTF-IDF MODEL")

tfidf = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)
predictions = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, predictions)
macro_f1 = f1_score(y_test, predictions, average="macro")
print("TF-IDF Accuracy:", round(accuracy, 4))
print("TF-IDF Macro F1:", round(macro_f1, 4))
print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        predictions,
        target_names=class_names
    )
)
print("\nCONFUSION MATRIX")
cm = confusion_matrix(y_test, predictions)
print(cm)
print("\nIMPORTANT WORDS FOR EACH CLASS")
feature_names = tfidf.get_feature_names_out()

for i, class_name in enumerate(class_names):

    important_words = np.argsort(model.coef_[i])[-10:][::-1]

    print("\n", class_name)

    for index in important_words:

        print(feature_names[index], end=", ")

    print()

print("\nLOADING GLOVE MODEL...")
glove = api.load("glove-wiki-gigaword-50")
print("GloVe model loaded successfully!")

words_to_check = ["computer", "medicine"]
for word in words_to_check:

    print("\n5 NEAREST WORDS TO", word.upper())

    similar_words = glove.most_similar(word, topn=5)

    for similar_word, score in similar_words:

        print(similar_word, ":", round(score, 4))
print("\nWORD ANALOGY")

result = glove.most_similar(
    positive=["king", "woman"],
    negative=["man"],
    topn=1
)
print("king - man + woman =", result[0][0])

def sentence_vector(sentence):

    words = sentence.split()

    vectors = []

    for word in words:

        if word in glove:

            vectors.append(glove[word])

    if len(vectors) == 0:

        return np.zeros(50)

    return np.mean(vectors, axis=0)
print("\nCREATING SENTENCE VECTORS...")

X_train_vectors = np.array([
    sentence_vector(text) for text in X_train
])
X_test_vectors = np.array([
    sentence_vector(text) for text in X_test
])

embedding_model = LogisticRegression(max_iter=1000)
embedding_model.fit(X_train_vectors, y_train)
embedding_predictions = embedding_model.predict(X_test_vectors)
embedding_accuracy = accuracy_score(
    y_test,
    embedding_predictions
)
embedding_f1 = f1_score(
    y_test,
    embedding_predictions,
    average="macro"
)
print("\nMODEL COMPARISON")
print("TF-IDF Accuracy:", round(accuracy, 4))
print("TF-IDF Macro F1:", round(macro_f1, 4))
print("GloVe Sentence Accuracy:", round(embedding_accuracy, 4))
print("GloVe Sentence Macro F1:", round(embedding_f1, 4))
print("\nTask 3 completed successfully!")