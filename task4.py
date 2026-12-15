import re
import time
import torch
import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    pipeline
)
from torch.utils.data import Dataset

print("Loading dataset...")
categories = [
    "comp.graphics",
    "rec.sport.baseball",
    "sci.med"
]
data = fetch_20newsgroups(
    subset="all",
    categories=categories,
    shuffle=True,
    random_state=42
)
texts = []
labels = []
category_counts = [0, 0, 0]
for text, label in zip(data.data, data.target):
    if category_counts[label] < 500:
        clean_text = re.findall(r"\b[a-z]+\b", text.lower())
        clean_text = " ".join(clean_text[:80])
        if clean_text.strip():
            texts.append(clean_text)
            labels.append(label)
            category_counts[label] += 1
print("Total texts:", len(texts))
print("Category counts:", category_counts)
train_texts, test_texts, train_labels, test_labels = train_test_split(
    texts,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)
print("Training samples:", len(train_texts))
print("Testing samples:", len(test_texts))

print("\nDISTILBERT TOKENIZER")
model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
sentences = [
    "This computer has excellent graphics.",
    "The medicine helped the patient recover."
]
for sentence in sentences:
    encoded = tokenizer(sentence)
    print("\nSentence:", sentence)
    print("Tokens:", tokenizer.convert_ids_to_tokens(encoded["input_ids"]))
    print("Input IDs:", encoded["input_ids"])
    print("Attention Mask:", encoded["attention_mask"])
print("\nSENTIMENT ANALYSIS PIPELINE")

sentiment_pipe = pipeline(
    "sentiment-analysis",
    device=0 if torch.cuda.is_available() else -1
)
sentences = [
    "I really enjoyed this movie.",
    "The service was very disappointing.",
    "The product is okay, nothing special."
]
for sentence in sentences:
    result = sentiment_pipe(sentence)
    print(sentence)
    print(result)
print("\nNER PIPELINE")
ner_pipe = pipeline(
    "ner",
    model="dslim/bert-base-NER",
    aggregation_strategy="simple",
    device=0 if torch.cuda.is_available() else -1
)
sentences = [
    "Barack Obama was born in Hawaii.",
    "Microsoft is located in the United States.",
    "Virat Kohli plays cricket for India."
]
for sentence in sentences:
    result = ner_pipe(sentence)
    print(sentence)
    print(result)

print("\nTRAINING TF-IDF BASELINE")
tfidf = TfidfVectorizer(max_features=5000, stop_words="english")
X_train_tfidf = tfidf.fit_transform(train_texts)
X_test_tfidf = tfidf.transform(test_texts)
tfidf_model = LogisticRegression(max_iter=1000)
start_time = time.time()
tfidf_model.fit(X_train_tfidf, train_labels)
tfidf_training_time = time.time() - start_time
start_time = time.time()
tfidf_predictions = tfidf_model.predict(X_test_tfidf)
tfidf_inference_time = time.time() - start_time
tfidf_accuracy = accuracy_score(test_labels, tfidf_predictions)
tfidf_f1 = f1_score(test_labels, tfidf_predictions, average="macro")
print("TF-IDF Accuracy:", round(tfidf_accuracy, 4))
print("TF-IDF Macro F1:", round(tfidf_f1, 4))

class TextDataset(Dataset):

    def __init__(self, text_list, label_list, tokenizer):
        self.encodings = tokenizer(
            text_list,
            truncation=True,
            max_length=128
        )
        self.labels = label_list

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {
            key: torch.tensor(value[index])
            for key, value in self.encodings.items()
        }

        item["labels"] = torch.tensor(
            self.labels[index],
            dtype=torch.long
        )

        return item
train_dataset = TextDataset(train_texts, train_labels, tokenizer)
test_dataset = TextDataset(test_texts, test_labels, tokenizer)
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

print("\nLOADING DISTILBERT MODEL")
model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=3,
    id2label={
        0: "comp.graphics",
        1: "rec.sport.baseball",
        2: "sci.med"
    },
    label2id={
        "comp.graphics": 0,
        "rec.sport.baseball": 1,
        "sci.med": 2
    }
)
print("DistilBERT model loaded!")

def calculate_metrics(prediction):

    logits, actual_labels = prediction
    predicted_labels = np.argmax(logits, axis=1)

    accuracy = accuracy_score(actual_labels, predicted_labels)
    macro_f1 = f1_score(
        actual_labels,
        predicted_labels,
        average="macro"
    )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1
    }

training_args = TrainingArguments(
    output_dir="./task4_results",
    num_train_epochs=2,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    eval_strategy="epoch",
    save_strategy="no",
    logging_strategy="epoch",
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    data_collator=data_collator,
    compute_metrics=calculate_metrics
) 

print("\nFINE-TUNING DISTILBERT")
start_time = time.time()
trainer.train()
bert_training_time = time.time() - start_time
print("Fine-tuning completed!")

print("\nDISTILBERT EVALUATION")
start_time = time.time()
bert_results = trainer.predict(test_dataset)
bert_inference_time = time.time() - start_time
bert_predictions = np.argmax(
    bert_results.predictions,
    axis=1
)
bert_accuracy = accuracy_score(test_labels, bert_predictions)
bert_f1 = f1_score(
    test_labels,
    bert_predictions,
    average="macro"
)

print("DistilBERT Accuracy:", round(bert_accuracy, 4))
print("DistilBERT Macro F1:", round(bert_f1, 4))
print("\nSAVING MODEL")
trainer.save_model("task4_model")
tokenizer.save_pretrained("task4_model")
print("Model and tokenizer saved successfully!")
print("\nMODEL COMPARISON")

print(
    f"{'Model':<15}"
    f"{'Accuracy':<12}"
    f"{'Macro F1':<12}"
    f"{'Training(s)':<15}"
    f"{'Inference(s)':<15}"
)

print("-" * 69)
print(
    f"{'TF-IDF':<15}"
    f"{tfidf_accuracy:<12.4f}"
    f"{tfidf_f1:<12.4f}"
    f"{tfidf_training_time:<15.2f}"
    f"{tfidf_inference_time:<15.4f}"
)
print(
    f"{'DistilBERT':<15}"
    f"{bert_accuracy:<12.4f}"
    f"{bert_f1:<12.4f}"
    f"{bert_training_time:<15.2f}"
    f"{bert_inference_time:<15.4f}"
)
print("\nTask 4 training completed successfully!")