import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

print("Loading ticket datasets...")

train_data = pd.read_csv(DATA_DIR / "train.csv")
validation_data = pd.read_csv(DATA_DIR / "validation.csv")

X_train = train_data["text"].astype(str)
X_validation = validation_data["text"].astype(str)

print("Training records:", len(train_data))
print("Validation records:", len(validation_data))

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        stop_words="english"
    )),
    ("classifier", LogisticRegression(
        max_iter=2000,
        random_state=42
    ))
])

parameter_grid = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "classifier__C": [0.1, 1, 10]
}

cross_validation = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


def train_and_evaluate(target_column, model_name):

    print("\n" + "=" * 55)
    print(f"TRAINING {model_name.upper()} MODEL")
    print("=" * 55)

    y_train = train_data[target_column]
    y_validation = validation_data[target_column]

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        scoring="f1_macro",
        cv=cross_validation,
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    print("\nBest Parameters:")
    print(grid_search.best_params_)

    predictions = best_model.predict(X_validation)

    accuracy = accuracy_score(y_validation, predictions)

    macro_f1 = f1_score(
        y_validation,
        predictions,
        average="macro"
    )

    print("\nValidation Results")
    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))

    class_labels = best_model.named_steps[
        "classifier"
    ].classes_

    matrix = confusion_matrix(
        y_validation,
        predictions,
        labels=class_labels
    )

    print("\nConfusion Matrix:")

    print(pd.DataFrame(
        matrix,
        index=class_labels,
        columns=class_labels
    ))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=class_labels
    )

    display.plot(cmap="Blues", xticks_rotation=45)

    plt.title(f"{model_name} Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / f"{model_name.lower()}_confusion_matrix.png"
    )

    plt.close()

    return {
        "model": best_model,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "predictions": predictions
    }


category_results = train_and_evaluate(
    "category",
    "Category"
)

priority_results = train_and_evaluate(
    "priority",
    "Priority"
)

category_model = category_results["model"]
priority_model = priority_results["model"]

saved_models = {
    "category_model": category_model,
    "priority_model": priority_model
}

joblib.dump(
    saved_models,
    MODEL_DIR / "ticket_baseline.joblib"
)

print("\nBoth models saved successfully!")

category_predictions = category_results["predictions"]
priority_predictions = priority_results["predictions"]

category_probabilities = category_model.predict_proba(
    X_validation
)

priority_probabilities = priority_model.predict_proba(
    X_validation
)

confusing_tickets = []

for index in range(len(validation_data)):

    actual_category = validation_data.iloc[index]["category"]
    actual_priority = validation_data.iloc[index]["priority"]

    predicted_category = category_predictions[index]
    predicted_priority = priority_predictions[index]

    category_wrong = actual_category != predicted_category
    priority_wrong = actual_priority != predicted_priority

    category_confidence = max(category_probabilities[index])
    priority_confidence = max(priority_probabilities[index])

    confusion_score = 1 - min(
        category_confidence,
        priority_confidence
    )

    reasons = []

    if category_wrong:
        reasons.append(
            "The ticket may contain words shared by different categories."
        )

    if priority_wrong:
        reasons.append(
            "The urgency wording may be unclear or similar to another priority."
        )

    if not reasons:
        reasons.append(
            "The prediction is correct, but the model has relatively lower confidence."
        )

    confusing_tickets.append({
        "text": validation_data.iloc[index]["text"],
        "actual_category": actual_category,
        "predicted_category": predicted_category,
        "actual_priority": actual_priority,
        "predicted_priority": predicted_priority,
        "category_wrong": category_wrong,
        "priority_wrong": priority_wrong,
        "category_confidence": category_confidence,
        "priority_confidence": priority_confidence,
        "confusion_score": confusion_score,
        "possible_reason": " ".join(reasons)
    })


confusing_df = pd.DataFrame(confusing_tickets)

confusing_df = confusing_df.sort_values(
    by="confusion_score",
    ascending=False
).head(10)

print("\n10 LEAST-CONFIDENT TICKETS")
print("-" * 55)

for number, (_, row) in enumerate(
    confusing_df.iterrows(), start=1
):

    print(f"\nTicket {number}")
    print("Text:", row["text"])

    print(
        "Category:",
        row["actual_category"],
        "->",
        row["predicted_category"]
    )

    print(
        "Priority:",
        row["actual_priority"],
        "->",
        row["predicted_priority"]
    )

    print(
        "Category confidence:",
        round(row["category_confidence"], 4)
    )

    print(
        "Priority confidence:",
        round(row["priority_confidence"], 4)
    )

    print("Possible reason:", row["possible_reason"])


confusing_df.to_csv(
    REPORT_DIR / "confusing_tickets.csv",
    index=False
)


with open(
    REPORT_DIR / "task16_output.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("TASK 16 - BASELINE MODEL RESULTS\n")
    file.write("=" * 45 + "\n\n")

    file.write("CATEGORY MODEL\n")

    file.write(
        f"Accuracy: {category_results['accuracy']:.4f}\n"
    )

    file.write(
        f"Macro F1: {category_results['macro_f1']:.4f}\n\n"
    )

    file.write("PRIORITY MODEL\n")

    file.write(
        f"Accuracy: {priority_results['accuracy']:.4f}\n"
    )

    file.write(
        f"Macro F1: {priority_results['macro_f1']:.4f}\n\n"
    )

    file.write("CATEGORY BEST PARAMETERS\n")

    file.write(
        f"ngram_range: {category_model.get_params()['tfidf__ngram_range']}\n"
    )

    file.write(
        f"C: {category_model.get_params()['classifier__C']}\n\n"
    )

    file.write("PRIORITY BEST PARAMETERS\n")

    file.write(
        f"ngram_range: {priority_model.get_params()['tfidf__ngram_range']}\n"
    )

    file.write(
        f"C: {priority_model.get_params()['classifier__C']}\n\n"
    )

    file.write("10 LEAST-CONFIDENT TICKETS\n")

    for number, (_, row) in enumerate(
        confusing_df.iterrows(), start=1
    ):

        file.write(f"\nTicket {number}\n")
        file.write(f"Text: {row['text']}\n")
        file.write(f"Actual category: {row['actual_category']}\n")
        file.write(f"Predicted category: {row['predicted_category']}\n")
        file.write(f"Actual priority: {row['actual_priority']}\n")
        file.write(f"Predicted priority: {row['predicted_priority']}\n")
        file.write(f"Possible reason: {row['possible_reason']}\n")


print("\nTask 16 completed successfully!")
print("Check the models and reports folders for saved files.")