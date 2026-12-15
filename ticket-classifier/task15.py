import pandas as pd
import random
from pathlib import Path
from sklearn.model_selection import train_test_split

random.seed(42)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
REPORT_DIR = BASE_DIR / "reports"
DATA_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)
categories = {
    "Technical": [
        "My application keeps crashing when I open it",
        "The website is not loading properly",
        "I am facing an error while using the software",
        "The system becomes very slow during usage",
        "I cannot upload files to the application"
    ],
    "Billing": [
        "I was charged twice for my recent purchase",
        "My invoice contains an incorrect amount",
        "I need help with my refund request",
        "The payment was deducted but the order failed",
        "I have a question about my monthly subscription"
    ],
    "Account": [
        "I cannot log in to my account",
        "I need to reset my account password",
        "My account has been locked unexpectedly",
        "I want to update my registered email address",
        "I am unable to verify my account"
    ],
    "Delivery": [
        "My order has not arrived yet",
        "The delivery status has not been updated",
        "I received the wrong delivery address confirmation",
        "My package is delayed",
        "I want to know the expected delivery date"
    ],
    "Product": [
        "The product I received is damaged",
        "The item is different from the description",
        "I received a defective product",
        "Some product accessories are missing",
        "I want to request a product replacement"
    ]
}
priorities = ["Low", "Medium", "High"]
priority_messages = {
    "Low": "Please help me whenever possible.",
    "Medium": "I would appreciate a response soon.",
    "High": "This issue is urgent and needs immediate attention."
}
tickets = []
ticket_number = 1

for category, messages in categories.items():

    for priority in priorities:

        for i in range(40):

            message = messages[i % len(messages)]

            ticket_text = (
                f"{message}. "
                f"{priority_messages[priority]} "
                f"Reference number: TKT{ticket_number:04d}"
            )

            tickets.append({
                "text": ticket_text,
                "category": category,
                "priority": priority
            })

            ticket_number += 1

df = pd.DataFrame(tickets)
print("Original dataset shape:", df.shape)
df["text"] = df["text"].str.lower().str.strip()
df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

df = df.dropna(subset=["text", "category", "priority"])
df = df[df["text"] != ""]
print("\nDataset shape after cleaning:", df.shape)
print("\nCATEGORY DISTRIBUTION")
category_counts = df["category"].value_counts()
print(category_counts)
print("\nPRIORITY DISTRIBUTION")
priority_counts = df["priority"].value_counts()
print(priority_counts)
df["stratify_label"] = (
    df["category"] + "_" + df["priority"]
)
train_df, remaining_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df["stratify_label"]
)
validation_df, test_df = train_test_split(
    remaining_df,
    test_size=0.50,
    random_state=42,
    stratify=remaining_df["stratify_label"]
)
train_df = train_df.drop(columns=["stratify_label"])
validation_df = validation_df.drop(columns=["stratify_label"])
test_df = test_df.drop(columns=["stratify_label"])
df.to_csv(DATA_DIR / "support_tickets.csv", index=False)
train_df.to_csv(DATA_DIR / "train.csv", index=False)
validation_df.to_csv(DATA_DIR / "validation.csv", index=False)
test_df.to_csv(DATA_DIR / "test.csv", index=False)
print("\nDATASET SPLIT SUMMARY")
print("Training records:", len(train_df))
print("Validation records:", len(validation_df))
print("Testing records:", len(test_df))
print("Total records:", len(df))

for name, data in [
    ("TRAINING", train_df),
    ("VALIDATION", validation_df),
    ("TESTING", test_df)
]:

    print(f"\n{name} CATEGORY DISTRIBUTION")
    print(data["category"].value_counts().sort_index())

    print(f"\n{name} PRIORITY DISTRIBUTION")
    print(data["priority"].value_counts().sort_index())
with open(REPORT_DIR / "dataset_summary.txt", "w") as file:
    file.write("SUPPORT TICKET DATASET SUMMARY\n")
    file.write("==============================\n\n")
    file.write(f"Total records: {len(df)}\n")
    file.write(f"Training records: {len(train_df)}\n")
    file.write(f"Validation records: {len(validation_df)}\n")
    file.write(f"Testing records: {len(test_df)}\n")
    file.write("\nCATEGORY COUNTS\n")
    file.write(category_counts.to_string())
    file.write("\n\nPRIORITY COUNTS\n")
    file.write(priority_counts.to_string())
    for name, data in [
        ("TRAINING", train_df),
        ("VALIDATION", validation_df),
        ("TESTING", test_df)
    ]:
        file.write(f"\n\n{name} CATEGORY COUNTS\n")
        file.write(data["category"].value_counts().sort_index().to_string())
        file.write(f"\n\n{name} PRIORITY COUNTS\n")
        file.write(data["priority"].value_counts().sort_index().to_string())
print("\nAll files saved successfully!")
print("Task 15 completed.")