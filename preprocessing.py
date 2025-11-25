import re
import emoji
import string

import torch
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification
from transformers import AutoTokenizer
from transformers import TrainingArguments
from transformers import Trainer
from transformers import DataCollatorWithPadding
from evaluate import load
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from stopwords_dict import stopwords_dict


# BEST
def preprocess_test1(text):
    # Normalize mentions + urls
    text = re.sub(r"@[A-Za-z0-9_]+", "[USER]", text)
    text = re.sub(r"http\S+|www\.\S+", "[URL]", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text



url_pattern = re.compile(r"http\S+|www\.\S+")
mention_pattern = re.compile(r"@[A-Za-z0-9_]+")
emoji_pattern = re.compile("[" 
    u"\U0001F600-\U0001F64F"  # emoticons
    u"\U0001F300-\U0001F5FF"  # symbols & pictographs
    u"\U0001F680-\U0001F6FF"  # transport & map symbols
    u"\U0001F700-\U0001F77F"  # alchemical symbols
    u"\U0001F780-\U0001F7FF"  
    u"\U0001F800-\U0001F8FF"
    u"\U0001F900-\U0001F9FF"
    u"\U0001FA00-\U0001FA6F"
    u"\U0001FA70-\U0001FAFF"
    u"\U00002700-\U000027BF"  # Dingbats
    u"\U0001F1E0-\U0001F1FF"  # flags (iOS)
"]+", flags=re.UNICODE)
punct_table = str.maketrans("", "", string.punctuation)

def preprocess_test2(text, lang):
    text = emoji_pattern.sub("", text)

    text = mention_pattern.sub("[USER]", text)
    text = url_pattern.sub("[URL]", text)

    text = text.lower()

    text = text.translate(punct_table)

    text = re.sub(r"\s+", " ", text).strip()

    lang_stops = stopwords_dict.get(lang, [])
    if lang_stops:
        text = " ".join([w for w in text.split() if w not in lang_stops])

    return text


def tokenize_function(examples):
    processed = [
        # preprocess_test1(t)
        preprocess_test2(t, l)
        for t, l in zip(examples["text"], examples["lang"])
    ]

    return tokenizer(
        processed,
        padding="max_length",
        truncation=True,
        max_length=128
    )



metric = load("accuracy")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = logits.argmax(axis=-1)
    return metric.compute(predictions=predictions, references=labels)

data_files = {"train": "train_data.csv", "test": "test_data.csv"}
dataset = load_dataset("csv", data_files=data_files)

tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-uncased")

tokenized_datasets = dataset.map(tokenize_function, batched=True)

model_name = "bert-base-multilingual-uncased"
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

for param in model.bert.parameters():
    param.requires_grad = False

for param in model.classifier.parameters():
    param.requires_grad = True


training_args = TrainingArguments(
    output_dir="./results",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=1e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=4,
    weight_decay=0.01,
    save_total_limit=2,
    load_best_model_at_end=True,
    logging_dir="./logs",
    logging_steps=100,
)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics
)


trainer.train()

results = trainer.evaluate()
print(results)

predictions = trainer.predict(tokenized_datasets["test"])
predicted_labels = predictions.predictions.argmax(axis=-1)

print(classification_report(tokenized_datasets["test"]["label"], predicted_labels))

cm = confusion_matrix(tokenized_datasets["test"]["label"], predicted_labels)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Class 0", "Class 1"])
disp.plot()