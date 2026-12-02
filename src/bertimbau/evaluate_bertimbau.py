"""Avalia um BERTimbau já treinado no teste completo."""

from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from datasets import Dataset
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


MODEL_DIR = "results/bertimbau/model"
RESULTS_DIR = "results/bertimbau"
TEST_PATH = "data/processed/teste.csv"
MAX_LENGTH = 128


def compute_metrics(eval_prediction):
    logits, labels = eval_prediction
    predictions = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0
    )
    return {
        "acuracia": accuracy_score(labels, predictions),
        "precisao": precision,
        "recall": recall,
        "f1_score": f1,
    }


def main() -> None:
    if not os.path.isdir(MODEL_DIR):
        raise FileNotFoundError(
            f"Modelo não encontrado em {MODEL_DIR}. Execute o treinamento primeiro."
        )

    dataframe = pd.read_csv(TEST_PATH, encoding="utf-8")
    dataframe = dataframe[["texto", "rotulo"]].dropna()
    dataset = Dataset.from_pandas(
        dataframe.rename(columns={"texto": "text", "rotulo": "label"}),
        preserve_index=False,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    dataset = dataset.map(
        lambda examples: tokenizer(
            examples["text"], truncation=True, max_length=MAX_LENGTH
        ),
        batched=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    args = TrainingArguments(
        output_dir=os.path.join(RESULTS_DIR, "evaluation_checkpoints"),
        per_device_eval_batch_size=64,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=args,
        eval_dataset=dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    output = trainer.predict(dataset)
    predictions = np.argmax(output.predictions, axis=-1)
    labels = output.label_ids
    metrics = {
        "model_name": "neuralmind/bert-base-portuguese-cased",
        "train_samples": 2000,
        "validation_samples": 500,
        "test_samples": len(dataset),
        "max_length": MAX_LENGTH,
        "num_train_epochs": 1,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "test": {
            key.removeprefix("test_"): float(value)
            for key, value in output.metrics.items()
            if key.startswith("test_")
        },
    }
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)

    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negativo (0)", "Positivo (1)"],
        yticklabels=["Negativo (0)", "Positivo (1)"],
    )
    plt.xlabel("Predito")
    plt.ylabel("Real")
    plt.title("Matriz de Confusão - BERTimbau (teste completo)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "matriz_confusao_test.png"), dpi=200)
    plt.close()
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
