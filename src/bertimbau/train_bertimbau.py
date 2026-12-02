"""Treina e avalia o BERTimbau para classificação binária de sentimentos."""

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


MODEL_NAME = "neuralmind/bert-base-portuguese-cased"
DATA_DIR = "data/processed"
RESULTS_DIR = "results/bertimbau"
MODEL_DIR = os.path.join(RESULTS_DIR, "model")
CHECKPOINT_DIR = os.path.join(RESULTS_DIR, "checkpoints")
MAX_LENGTH = 128


def ajustar_colunas(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Padroniza as colunas de texto e rótulo."""
    dataframe = dataframe.copy()
    dataframe.columns = [str(column).lower().strip() for column in dataframe.columns]
    text_column = "texto" if "texto" in dataframe.columns else "text"
    label_column = "rotulo" if "rotulo" in dataframe.columns else "label"
    dataframe = dataframe.rename(
        columns={text_column: "text", label_column: "label"}
    )
    dataframe = dataframe[["text", "label"]].dropna()
    dataframe["text"] = dataframe["text"].astype(str)
    dataframe["label"] = dataframe["label"].astype(int)
    return dataframe


def carregar_dataset(nome: str) -> Dataset:
    dataframe = pd.read_csv(os.path.join(DATA_DIR, nome), encoding="utf-8")
    return Dataset.from_pandas(ajustar_colunas(dataframe), preserve_index=False)


def tokenize_function(examples, tokenizer):
    return tokenizer(
        examples["text"], truncation=True, max_length=MAX_LENGTH
    )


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
    os.makedirs(RESULTS_DIR, exist_ok=True)

    train_dataset = carregar_dataset("treino.csv")
    validation_dataset = carregar_dataset("validacao.csv")
    test_dataset = carregar_dataset("teste.csv")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenize = lambda examples: tokenize_function(examples, tokenizer)

    train_tokenized = train_dataset.map(tokenize, batched=True)
    validation_tokenized = validation_dataset.map(tokenize, batched=True)
    test_tokenized = test_dataset.map(tokenize, batched=True)

    # Amostra reduzida para permitir execução rápida em CPU.
    train_tokenized = train_tokenized.shuffle(seed=42).select(
        range(min(2000, len(train_tokenized)))
    )
    validation_tokenized = validation_tokenized.shuffle(seed=42).select(
        range(min(500, len(validation_tokenized)))
    )
    test_tokenized = test_tokenized.shuffle(seed=42).select(
        range(min(500, len(test_tokenized)))
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Executando no dispositivo: {device}")

    training_args = TrainingArguments(
        output_dir=CHECKPOINT_DIR,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=1,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1_score",
        logging_steps=20,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tokenized,
        eval_dataset=validation_tokenized,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    print("\n--- Iniciando o treinamento rápido ---")
    trainer.train()

    print("\n--- Salvando o modelo e o tokenizer ---")
    trainer.save_model(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    print("\n--- Avaliando no conjunto de teste ---")
    predictions_output = trainer.predict(test_tokenized)
    predictions = np.argmax(predictions_output.predictions, axis=-1)
    labels = predictions_output.label_ids

    test_metrics = {
        key.removeprefix("test_"): float(value)
        for key, value in predictions_output.metrics.items()
        if key.startswith("test_")
    }
    metrics = {
        "model_name": MODEL_NAME,
        "train_samples": len(train_tokenized),
        "validation_samples": len(validation_tokenized),
        "test_samples": len(test_tokenized),
        "max_length": MAX_LENGTH,
        "num_train_epochs": 1,
        "device": device,
        "test": test_metrics,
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
    plt.title("Matriz de Confusão - BERTimbau")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "matriz_confusao_test.png"), dpi=200)
    plt.close()

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Resultados salvos em {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
