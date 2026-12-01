import os
import json
import torch
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments, DataCollatorWithPadding
from datasets import Dataset

MODEL_NAME = "neuralmind/bert-base-portuguese-cased"
RESULTS_DIR = "results/bertimbau"
MODEL_DIR = os.path.join(RESULTS_DIR, "model")
os.makedirs(RESULTS_DIR, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Executando no dispositivo: {device}")


df_train = pd.read_csv("data/processed/treino.csv")
df_val = pd.read_csv("data/processed/validacao.csv")
df_test = pd.read_csv("data/processed/teste.csv")

def ajustar_colunas(df):
    colunas = [str(c).lower().strip() for c in df.columns]
    df.columns = colunas
    col_texto = 'texto' if 'texto' in colunas else ('text' if 'text' in colunas else colunas[0])
    col_rotulo = 'rotulo' if 'rotulo' in colunas else ('sentimento' if 'sentimento' in colunas else ('nota' if 'nota' in colunas else colunas[-1]))
    df = df.rename(columns={col_texto: "text", col_rotulo: "label"})
    df["label"] = df["label"].astype(int)
    return df

df_train = ajustar_colunas(df_train)
df_val = ajustar_colunas(df_val)
df_test = ajustar_colunas(df_test)


ds_train = Dataset.from_pandas(df_train[["text", "label"]])
ds_val = Dataset.from_pandas(df_val[["text", "label"]])
ds_test = Dataset.from_pandas(df_test[["text", "label"]])

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, max_length=128)

ds_train_tok = ds_train.map(tokenize_function, batched=True)
ds_val_tok = ds_val.map(tokenize_function, batched=True)
ds_test_tok = ds_test.map(tokenize_function, batched=True)


ds_train_tok = ds_train_tok.shuffle(seed=42).select(range(min(2000, len(ds_train_tok))))
ds_val_tok = ds_val_tok.shuffle(seed=42).select(range(min(500, len(ds_val_tok))))
ds_test_tok = ds_test_tok.shuffle(seed=42).select(range(min(500, len(ds_test_tok))))


model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='binary')
    acc = accuracy_score(labels, predictions)
    return {'acuracia': acc, 'precisao': precision, 'recall': recall, 'f1_score': f1}

training_args = TrainingArguments(
    output_dir="./resultados_bertimbau",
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
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=ds_train_tok,
    eval_dataset=ds_val_tok,
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    compute_metrics=compute_metrics,
)

print("\n--- Iniciando o Treinamento Rápido ---")
trainer.train()

print("\n--- Salvando o modelo e o tokenizer ---")
trainer.save_model(MODEL_DIR)
tokenizer.save_pretrained(MODEL_DIR)

print("\n--- Avaliando no Conjunto de Teste ---")
predictions_output = trainer.predict(ds_test_tok)
y_preds = np.argmax(predictions_output.predictions, axis=-1)
y_true = predictions_output.label_ids

print("\n================ MÉTRICAS FINAIS ================")
test_metrics = {}
for key, value in predictions_output.metrics.items():
    if "test_" in key:
        metric_name = key.replace("test_", "")
        test_metrics[metric_name] = float(value)
        print(f"{metric_name.capitalize()}: {value:.4f}")

metrics = {
    "model_name": MODEL_NAME,
    "train_samples": len(ds_train_tok),
    "validation_samples": len(ds_val_tok),
    "test_samples": len(ds_test_tok),
    "max_length": 128,
    "num_train_epochs": 1,
    "device": device,
    "test": test_metrics,
}
with open(os.path.join(RESULTS_DIR, "metrics.json"), "w", encoding="utf-8") as file:
    json.dump(metrics, file, ensure_ascii=False, indent=2)
print(f"Métricas salvas em '{os.path.join(RESULTS_DIR, 'metrics.json')}'.")

cm = confusion_matrix(y_true, y_preds)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Negativo (0)', 'Positivo (1)'], yticklabels=['Negativo (0)', 'Positivo (1)'])
plt.xlabel('Predito')
plt.ylabel('Real')
plt.title('Matriz de Confusão - BERTimbau')
plt.tight_layout()
confusion_matrix_path = os.path.join(RESULTS_DIR, "matriz_confusao_test.png")
plt.savefig(confusion_matrix_path)
print(f"\nMatriz de confusão salva como '{confusion_matrix_path}'!")
