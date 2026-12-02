"""Demonstra a classificação de uma nova avaliação."""

from __future__ import annotations

import argparse
from pathlib import Path


def predict_baseline(text: str) -> tuple[int, float]:
    import joblib

    vectorizer = joblib.load("results/baseline/tfidf_vectorizer.joblib")
    model = joblib.load("results/baseline/logistic_regression.joblib")
    features = vectorizer.transform([text])
    prediction = int(model.predict(features)[0])
    confidence = float(model.predict_proba(features).max())
    return prediction, confidence


def predict_bertimbau(text: str) -> tuple[int, float]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir = Path("results/bertimbau/model")
    if not model_dir.exists():
        raise FileNotFoundError(
            "Modelo BERTimbau não encontrado. Execute "
            "src/bertimbau/train_bertimbau.py primeiro."
        )
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        probabilities = torch.softmax(model(**encoded).logits, dim=-1)[0]
    prediction = int(torch.argmax(probabilities).item())
    return prediction, float(probabilities[prediction].item())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["baseline", "bertimbau"], default="baseline")
    parser.add_argument("--text", required=True, help="Avaliação a classificar")
    args = parser.parse_args()

    if args.model == "baseline":
        prediction, confidence = predict_baseline(args.text)
    else:
        prediction, confidence = predict_bertimbau(args.text)

    label = "positiva" if prediction == 1 else "negativa"
    print(f"Modelo: {args.model}")
    print(f"Avaliação: {args.text}")
    print(f"Previsão: {label} (classe {prediction})")
    print(f"Confiança: {confidence:.2%}")


if __name__ == "__main__":
    main()
