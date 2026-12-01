import joblib
import pandas as pd

vet = joblib.load("results/baseline/tfidf_vectorizer.joblib")
modelo = joblib.load("results/baseline/logistic_regression.joblib")

teste = pd.read_csv("data/processed/teste.csv", encoding="utf-8")[["texto", "rotulo"]].dropna()
teste["texto"] = teste["texto"].astype(str)
teste["rotulo"] = teste["rotulo"].astype(int)

X = vet.transform(teste["texto"])
teste["previsto"] = modelo.predict(X)
teste["confianca"] = modelo.predict_proba(X).max(axis=1)
teste["erro"] = teste["previsto"] != teste["rotulo"]

low = teste["texto"].str.lower()
teste["contraste"] = low.str.contains(r"\b(?:mas|porém|porem|contudo|entretanto|só que|no entanto)\b", regex=True)
teste["negacao"] = low.str.contains(r"\b(?:não|nao|nunca|nem|jamais|nada|nenhum|nenhuma)\b", regex=True)
teste["curto"] = teste["texto"].str.split().str.len() <= 5

print("=== Taxa de erro por característica ===")
for col in ["contraste", "negacao", "curto"]:
    print(col)
    print(teste.groupby(col)["erro"].agg(["mean", "count"]).round(3), "\n")

print("=== Taxa de erro por faixa de confiança ===")
teste["faixa"] = pd.cut(teste["confianca"], [0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
print(teste.groupby("faixa", observed=True)["erro"].agg(["mean", "count"]).round(3))