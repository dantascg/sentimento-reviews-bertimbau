"""Avaliação final do baseline TF-IDF + Regressão Logística no conjunto de teste."""

import json
import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)

BASE = Path("results/baseline")
SAIDA = Path("results/evaluation")
SAIDA.mkdir(parents=True, exist_ok=True)

vetorizador = joblib.load(BASE / "tfidf_vectorizer.joblib")
modelo = joblib.load(BASE / "logistic_regression.joblib")


def prever(textos):
    X = vetorizador.transform(list(textos))
    previstos = modelo.predict(X)
    probs = modelo.predict_proba(X)
    # confiança = probabilidade da classe prevista
    confiancas = probs.max(axis=1)
    return previstos, confiancas, probs[:, 1]


def palavras_influentes(texto, n=5):
    x = vetorizador.transform([texto])
    nomes = vetorizador.get_feature_names_out()
    contrib = x.multiply(modelo.coef_[0]).toarray()[0]
    idx = np.argsort(np.abs(contrib))[::-1][:n]
    return [(nomes[i], round(float(contrib[i]), 2)) for i in idx if contrib[i] != 0]


# ---------------------------------------------------------------
# 1. Carregar teste
# ---------------------------------------------------------------
teste = pd.read_csv("data/processed/teste.csv", encoding="utf-8")
teste = teste[["texto", "rotulo"]].dropna()
teste["texto"] = teste["texto"].astype(str)
teste["rotulo"] = teste["rotulo"].astype(int)

print(f"Amostras de teste: {len(teste)}")
print(teste["rotulo"].value_counts().rename({0: "negativo (0)", 1: "positivo (1)"}))

# ---------------------------------------------------------------
# 2. Métricas
# ---------------------------------------------------------------
y = teste["rotulo"].to_numpy()
prev, conf, p_pos = prever(teste["texto"])

metricas = {
    "accuracy": accuracy_score(y, prev),
    "precision": precision_score(y, prev, zero_division=0),
    "recall": recall_score(y, prev, zero_division=0),
    "f1_score": f1_score(y, prev, zero_division=0),
}
print("\n=== Métricas no TESTE (iguais às do metrics.json) ===")
for k, v in metricas.items():
    print(f"{k:10}: {v:.4f}")

# confere com o que o grupo salvou
try:
    ref = json.loads((BASE / "metrics.json").read_text(encoding="utf-8"))["test"]
    print("\nConferência com metrics.json:")
    for k in metricas:
        print(f"{k:10}: meu={metricas[k]:.4f} | grupo={ref[k]:.4f}")
except Exception as e:
    print("Não consegui ler o metrics.json:", e)

print("\n=== Relatório por classe ===")
print(classification_report(y, prev, target_names=["negativo (0)", "positivo (1)"],
                            digits=3, zero_division=0))

with open(SAIDA / "metricas_tfidf_teste.json", "w", encoding="utf-8") as f:
    json.dump(metricas, f, indent=2)

# ---------------------------------------------------------------
# 3. Matriz de confusão (contagem e normalizada)
# ---------------------------------------------------------------
cm = confusion_matrix(y, prev, labels=[0, 1])
cm_norm = confusion_matrix(y, prev, labels=[0, 1], normalize="true")
rotulos = ["Negativo (0)", "Positivo (1)"]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, m, titulo, fmt in ((axes[0], cm, "Contagem", "d"),
                           (axes[1], cm_norm, "Normalizada por classe real", ".1%")):
    im = ax.imshow(m, cmap="Blues")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=rotulos, yticklabels=rotulos,
           xlabel="Classe predita", ylabel="Classe real", title=f"TF-IDF - {titulo}")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, format(m[i, j], fmt), ha="center", va="center",
                    color="white" if m[i, j] > m.max() / 2 else "black")
fig.tight_layout()
fig.savefig(SAIDA / "matriz_confusao_tfidf_teste.png", dpi=200)
plt.close(fig)

tn, fp, fn, tp = cm.ravel()
print(f"Verdadeiros negativos: {tn} | Falsos positivos: {fp}")
print(f"Falsos negativos:      {fn} | Verdadeiros positivos: {tp}")

# ---------------------------------------------------------------
# 4. Confiança: acertos x erros
# ---------------------------------------------------------------
acertou = prev == y
print(f"\nConfiança média nos acertos: {conf[acertou].mean():.3f}")
print(f"Confiança média nos erros:   {conf[~acertou].mean():.3f}")

plt.figure(figsize=(7, 4))
plt.hist(conf[acertou], bins=20, alpha=0.6, label="Acertos")
plt.hist(conf[~acertou], bins=20, alpha=0.6, label="Erros")
plt.xlabel("Confiança da previsão"); plt.ylabel("Quantidade")
plt.title("Distribuição de confiança - TF-IDF"); plt.legend()
plt.tight_layout(); plt.savefig(SAIDA / "confianca_tfidf.png", dpi=200); plt.close()

# ---------------------------------------------------------------
# 5. Análise de erros
# ---------------------------------------------------------------
NEG = r"\b(não|nao|nunca|nem|jamais|nada|nenhum|nenhuma)\b"
CONTRASTE = r"\b(mas|porém|porem|contudo|entretanto|só que|no entanto)\b"

erros = teste.copy()
erros["previsto"] = prev
erros["confianca"] = conf
erros = erros[erros["rotulo"] != erros["previsto"]].copy()
erros["tipo_erro"] = np.where(erros["rotulo"] == 1, "falso negativo", "falso positivo")
low = erros["texto"].str.lower()
erros["tem_contraste"] = low.str.contains(CONTRASTE, regex=True)
erros["tem_negacao"] = low.str.contains(NEG, regex=True)
erros["n_palavras"] = erros["texto"].str.split().str.len()
erros["palavras_influentes"] = erros["texto"].apply(lambda t: palavras_influentes(t, 4))
erros["categoria_manual"] = ""   # você preenche na mão depois
erros = erros.sort_values("confianca", ascending=False)

erros.to_csv(SAIDA / "erros_tfidf.csv", index=False, encoding="utf-8-sig")

print(f"\nTotal de erros: {len(erros)} de {len(teste)} ({len(erros)/len(teste):.1%})")
print(erros["tipo_erro"].value_counts().to_string())
print(f"Erros com 'mas/porém...': {erros['tem_contraste'].sum()}")
print(f"Erros com negação:        {erros['tem_negacao'].sum()}")
print(f"Erros em textos curtos (<=5 palavras): {(erros['n_palavras'] <= 5).sum()}")

print("\n=== 15 erros com maior confiança ===")
pd.set_option("display.max_colwidth", 90, "display.width", 200)
print(erros[["texto", "rotulo", "previsto", "confianca"]].head(15).to_string(index=False))

# ---------------------------------------------------------------
# 6. Testes de robustez e casos difíceis
# ---------------------------------------------------------------
casos = {
    "positivo claro": "Adorei, superou as expectativas!",
    "negativo claro": "Horrível, nunca mais compro.",
    "misto": "Chegou rápido, mas a qualidade é péssima.",
    "negação": "Não é ruim, gostei bastante.",
    "ironia": "Ótimo, quebrou no primeiro dia.",
    "vazio": "",
    "só espaços": "     ",
    "só pontuação": "!!!???",
    "números": "12345",
    "emoji": "😀😡👍",
    "outro idioma": "This product is amazing",
    "texto muito longo": "ótimo produto " * 500,
}
linhas = []
for nome, texto in casos.items():
    try:
        p, c, _ = prever([texto])
        linhas.append({"caso": nome, "classe": int(p[0]), "confianca": round(float(c[0]), 2),
                       "palavras": palavras_influentes(texto, 3)})
    except Exception as e:
        linhas.append({"caso": nome, "classe": f"ERRO {type(e).__name__}", "confianca": None, "palavras": []})
robustez = pd.DataFrame(linhas)
print("\n=== Robustez e casos difíceis ===")
print(robustez.to_string(index=False))
robustez.to_csv(SAIDA / "robustez_tfidf.csv", index=False, encoding="utf-8-sig")

print(f"\nArquivos salvos em {SAIDA}/")
erros = pd.read_csv("results/evaluation/erros_tfidf.csv")
amostra = erros.head(50)[["texto", "rotulo", "previsto", "confianca"]].copy()
amostra["categoria_manual"] = ""
amostra.to_csv("results/evaluation/amostra_auditoria.csv", index=False, encoding="utf-8-sig")
