"""Gera os gráficos da análise de erros do baseline TF-IDF + Regressão Logística.

Rode da raiz do projeto:
    python src/evaluation/gerar_graficos.py

Saídas em results/evaluation/:
    grafico_erro_por_confianca.png
    grafico_erro_por_caracteristica.png
    grafico_categorias_auditoria.png   (precisa dos CSVs classificados)
    tabela_taxa_erro.csv
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

BASE = Path("results/baseline")
SAIDA = Path("results/evaluation")
TESTE = Path("data/processed/teste.csv")
AUD_ALEATORIA = SAIDA / "amostra_aleatoria50_classificada.csv"
AUD_TOP = SAIDA / "amostra_top50_classificada.csv"

AZUL, LARANJA, CINZA = "#2b6cb0", "#dd6b20", "#a0aec0"

SAIDA.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------
# 1. Previsões no conjunto de teste
# ---------------------------------------------------------------
vetorizador = joblib.load(BASE / "tfidf_vectorizer.joblib")
modelo = joblib.load(BASE / "logistic_regression.joblib")

teste = pd.read_csv(TESTE, encoding="utf-8")[["texto", "rotulo"]].dropna()
teste["texto"] = teste["texto"].astype(str)
teste["rotulo"] = teste["rotulo"].astype(int)

X = vetorizador.transform(teste["texto"])
teste["previsto"] = modelo.predict(X)
teste["confianca"] = modelo.predict_proba(X).max(axis=1)
teste["erro"] = teste["previsto"] != teste["rotulo"]

taxa_geral = teste["erro"].mean()
print(f"Amostras: {len(teste)} | taxa de erro geral: {taxa_geral:.1%}")

low = teste["texto"].str.lower()
teste["contraste"] = low.str.contains(
    r"\b(?:mas|porém|porem|contudo|entretanto|só que|no entanto)\b", regex=True
)
teste["negacao"] = low.str.contains(
    r"\b(?:não|nao|nunca|nem|jamais|nada|nenhum|nenhuma)\b", regex=True
)

tabela = []

# ---------------------------------------------------------------
# 2. Gráfico: taxa de erro por faixa de confiança
# ---------------------------------------------------------------
bins = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
rotulos_faixa = ["50-60%", "60-70%", "70-80%", "80-90%", "90-100%"]
teste["faixa"] = pd.cut(teste["confianca"], bins=bins, labels=rotulos_faixa, include_lowest=True)
por_faixa = teste.groupby("faixa", observed=True)["erro"].agg(["mean", "count"])

fig, ax = plt.subplots(figsize=(8, 4.8))
barras = ax.bar(por_faixa.index.astype(str), por_faixa["mean"] * 100, color=AZUL)
ax.axhline(taxa_geral * 100, color=LARANJA, linestyle="--", linewidth=1.5,
           label=f"Taxa de erro geral ({taxa_geral:.1%})")
for barra, (_, linha) in zip(barras, por_faixa.iterrows()):
    ax.text(barra.get_x() + barra.get_width() / 2, barra.get_height() + 0.8,
            f"{linha['mean']:.1%}\n(n={int(linha['count'])})", ha="center", va="bottom", fontsize=9)
ax.set_ylim(0, max(por_faixa["mean"].max() * 100 * 1.25, 1))
ax.set_xlabel("Confiança da previsão")
ax.set_ylabel("Taxa de erro (%)")
ax.set_title("Taxa de erro por faixa de confiança - TF-IDF + Regressão Logística")
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(SAIDA / "grafico_erro_por_confianca.png", dpi=200)
plt.close(fig)

for faixa, linha in por_faixa.iterrows():
    tabela.append({"grupo": "faixa de confiança", "categoria": str(faixa),
                   "taxa_erro": linha["mean"], "n": int(linha["count"])})

# ---------------------------------------------------------------
# 3. Gráfico: taxa de erro com x sem contraste / negação
# ---------------------------------------------------------------
caracteristicas = [("contraste", 'Com "mas", "porém"...'), ("negacao", 'Com "não", "nunca"...')]
fig, ax = plt.subplots(figsize=(7.5, 4.8))
largura = 0.35
for i, (col, nome) in enumerate(caracteristicas):
    sem = teste.loc[~teste[col], "erro"]
    com = teste.loc[teste[col], "erro"]
    b1 = ax.bar(i - largura / 2, sem.mean() * 100, largura, color=CINZA,
                label="Sem a característica" if i == 0 else None)
    b2 = ax.bar(i + largura / 2, com.mean() * 100, largura, color=LARANJA,
                label="Com a característica" if i == 0 else None)
    for barra, serie in ((b1, sem), (b2, com)):
        b = barra[0]
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3,
                f"{serie.mean():.1%}\n(n={len(serie)})", ha="center", va="bottom", fontsize=9)
    tabela.append({"grupo": nome, "categoria": "sem", "taxa_erro": sem.mean(), "n": len(sem)})
    tabela.append({"grupo": nome, "categoria": "com", "taxa_erro": com.mean(), "n": len(com)})
ax.set_xticks(range(len(caracteristicas)))
ax.set_xticklabels(["Sentimento misto\n(conectivo adversativo)", "Negação"])
ax.set_ylabel("Taxa de erro (%)")
ax.set_ylim(0, 19)
ax.set_title("Taxa de erro conforme a característica do texto")
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(SAIDA / "grafico_erro_por_caracteristica.png", dpi=200)
plt.close(fig)

pd.DataFrame(tabela).to_csv(SAIDA / "tabela_taxa_erro.csv", index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------
# 4. Gráfico: categorias da auditoria manual
# ---------------------------------------------------------------
if AUD_ALEATORIA.exists() and AUD_TOP.exists():
    aleatoria = pd.read_csv(AUD_ALEATORIA)
    top = pd.read_csv(AUD_TOP)
    nomes = {
        "misto": "Sentimento misto", "negacao": "Negação", "modelo errou": "Modelo errou (sem padrão)",
        "rotulo errado": "Rótulo errado", "sobre entrega": "Sobre entrega (não avalia produto)",
        "pergunta": "Pergunta (não é avaliação)", "giria/typo": "Gíria / erro de digitação",
        "ambiguo": "Ambíguo", "ironia": "Ironia",
    }
    ordem = [c for c in nomes if c in set(aleatoria["categoria_manual"]) | set(top["categoria_manual"])]
    ordem = ordem[::-1]  # barras horizontais: primeiro item fica embaixo

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, df, titulo, cor in ((axes[0], aleatoria, "Amostra aleatória (50 erros)", AZUL),
                                (axes[1], top, "50 erros de maior confiança", LARANJA)):
        contagem = df["categoria_manual"].value_counts().reindex(ordem).fillna(0).astype(int)
        barras = ax.barh([nomes[c] for c in ordem], contagem.values / len(df) * 100, color=cor)
        for barra, n in zip(barras, contagem.values):
            ax.text(barra.get_width() + 0.8, barra.get_y() + barra.get_height() / 2,
                    f"{n / len(df):.0%} ({n})", va="center", fontsize=9)
        ax.set_xlim(0, 65)
        ax.set_xlabel("% dos erros da amostra")
        ax.set_title(titulo)
    fig.suptitle("Auditoria manual dos erros do TF-IDF por categoria", fontsize=13)
    fig.tight_layout()
    fig.savefig(SAIDA / "grafico_categorias_auditoria.png", dpi=200)
    plt.close(fig)
    print("Gráfico das categorias da auditoria gerado.")
else:
    print("Pulei o gráfico da auditoria: copie os CSVs *_classificada.csv para", SAIDA)

print("Arquivos salvos em", SAIDA)