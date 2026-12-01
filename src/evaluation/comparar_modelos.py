"""Compara os resultados da baseline e do BERTimbau.

Os modelos devem ter um ``metrics.json`` em ``results/baseline`` e
``results/bertimbau``. O script não treina modelos nem recalcula previsões.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path("results")
OUTPUT_DIR = ROOT / "evaluation"
METRIC_NAMES = ["accuracy", "precision", "recall", "f1_score"]
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1_score": "F1-score",
}


def load_metrics(path: Path) -> tuple[dict[str, float], int | None]:
    """Carrega métricas de teste e aceita nomes em português ou inglês."""
    if not path.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {path}. "
            "Execute o treinamento e salve as métricas antes da comparação."
        )

    data = json.loads(path.read_text(encoding="utf-8"))
    test_data = data.get("test", data)
    aliases = {
        "accuracy": ("accuracy", "acuracia"),
        "precision": ("precision", "precisao"),
        "recall": ("recall",),
        "f1_score": ("f1_score", "f1"),
    }
    metrics = {}
    for metric_name, possible_names in aliases.items():
        value = next(
            (test_data[name] for name in possible_names if name in test_data), None
        )
        if value is None:
            raise ValueError(f"Métrica '{metric_name}' não encontrada em {path}.")
        metrics[metric_name] = float(value)

    test_samples = data.get("config", {}).get("test_samples")
    if test_samples is None:
        test_samples = data.get("test_samples")
    return metrics, int(test_samples) if test_samples is not None else None


def main() -> None:
    baseline, baseline_samples = load_metrics(ROOT / "baseline" / "metrics.json")
    bertimbau, bertimbau_samples = load_metrics(
        ROOT / "bertimbau" / "metrics.json"
    )

    rows = []
    for metric_name in METRIC_NAMES:
        rows.append(
            {
                "metrica": METRIC_LABELS[metric_name],
                "baseline": baseline[metric_name],
                "bertimbau": bertimbau[metric_name],
                "diferenca_bertimbau_menos_baseline": bertimbau[metric_name]
                - baseline[metric_name],
            }
        )
    comparison = pd.DataFrame(rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(
        OUTPUT_DIR / "comparacao_modelos.csv", index=False, encoding="utf-8-sig"
    )

    same_test_set = (
        baseline_samples is not None
        and bertimbau_samples is not None
        and baseline_samples == bertimbau_samples
    )
    f1_difference = bertimbau["f1_score"] - baseline["f1_score"]
    if not same_test_set:
        conclusion = (
            "A comparação não é totalmente justa porque os modelos foram "
            "avaliados em quantidades diferentes de exemplos de teste."
        )
    elif f1_difference > 0:
        conclusion = "O BERTimbau obteve F1-score superior ao da baseline."
    elif f1_difference < 0:
        conclusion = "A baseline obteve F1-score superior ao do BERTimbau."
    else:
        conclusion = "Os modelos obtiveram o mesmo F1-score."

    summary = {
        "baseline": baseline,
        "bertimbau": bertimbau,
        "test_samples": {
            "baseline": baseline_samples,
            "bertimbau": bertimbau_samples,
            "same_test_set_size": same_test_set,
        },
        "f1_difference": f1_difference,
        "conclusion": conclusion,
    }
    (OUTPUT_DIR / "comparacao_modelos.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUTPUT_DIR / "conclusao_comparacao.txt").write_text(
        conclusion + "\n", encoding="utf-8"
    )

    positions = range(len(METRIC_NAMES))
    width = 0.36
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.bar(
        [position - width / 2 for position in positions],
        [baseline[name] for name in METRIC_NAMES],
        width,
        label="Baseline",
    )
    axis.bar(
        [position + width / 2 for position in positions],
        [bertimbau[name] for name in METRIC_NAMES],
        width,
        label="BERTimbau",
    )
    axis.set_xticks(list(positions))
    axis.set_xticklabels([METRIC_LABELS[name] for name in METRIC_NAMES])
    axis.set_ylim(0, 1)
    axis.set_ylabel("Valor")
    axis.set_title("Comparação entre Baseline e BERTimbau")
    axis.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "comparacao_modelos.png", dpi=200)
    plt.close(figure)

    print(comparison.to_string(index=False))
    print(f"\n{conclusion}")
    print(f"Resultados salvos em {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
