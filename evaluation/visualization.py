
import json
from pathlib import Path

import matplotlib.pyplot as plt


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = PROJECT_ROOT / "results" / "comparison" / "comparison.json"
OUTPUT_DIR = PROJECT_ROOT / "results" / "comparison" / "plots"

MODELS = {
    "reltr": "RelTR",
    "qwen": "Qwen2.5-VL"
}


# --------------------------------------------------
# Chargement des données
# --------------------------------------------------

def load_comparison():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Fichier de comparaison introuvable : {INPUT_PATH}"
        )

    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data


# --------------------------------------------------
# Extraction des métriques
# --------------------------------------------------

def extract_metric(data, metric):

    k_values = data["dataset"]["k_values"]
    models_data = data["models"]

    results = {}

    for model_key, model_name in MODELS.items():

        model_results = models_data[model_key]

        values = []

        for k in k_values:

            key = f"@{k}"

            value = model_results[key]["macro"][metric]["mean"]

            values.append(value * 100)

        results[model_name] = values

    return k_values, results


# --------------------------------------------------
# Génération des graphiques
# --------------------------------------------------

def plot_metric(data, metric, title, ylabel, filename):

    k_values, results = extract_metric(data, metric)

    plt.figure(figsize=(9, 5))

    for model_name, values in results.items():

        plt.plot(
            k_values,
            values,
            marker="o",
            linewidth=2,
            label=model_name
        )

    plt.title(title)
    plt.xlabel("K (nombre de prédictions)")
    plt.ylabel(ylabel)

    plt.xticks(k_values)
    plt.ylim(0, 100)

    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()

    plt.tight_layout()

    output_path = OUTPUT_DIR / filename

    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"[OK] Graphique généré : {output_path}")


# --------------------------------------------------
# Programme principal
# --------------------------------------------------

def main():

    print("=" * 50)
    print("       SCENE GRAPH GENERATION - VISUALIZATION")
    print("=" * 50)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data = load_comparison()

    print(f"\nDataset : {data['dataset']['image_count']} image(s)")
    print(f"K values : {data['dataset']['k_values']}")

    plot_metric(
        data,
        "recall",
        "Recall@K",
        "Recall (%)",
        "recall_at_k.png"
    )

    plot_metric(
        data,
        "mean_recall",
        "Mean Recall@K",
        "Mean Recall (%)",
        "mean_recall_at_k.png"
    )

    plot_metric(
        data,
        "hallucination_rate",
        "Hallucination Rate@K",
        "Hallucination Rate (%)",
        "hallucination_rate.png"
    )

    plot_metric(
        data,
        "redundancy_rate",
        "Redundancy Rate@K",
        "Redundancy Rate (%)",
        "redundancy_rate.png"
    )

    print("\n[OK] Tous les graphiques ont été générés.")


if __name__ == "__main__":
    main()
