
import json
from pathlib import Path
from statistics import mean, pstdev

import yaml


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "experiments" / "config.yaml"


def load_config():

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def resolve_path(path):

    path = Path(path)

    return path if path.is_absolute() else PROJECT_ROOT / path


# --------------------------------------------------
# Chargement et sauvegarde
# --------------------------------------------------

def load_json(path):

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data, path):

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


# --------------------------------------------------
# Statistiques
# --------------------------------------------------

def calculate_average(values):

    if not values:
        return {
            "mean": 0.0,
            "std": 0.0
        }

    return {
        "mean": mean(values),
        "std": pstdev(values)
    }


# --------------------------------------------------
# Agrégation d'un modèle pour un K donné
# --------------------------------------------------

def aggregate_model(model_results, model_name, k):

    recalls = []
    mean_recalls = []
    hallucination_rates = []
    redundancy_rates = []

    total_ground_truth = 0
    total_predictions = 0

    total_correct = 0
    total_duplicate = 0
    total_incorrect = 0

    predicate_counts = {}
    predicate_correct = {}

    image_count = 0

    for image_data in model_results:

        model_metrics = image_data["models"]

        if model_name not in model_metrics:
            continue

        metrics_key = f"@{k}"

        if metrics_key not in model_metrics[model_name]:
            raise ValueError(
                f"Métriques manquantes pour {image_data['image']} "
                f"({model_name}, {metrics_key}). "
                "Il faut régénérer les métriques individuelles."
            )

        metrics = model_metrics[model_name][metrics_key]

        # Vérification des champs nécessaires à l'agrégation
        required_fields = [
            "predicate_counts",
            "predicate_correct"
        ]

        missing_fields = [
            field for field in required_fields
            if field not in metrics
        ]

        if missing_fields:
            raise ValueError(
                f"Métriques incomplètes pour {image_data['image']} "
                f"({model_name}, {metrics_key}). "
                f"Champs manquants : {missing_fields}. "
                "Il faut régénérer les métriques individuelles."
            )

        if sum(metrics["predicate_counts"].values()) != image_data["ground_truth_count"]:
            raise ValueError(
                f"Incohérence du nombre de relations GT pour "
                f"{image_data['image']} ({model_name}, {metrics_key})."
            )

        image_count += 1

        # Métriques individuelles
        recalls.append(metrics["recall"])
        mean_recalls.append(metrics["mean_recall"])
        hallucination_rates.append(metrics["hallucination_rate"])
        redundancy_rates.append(metrics["redundancy_rate"])

        # Compteurs globaux
        total_ground_truth += sum(metrics["predicate_counts"].values())
        total_predictions += metrics["actual_k"]

        total_correct += metrics["correct"]
        total_duplicate += metrics["duplicate"]
        total_incorrect += metrics["incorrect"]

        # Agrégation par prédicat
        for predicate, count in metrics["predicate_counts"].items():

            predicate_counts[predicate] = (
                predicate_counts.get(predicate, 0) + count
            )

        for predicate, count in metrics["predicate_correct"].items():

            predicate_correct[predicate] = (
                predicate_correct.get(predicate, 0) + count
            )

    if image_count == 0:
        return None

    # Recall micro
    recall_micro = (
        total_correct / total_ground_truth
        if total_ground_truth else 0.0
    )

    # Mean Recall global par prédicat
    predicate_recalls = {}

    for predicate, count in predicate_counts.items():

        found = predicate_correct.get(predicate, 0)

        predicate_recalls[predicate] = (
            found / count if count else 0.0
        )

    mean_recall_global = (
        mean(predicate_recalls.values())
        if predicate_recalls else 0.0
    )

    # Taux globaux
    hallucination_micro = (
        total_incorrect / total_predictions
        if total_predictions else 0.0
    )

    redundancy_micro = (
        total_duplicate / total_predictions
        if total_predictions else 0.0
    )

    return {
        "image_count": image_count,

        "macro": {
            "recall": calculate_average(recalls),
            "mean_recall": calculate_average(mean_recalls),
            "hallucination_rate": calculate_average(hallucination_rates),
            "redundancy_rate": calculate_average(redundancy_rates)
        },

        "micro": {
            "recall": recall_micro,
            "hallucination_rate": hallucination_micro,
            "redundancy_rate": redundancy_micro
        },

        "mean_recall_global": mean_recall_global,

        "predicate_recalls_global": predicate_recalls,

        "counts": {
            "ground_truth": total_ground_truth,
            "predictions": total_predictions,
            "correct": total_correct,
            "duplicate": total_duplicate,
            "incorrect": total_incorrect
        }
    }


# --------------------------------------------------
# Comparaison des modèles
# --------------------------------------------------

def compare_models(image_results, model_names, k_values):

    comparison = {}

    for model_name in model_names:

        comparison[model_name] = {}

        for k in k_values:

            aggregated = aggregate_model(
                image_results,
                model_name,
                k
            )

            if aggregated is not None:

                comparison[model_name][f"@{k}"] = aggregated

    return comparison


# --------------------------------------------------
# Exécution globale
# --------------------------------------------------

def main():

    config = load_config()

    metrics_dir = resolve_path(
        config["evaluation"]["metrics_output"]
    )

    output_dir = resolve_path(
        config["evaluation"]["comparison_output"]
    )

    k_values = config["evaluation"]["k_values"]

    if not metrics_dir.exists():
        raise FileNotFoundError(
            f"Dossier de métriques introuvable : {metrics_dir}"
        )

    metrics_files = sorted(
        metrics_dir.glob("*.json")
    )

    # Exclure les éventuels fichiers de comparaison
    metrics_files = [
        path for path in metrics_files
        if path.stem != "comparison"
    ]

    if not metrics_files:
        print("Aucun fichier de métriques trouvé.")
        return

    print(f"{len(metrics_files)} image(s) à comparer.\n")

    image_results = [
        load_json(path)
        for path in metrics_files
    ]

    # Identifier les modèles activés dans la configuration
    model_names = sorted(
        model_name
        for model_name, model_config in config["models"].items()
        if model_config["enabled"]
    )

    if not model_names:
        raise ValueError("Aucun modèle activé dans la configuration.")

    # Vérifier que chaque image possède les métriques
    # de tous les modèles à comparer
    for image_data in image_results:

        available_models = set(image_data["models"])
        expected_models = set(model_names)

        if available_models != expected_models:
            raise ValueError(
                f"Comparaison impossible pour {image_data['image']} : "
                f"modèles attendus = {sorted(expected_models)}, "
                f"modèles disponibles = {sorted(available_models)}."
            )

    print(f"Modèles détectés : {model_names}")

    # Comparaison
    comparison = compare_models(
        image_results,
        model_names,
        k_values
    )

    result = {
        "dataset": {
            "image_count": len(image_results),
            "k_values": k_values
        },
        "models": comparison
    }

    # Sauvegarde
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "comparison.json"

    save_json(result, output_path)

    # Affichage
    print("\n========== COMPARAISON GLOBALE ==========")

    for model_name, model_results in comparison.items():

        print(f"\n{model_name.upper()}")

        for k, metrics in model_results.items():

            print(
                f"\n{k} | "
                f"Recall macro : "
                f"{metrics['macro']['recall']['mean']:.3f} | "
                f"Recall micro : "
                f"{metrics['micro']['recall']:.3f} | "
                f"Mean Recall macro : "
                f"{metrics['macro']['mean_recall']['mean']:.3f} | "
                f"Mean Recall global : "
                f"{metrics['mean_recall_global']:.3f}"
            )

            print(
                f"Hallucination : "
                f"{metrics['micro']['hallucination_rate']:.3f} | "
                f"Redundancy : "
                f"{metrics['micro']['redundancy_rate']:.3f}"
            )

    print("\n========== BILAN ==========")
    print(f"Images analysées : {len(image_results)}")
    print(f"Modèles comparés : {len(model_names)}")
    print(f"Résultats enregistrés dans : {output_path}")


if __name__ == "__main__":
    main()
