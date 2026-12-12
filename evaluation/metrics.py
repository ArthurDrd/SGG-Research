import json
from pathlib import Path
import yaml
try:
    from evaluation.matching import normalize_triplet
except ModuleNotFoundError:
    from matching import normalize_triplet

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
# Calcul des métriques
# --------------------------------------------------


def calculate_metrics(predictions, ground_truth, k, strict_matching):

    selected_predictions = predictions[:k]
    actual_k = len(selected_predictions)

    # Normalisation des triplets GT
    gt_triplets = {
        normalize_triplet(
            (gt["subject"], gt["predicate"], gt["object"]),
            strict_matching
        )
        for gt in ground_truth
    }

    matched = set()

    correct = 0
    duplicate = 0
    incorrect = 0

    # Regroupement des relations GT par prédicat
    gt_by_predicate = {}

    for triplet in gt_triplets:
        predicate = triplet[1]
        gt_by_predicate.setdefault(predicate, set()).add(triplet)

    correct_by_predicate = {
        predicate: set()
        for predicate in gt_by_predicate
    }

    for prediction in selected_predictions:

        triplet = (
            prediction["subject"],
            prediction["predicate"],
            prediction["object"]
        )

        normalized_triplet = normalize_triplet(
            triplet,
            strict_matching
        )

        status = prediction["matching"]["status"]

        if status == "correct":

            if normalized_triplet in gt_triplets:

                correct += 1
                matched.add(normalized_triplet)

                correct_by_predicate[normalized_triplet[1]].add(
                    normalized_triplet
                )

        elif status == "duplicate":

            duplicate += 1

        else:

            incorrect += 1

    # Recall@K
    recall = (
        len(matched) / len(gt_triplets)
        if gt_triplets else 0.0
    )

    # Recall par prédicat
    predicate_recalls = {}

    for predicate, gt_triplets_for_predicate in gt_by_predicate.items():

        found = correct_by_predicate[predicate]

        predicate_recalls[predicate] = (
            len(found) / len(gt_triplets_for_predicate)
            if gt_triplets_for_predicate else 0.0
        )

    # Nombre de relations GT et retrouvées par prédicat
    predicate_counts = {
        predicate: len(gt_triplets_for_predicate)
        for predicate, gt_triplets_for_predicate in gt_by_predicate.items()
    }

    predicate_correct = {
        predicate: len(correct_by_predicate[predicate])
        for predicate in gt_by_predicate
    }

    # Mean Recall@K
    mean_recall = (
        sum(predicate_recalls.values()) / len(predicate_recalls)
        if predicate_recalls else 0.0
    )

    # Taux d'hallucination
    hallucination_rate = (
        incorrect / actual_k
        if actual_k else 0.0
    )

    # Taux de redondance
    redundancy_rate = (
        duplicate / actual_k
        if actual_k else 0.0
    )

    return {
        "requested_k": k,
        "actual_k": actual_k,
        "correct": correct,
        "duplicate": duplicate,
        "incorrect": incorrect,
        "recall": recall,
        "mean_recall": mean_recall,
        "predicate_recalls": predicate_recalls,
        "predicate_counts": predicate_counts,
        "predicate_correct": predicate_correct,
        "hallucination_rate": hallucination_rate,
        "redundancy_rate": redundancy_rate
    }

# --------------------------------------------------
# Traitement d'une image
# --------------------------------------------------

def process_image(data, k_values, strict_matching):

    ground_truth = data["ground_truth"]

    image_results = {}

    for model_name, model_data in data["models"].items():

        predictions = model_data["predictions"]

        image_results[model_name] = {}

        for k in k_values:

            metrics = calculate_metrics(
                predictions,
                ground_truth,
                k,
                strict_matching
            )

            image_results[model_name][f"@{k}"] = metrics

    return {
        "image": data["image"],
        "ground_truth_count": len(ground_truth),
        "models": image_results
    }


# --------------------------------------------------
# Exécution globale
# --------------------------------------------------

def main():

    config = load_config()

    matched_dir = resolve_path(
        config["evaluation"]["matching_output"]
    )

    output_dir = resolve_path(
        config["evaluation"]["metrics_output"]
    )

    k_values = config["evaluation"]["k_values"]

    strict_matching = config["evaluation"]["strict_matching"]

    overwrite = config["execution"]["overwrite_results"]

    # Vérification des valeurs de K
    if not isinstance(k_values, list) or not k_values:
        raise ValueError("evaluation.k_values doit être une liste non vide.")

    if any(not isinstance(k, int) or k <= 0 for k in k_values):
        raise ValueError("Toutes les valeurs de K doivent être des entiers positifs.")

    if len(set(k_values)) != len(k_values):
        raise ValueError("Les valeurs de K ne doivent pas contenir de doublons.")

    if not matched_dir.exists():
        raise FileNotFoundError(
            f"Dossier de matching introuvable : {matched_dir}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    matched_files = sorted(matched_dir.glob("*.json"))

    if not matched_files:
        print("Aucun fichier de matching trouvé.")
        return

    print(f"{len(matched_files)} image(s) à évaluer.")
    print(f"Valeurs de K : {k_values}")
    print(f"Réécriture des résultats : {overwrite}\n")

    success_count = 0
    skipped_count = 0

    for path in matched_files:

        output_path = output_dir / path.name

        if output_path.exists() and not overwrite:

            print(f"[IGNORÉ] Métriques déjà présentes : {path.stem}")
            skipped_count += 1
            continue

        data = load_json(path)

        result = process_image(data, k_values, strict_matching)

        save_json(result, output_path)

        success_count += 1

        print(f"========== {path.stem} ==========")

        for model_name, model_metrics in result["models"].items():

            print(f"\n{model_name.upper()}")

            for k, metrics in model_metrics.items():

                print(
                    f"{k:>5} | "
                    f"Recall: {metrics['recall']:.3f} | "
                    f"Mean Recall: {metrics['mean_recall']:.3f} | "
                    f"Hallucination: {metrics['hallucination_rate']:.3f} | "
                    f"Redundancy: {metrics['redundancy_rate']:.3f} | "
                    f"Prédictions: {metrics['actual_k']}"
                )

        print(f"\nSauvegardé : {output_path}\n")

    print("========== BILAN ==========")
    print(f"Images évaluées : {success_count}")
    print(f"Images ignorées : {skipped_count}")
    print(f"Résultats enregistrés dans : {output_dir}")


if __name__ == "__main__":
    main()
