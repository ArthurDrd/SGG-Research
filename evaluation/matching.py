
import json
from pathlib import Path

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
# Chargement
# --------------------------------------------------

def load_json(path):

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data, path):

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


# --------------------------------------------------
# Normalisation pour le matching
# --------------------------------------------------

def normalize_for_matching(label, strict_matching):

    if strict_matching:
        return label

    return " ".join(label.casefold().split())


def normalize_triplet(triplet, strict_matching):

    return tuple(
        normalize_for_matching(label, strict_matching)
        for label in triplet
    )


# --------------------------------------------------
# Extraction du Ground Truth
# --------------------------------------------------

def extract_ground_truth(data, strict_matching):

    objects = {
        obj["id"]: obj["label"]
        for obj in data["objects"]
    }

    triplets = []
    seen = set()

    for relation in data["relations"]:

        subject_id = relation["subject"]
        object_id = relation["object"]

        if subject_id not in objects or object_id not in objects:
            raise ValueError(
                f"ID d'objet inconnu dans le Ground Truth : "
                f"subject={subject_id}, object={object_id}"
            )

        triplet = (
            objects[subject_id],
            relation["predicate"],
            objects[object_id]
        )

        matching_triplet = normalize_triplet(
            triplet,
            strict_matching
        )

        if matching_triplet not in seen:
            triplets.append(triplet)
            seen.add(matching_triplet)

    return triplets


# --------------------------------------------------
# Matching des prédictions
# --------------------------------------------------

def match_predictions(predictions, ground_truth, strict_matching):

    matched_ground_truth = set()
    results = []

    ground_truth_lookup = {
        normalize_triplet(triplet, strict_matching): triplet
        for triplet in ground_truth
    }

    for index, prediction in enumerate(predictions):

        triplet = (
            prediction["subject"],
            prediction["predicate"],
            prediction["object"]
        )

        matching_triplet = normalize_triplet(
            triplet,
            strict_matching
        )

        canonical_triplet = ground_truth_lookup.get(matching_triplet)

        if canonical_triplet is None:

            status = "incorrect"
            matched_gt = None
            duplicate_of = None

        elif matching_triplet not in matched_ground_truth:

            status = "correct"
            matched_ground_truth.add(matching_triplet)

            matched_gt = {
                "subject": canonical_triplet[0],
                "predicate": canonical_triplet[1],
                "object": canonical_triplet[2]
            }

            duplicate_of = None

        else:

            status = "duplicate"
            matched_gt = None

            duplicate_of = next(
                previous["matching"]["prediction_index"]
                for previous in results
                if previous["matching"]["status"] == "correct"
                and normalize_triplet(
                    (
                        previous["subject"],
                        previous["predicate"],
                        previous["object"]
                    ),
                    strict_matching
                ) == matching_triplet
            )

        results.append({
            **prediction,
            "matching": {
                "status": status,
                "prediction_index": index + 1,
                "matched_ground_truth": matched_gt,
                "duplicate_of": duplicate_of
            }
        })

    missing_ground_truth = [
        {
            "subject": triplet[0],
            "predicate": triplet[1],
            "object": triplet[2]
        }
        for triplet in ground_truth
        if normalize_triplet(triplet, strict_matching)
        not in matched_ground_truth
    ]

    summary = {
        "ground_truth_count": len(ground_truth),
        "prediction_count": len(predictions),

        "correct": sum(
            p["matching"]["status"] == "correct"
            for p in results
        ),

        "duplicate": sum(
            p["matching"]["status"] == "duplicate"
            for p in results
        ),

        "incorrect": sum(
            p["matching"]["status"] == "incorrect"
            for p in results
        ),

        "missing_ground_truth_count": len(missing_ground_truth)
    }

    return results, summary, missing_ground_truth


# --------------------------------------------------
# Traitement d'une image
# --------------------------------------------------

def process_image(annotation_path, normalized_path, strict_matching):

    annotation_data = load_json(annotation_path)
    normalized_data = load_json(normalized_path)

    ground_truth = extract_ground_truth(
        annotation_data,
        strict_matching
    )

    model_results = {}

    for model_name, model_data in normalized_data["models"].items():

        predictions = model_data["relations"]

        results, summary, missing = match_predictions(
            predictions,
            ground_truth,
            strict_matching
        )

        model_results[model_name] = {
            "summary": summary,
            "predictions": results,
            "missing_ground_truth": missing
        }

    return {
        "image": normalized_data["image"],
        "ground_truth": [
            {
                "subject": s,
                "predicate": p,
                "object": o
            }
            for s, p, o in ground_truth
        ],
        "models": model_results
    }


# --------------------------------------------------
# Exécution globale
# --------------------------------------------------

def main():

    config = load_config()

    annotations_dir = resolve_path(
        config["dataset"]["annotations_dir"]
    )

    normalized_dir = resolve_path(
        config["processing"]["normalization_output"]
    )

    output_dir = resolve_path(
        config["evaluation"]["matching_output"]
    )

    strict_matching = config["evaluation"]["strict_matching"]
    overwrite = config["execution"]["overwrite_results"]

    output_dir.mkdir(parents=True, exist_ok=True)

    if not annotations_dir.exists():
        raise FileNotFoundError(
            f"Dossier des annotations introuvable : {annotations_dir}"
        )

    if not normalized_dir.exists():
        raise FileNotFoundError(
            f"Dossier des résultats normalisés introuvable : {normalized_dir}"
        )

    annotation_files = {
        path.stem: path
        for path in annotations_dir.glob("*.json")
    }

    normalized_files = {
        path.stem: path
        for path in normalized_dir.glob("*.json")
    }

    common_images = sorted(
        set(annotation_files) & set(normalized_files)
    )

    annotation_only = sorted(
        set(annotation_files) - set(normalized_files)
    )

    normalized_only = sorted(
        set(normalized_files) - set(annotation_files)
    )

    if not common_images:
        print("Aucune paire annotation/résultat normalisé trouvée.")
        return

    print(f"{len(common_images)} image(s) à traiter.")
    print(f"Matching strict : {strict_matching}")
    print(f"Réécriture des résultats : {overwrite}\n")

    success_count = 0
    skipped_count = 0

    for image_name in common_images:

        output_path = output_dir / f"{image_name}.json"

        if output_path.exists() and not overwrite:
            print(f"[IGNORÉ] Matching déjà présent : {image_name}")
            skipped_count += 1
            continue

        result = process_image(
            annotation_files[image_name],
            normalized_files[image_name],
            strict_matching
        )

        save_json(result, output_path)

        success_count += 1

        print(f"========== {image_name} ==========")

        for model_name, model_result in result["models"].items():

            summary = model_result["summary"]

            print(f"\n{model_name.upper()}")
            print(f"  Correctes : {summary['correct']}")
            print(f"  Doublons : {summary['duplicate']}")
            print(f"  Incorrectes : {summary['incorrect']}")
            print(
                f"  Relations GT manquantes : "
                f"{summary['missing_ground_truth_count']}"
            )

        print(f"\nSauvegardé : {output_path}\n")

    print("========== BILAN ==========")
    print(f"Images traitées : {success_count}")
    print(f"Images ignorées : {skipped_count}")

    if annotation_only:
        print(f"Annotations sans résultats normalisés : {annotation_only}")

    if normalized_only:
        print(f"Résultats sans annotations : {normalized_only}")


if __name__ == "__main__":
    main()
