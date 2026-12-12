
import json
import yaml
from pathlib import Path


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "experiments/config.yaml"


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_path(path):
    """Résout un chemin relatif à la racine du projet."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return config


# --------------------------------------------------
# Vocabulaire
# --------------------------------------------------

def flatten_vocabulary(data):
    labels = []

    for category in data["categories"].values():
        labels.extend(category)

    return set(labels)


def load_vocabularies(config):
    objects_path = resolve_path(
        config["dataset"]["objects_vocabulary"]
    )

    predicates_path = resolve_path(
        config["dataset"]["predicates_vocabulary"]
    )

    return {
        "objects": flatten_vocabulary(load_json(objects_path)),
        "predicates": flatten_vocabulary(load_json(predicates_path))
    }


# --------------------------------------------------
# Normalisation des labels
# --------------------------------------------------

def normalize_label(label, mapping, vocabulary):

    normalized = mapping.get(label, label)

    return {
        "label": normalized,
        "original_label": label,
        "in_vocabulary": normalized in vocabulary
    }


# --------------------------------------------------
# Normalisation d'une relation
# --------------------------------------------------

def normalize_relation(subject, predicate, obj,
                       metadata, mapping, vocabularies):

    normalized_subject = normalize_label(
        subject, mapping["objects"], vocabularies["objects"]
    )

    normalized_predicate = normalize_label(
        predicate, mapping["predicates"], vocabularies["predicates"]
    )

    normalized_object = normalize_label(
        obj, mapping["objects"], vocabularies["objects"]
    )

    return {
        "subject": normalized_subject["label"],
        "predicate": normalized_predicate["label"],
        "object": normalized_object["label"],

        "metadata": {
            **metadata,

            "original_labels": {
                "subject": normalized_subject["original_label"],
                "predicate": normalized_predicate["original_label"],
                "object": normalized_object["original_label"]
            },

            "vocabulary_checks": {
                "subject": normalized_subject["in_vocabulary"],
                "predicate": normalized_predicate["in_vocabulary"],
                "object": normalized_object["in_vocabulary"]
            }
        }
    }


# --------------------------------------------------
# Normalisation RelTR
# --------------------------------------------------

def normalize_reltr(data, mapping, vocabularies):

    relations = []

    for prediction in data["predictions"]:

        metadata = {
            "query_id": prediction["query_id"],
            "rank": prediction["rank"],
            "score": prediction["score"],

            "subject_confidence": prediction["subject"]["confidence"],
            "predicate_confidence": prediction["predicate"]["confidence"],
            "object_confidence": prediction["object"]["confidence"],

            "subject_no_object_confidence":
                prediction["subject"]["no_object_confidence"],
            "predicate_no_object_confidence":
                prediction["predicate"]["no_object_confidence"],
            "object_no_object_confidence":
                prediction["object"]["no_object_confidence"],

            "passes_original_threshold":
                prediction["passes_original_threshold"],
            "passes_no_object_check":
                prediction["passes_no_object_check"],

            "subject_bbox": prediction["subject"]["bbox"],
            "object_bbox": prediction["object"]["bbox"]
        }

        relation = normalize_relation(
            prediction["subject"]["label"],
            prediction["predicate"]["label"],
            prediction["object"]["label"],
            metadata,
            mapping,
            vocabularies
        )

        relations.append(relation)

    return relations


# --------------------------------------------------
# Normalisation Qwen
# --------------------------------------------------

def normalize_qwen(data, mapping, vocabularies):

    objects = {
        obj["id"]: obj["label"]
        for obj in data["objects"]
    }

    relations = []

    for rank, relation in enumerate(data["relations"], start=1):

        subject_id = relation["subject"]
        object_id = relation["object"]

        if subject_id not in objects or object_id not in objects:
            raise ValueError(
                f"ID d'objet inconnu : "
                f"subject={subject_id}, object={object_id}"
            )

        metadata = {
            "subject_id": subject_id,
            "object_id": object_id,

            "score": None,
            "rank": rank,
            "subject_confidence": None,
            "predicate_confidence": None,
            "object_confidence": None
        }

        normalized = normalize_relation(
            objects[subject_id],
            relation["predicate"],
            objects[object_id],
            metadata,
            mapping,
            vocabularies
        )

        relations.append(normalized)

    return relations


# --------------------------------------------------
# Chargement de la configuration de normalisation
# --------------------------------------------------

def load_normalization_data(config):

    mapping_path = resolve_path(
        config["processing"]["label_mapping"]
    )

    mapping = load_json(mapping_path)
    vocabularies = load_vocabularies(config)

    return mapping, vocabularies


# --------------------------------------------------
# Normalisation de toutes les images
# --------------------------------------------------

def main():

    config = load_config()

    # Chemins récupérés depuis config.yaml
    reltr_dir = resolve_path(
        config["models"]["reltr"]["output_dir"]
    )

    qwen_dir = resolve_path(
        config["models"]["qwen"]["output_dir"]
    )

    output_dir = resolve_path(
        config["processing"]["normalization_output"]
    )

    overwrite = config["execution"]["overwrite_results"]

    # Chargement du mapping et des vocabulaires
    mapping, vocabularies = load_normalization_data(config)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Vérification des dossiers sources
    if not reltr_dir.exists():
        raise FileNotFoundError(f"Dossier RelTR introuvable : {reltr_dir}")

    if not qwen_dir.exists():
        raise FileNotFoundError(f"Dossier Qwen introuvable : {qwen_dir}")

    # Indexation des résultats
    reltr_files = {
        path.stem: path
        for path in reltr_dir.glob("*.json")
    }

    qwen_files = {
        path.stem: path
        for path in qwen_dir.glob("*.json")
    }

    common_images = sorted(
        set(reltr_files.keys()) & set(qwen_files.keys())
    )

    reltr_only = sorted(set(reltr_files) - set(qwen_files))
    qwen_only = sorted(set(qwen_files) - set(reltr_files))

    if not common_images:
        print("Aucune paire de résultats RelTR/Qwen trouvée.")
        return

    print(f"{len(common_images)} paire(s) de résultats trouvée(s).")
    print(f"Réécriture des résultats : {overwrite}\n")

    total_reltr = 0
    total_qwen = 0
    success_count = 0
    skipped_count = 0

    for image_name in common_images:

        output_path = output_dir / f"{image_name}.json"

        # Conserver les résultats existants si overwrite est désactivé
        if output_path.exists() and not overwrite:
            print(f"[IGNORÉ] Normalisation déjà présente : {image_name}")
            skipped_count += 1
            continue

        reltr_data = load_json(reltr_files[image_name])
        qwen_data = load_json(qwen_files[image_name])

        reltr_relations = normalize_reltr(
            reltr_data, mapping, vocabularies
        )

        qwen_relations = normalize_qwen(
            qwen_data, mapping, vocabularies
        )

        normalized_data = {
            "image": reltr_data.get(
                "image",
                qwen_data.get("image", image_name)
            ),
            "models": {
                "reltr": {
                    "relations": reltr_relations
                },
                "qwen": {
                    "relations": qwen_relations
                }
            }
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(
                normalized_data,
                f,
                indent=4,
                ensure_ascii=False
            )

        total_reltr += len(reltr_relations)
        total_qwen += len(qwen_relations)
        success_count += 1

        print(
            f"[OK] {image_name} : "
            f"RelTR {len(reltr_relations)} relations | "
            f"Qwen {len(qwen_relations)} relations"
        )

    print("\n========== BILAN ==========")
    print(f"Images normalisées : {success_count}")
    print(f"Images ignorées : {skipped_count}")
    print(f"Relations RelTR traitées : {total_reltr}")
    print(f"Relations Qwen traitées : {total_qwen}")
    print(f"Résultats enregistrés dans : {output_dir}")

    if reltr_only:
        print(f"\nImages RelTR sans résultat Qwen : {reltr_only}")

    if qwen_only:
        print(f"\nImages Qwen sans résultat RelTR : {qwen_only}")

if __name__ == "__main__":
    main()