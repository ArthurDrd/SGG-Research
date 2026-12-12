
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "experiments" / "config.yaml"


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def resolve_path(path):
    return PROJECT_ROOT / path


def run_command(command, description, env=None):
    print(f"\n{'=' * 60}")
    print(description)
    print("=" * 60)

    subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=env,
        check=True
    )


# --------------------------------------------------
# 2. Dataset
# --------------------------------------------------

def get_annotated_images(config):
    images_dir = resolve_path(config["dataset"]["images_dir"])
    annotations_dir = resolve_path(config["dataset"]["annotations_dir"])

    supported_formats = {".jpg", ".jpeg", ".png"}

    images = sorted(
        path for path in images_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in supported_formats
    )

    return [
        image for image in images
        if (annotations_dir / f"{image.stem}.json").exists()
    ]


# --------------------------------------------------
# 3. Vérification de la configuration
# --------------------------------------------------

def validate_config(config):

    print("\nVérification de la configuration...")

    required_paths = [
        config["dataset"]["images_dir"],
        config["dataset"]["annotations_dir"],
        config["dataset"]["objects_vocabulary"],
        config["dataset"]["predicates_vocabulary"],
        config["processing"]["label_mapping"],
    ]

    for relative_path in required_paths:
        path = resolve_path(relative_path)

        if not path.exists():
            raise FileNotFoundError(f"Chemin introuvable : {path}")

    for model_name in ("reltr", "qwen"):
        model_config = config["models"][model_name]

        if not model_config["enabled"]:
            continue

        script = resolve_path(model_config["inference_script"])
        python = resolve_path(model_config["python_executable"])

        if not script.exists():
            raise FileNotFoundError(f"Script introuvable : {script}")

        if not python.exists():
            raise FileNotFoundError(f"Python introuvable : {python}")

        if model_name == "reltr":
            checkpoint = resolve_path(model_config["checkpoint"])

            if not checkpoint.exists():
                raise FileNotFoundError(
                    f"Checkpoint RelTR introuvable : {checkpoint}"
                )

    print("[OK] Configuration valide.")


# --------------------------------------------------
# 4. Inférence RelTR
# --------------------------------------------------


def run_reltr(config, images, overwrite):

    model_config = config["models"]["reltr"]

    if not model_config["enabled"] or not config["execution"]["run_reltr"]:
        print("[IGNORÉ] RelTR désactivé.")
        return

    python = resolve_path(model_config["python_executable"])
    script = resolve_path(model_config["inference_script"])
    checkpoint = resolve_path(model_config["checkpoint"])
    output_dir = resolve_path(model_config["output_dir"])

    # Identifier les images qui doivent être traitées
    pending_images = []

    for image in images:

        output_path = output_dir / f"{image.stem}.json"

        if output_path.exists() and not overwrite:
            print(f"[IGNORÉ] RelTR : {image.name}")
        else:
            pending_images.append(image)

    if not pending_images:
        print("[OK] Tous les résultats RelTR existent déjà.")
        return

    print(f"\nRelTR : {len(pending_images)} image(s) à traiter.")

    # Construire une seule commande avec toutes les images
    command = [
        str(python),
        str(script),
        "--images",
        *[str(image.resolve()) for image in pending_images],
        "--checkpoint",
        str(checkpoint),
        "--output-dir",
        str(output_dir)
    ]

    run_command(command, "RelTR : traitement multi-images")

# --------------------------------------------------
# 5. Inférence Qwen
# --------------------------------------------------


def run_qwen(config, images, overwrite):

    model_config = config["models"]["qwen"]

    if not model_config["enabled"] or not config["execution"]["run_qwen"]:
        print("\n[IGNORÉ] Inférence Qwen désactivée.")
        return

    python = resolve_path(model_config["python_executable"])
    script = resolve_path(model_config["inference_script"])

    model_name = model_config["model_name"]

    output_dir = resolve_path(model_config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Identifier les images qui doivent être traitées
    pending_images = []

    for image in images:

        output_path = output_dir / f"{image.stem}.json"

        if output_path.exists() and not overwrite:
            print(f"[IGNORÉ] Qwen : {image.name}")
        else:
            pending_images.append(image)

    if not pending_images:
        print("\n[OK] Tous les résultats Qwen existent déjà.")
        return

    print(f"\nQwen : {len(pending_images)} image(s) à traiter.")

    # Préparer l'environnement
    env = os.environ.copy()
    env["SGG_OVERWRITE_RESULTS"] = str(overwrite).lower()

    # Construire une seule commande avec toutes les images
    command = [
        str(python),
        str(script),
        "--model-name",
        model_name,
        "--output-dir",
        str(output_dir),
        "--images",
        *[str(image.resolve()) for image in pending_images]
    ]

    run_command(
        command,
        "Qwen : traitement multi-images",
        env=env
    )

# --------------------------------------------------
# 6. Traitement et évaluation
# --------------------------------------------------

def run_processing_step(config, enabled, script, description):

    if not enabled:
        print(f"\n[IGNORÉ] {description} désactivé.")
        return

    run_command(
        [sys.executable, str(resolve_path(script))],
        description
    )


# --------------------------------------------------
# 7. Pipeline principal
# --------------------------------------------------

def main():

    print("\n========================================")
    print("       SCENE GRAPH GENERATION")
    print("========================================")

    config = load_config()
    validate_config(config)

    overwrite = config["execution"]["overwrite_results"]

    images = get_annotated_images(config)

    if not images:
        print("\nAucune image avec annotation correspondante.")
        return

    print(f"\nDataset : {len(images)} image(s) annotée(s).")
    print(f"Réécriture des résultats : {overwrite}")

    # Inférence
    run_reltr(config, images, overwrite)
    run_qwen(config, images, overwrite)

    # Normalisation
    run_processing_step(
        config,
        config["execution"]["run_normalization"],
        "processing/normalization.py",
        "Normalisation des résultats"
    )

    # Matching
    run_processing_step(
        config,
        config["execution"]["run_matching"],
        "evaluation/matching.py",
        "Matching avec le Ground Truth"
    )

    # Métriques
    run_processing_step(
        config,
        config["execution"]["run_metrics"],
        "evaluation/metrics.py",
        "Calcul des métriques"
    )

    # Comparaison globale
    run_processing_step(
        config,
        config["execution"]["run_comparison"],
        "evaluation/comparison.py",
        "Comparaison globale des modèles"
    )

    # Visualisation
    run_processing_step(
        config,
        config["execution"]["run_visualization"],
        "evaluation/visualization.py",
        "Génération des graphiques"
    )

    print("\n========================================")
    print("       PIPELINE TERMINÉ")
    print("========================================")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        print(f"\n[ERREUR] Une étape du pipeline a échoué.")
        print(f"Code de retour : {error.returncode}")
        sys.exit(error.returncode)
    except Exception as error:
        print(f"\n[ERREUR] {error}")
        sys.exit(1)