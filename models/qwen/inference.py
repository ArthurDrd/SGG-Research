
import torch
import json
import re
import os
import argparse

from pathlib import Path
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor
)
from qwen_vl_utils import process_vision_info

# -----------------------------
# Configuration
# -----------------------------

# -----------------------------
# Configuration
# -----------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

IMAGES_DIR = PROJECT_ROOT / "data" / "images"
ANNOTATIONS_DIR = PROJECT_ROOT / "data" / "annotations"
OUTPUT_DIR = PROJECT_ROOT / "results" / "qwen"

SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png"}

MAX_NEW_TOKENS = 512

OVERWRITE_RESULTS = (
    os.getenv("SGG_OVERWRITE_RESULTS", "false").lower() == "true"
)

# -----------------------------
# Arguments de la ligne de commande
# -----------------------------

def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Inference du modèle Qwen pour la génération de Scene Graphs."
    )

    parser.add_argument(
        "--model-name",
        default=MODEL_ID
    )

    parser.add_argument(
        "--images-dir",
        type=Path,
        default=IMAGES_DIR
    )

    parser.add_argument(
        "--annotations-dir",
        type=Path,
        default=ANNOTATIONS_DIR
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR
    )

    parser.add_argument(
        "--images",
        nargs="+",
        type=Path,
        default=None,
        help="Liste explicite des images à traiter."
    )

    return parser.parse_args()

# -----------------------------
# Chargement du modèle
# -----------------------------

def load_model(model_name):

    print("Chargement du modèle Qwen...\n")

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype="auto",
        device_map="auto"
    )

    processor = AutoProcessor.from_pretrained(model_name)

    print("Modèle chargé !\n")

    return model, processor


# -----------------------------
# Génération du Scene Graph
# -----------------------------

def generate_scene_graph(model, processor, image_path):

    prompt = """
    Analyze this painting and generate a Scene Graph.

    Identify all visible and relevant objects and their
    relationships.

    Rules:
    - Describe only objects that are visibly present.
    - Do not invent objects or relationships.
    - Include relevant secondary objects and accessories.
    - Assign a unique integer ID to each object.
    - Each relation must reference existing object IDs.
    - Use concise and generic object labels.
    - Use concise predicates.
    - Return only valid JSON, without Markdown or explanations.

    Use exactly this structure:

    {
        "objects": [
            {
                "id": 1,
                "label": "person"
            }
        ],
        "relations": [
            {
                "subject": 1,
                "predicate": "holding",
                "object": 2
            }
        ]
    }
    """

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": str(image_path)
                },
                {
                    "type": "text",
                    "text": prompt
                }
            ]
        }
    ]

    # Préparation de l'image et du prompt
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt"
    )

    inputs = inputs.to(model.device)

    # Génération
    generated_ids = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS
    )

    # Retirer les tokens du prompt
    generated_ids_trimmed = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(
            inputs.input_ids,
            generated_ids
        )
    ]

    output = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )

    return output[0]


# -----------------------------
# Nettoyage et validation JSON
# -----------------------------

def parse_scene_graph(raw_output):

    # Retirer les éventuelles balises Markdown
    cleaned_output = re.sub(
        r"^\s*```(?:json)?\s*|\s*```\s*$",
        "",
        raw_output.strip(),
        flags=re.IGNORECASE
    )

    scene_graph = json.loads(cleaned_output)

    # Vérification de la structure
    if not isinstance(scene_graph, dict):
        raise ValueError("Le Scene Graph doit être un objet JSON.")

    if not isinstance(scene_graph.get("objects"), list):
        raise ValueError("Champ 'objects' invalide.")

    if not isinstance(scene_graph.get("relations"), list):
        raise ValueError("Champ 'relations' invalide.")

    object_ids = {
        obj["id"]
        for obj in scene_graph["objects"]
    }

    # Vérification des objets
    if len(object_ids) != len(scene_graph["objects"]):
        raise ValueError("Identifiants d'objets dupliqués.")

    for obj in scene_graph["objects"]:
        if not isinstance(obj.get("label"), str):
            raise ValueError("Label d'objet invalide.")

    # Vérification des relations
    for relation in scene_graph["relations"]:

        if relation.get("subject") not in object_ids:
            raise ValueError("Sujet de relation inexistant.")

        if relation.get("object") not in object_ids:
            raise ValueError("Objet de relation inexistant.")

        if not isinstance(relation.get("predicate"), str):
            raise ValueError("Prédicat invalide.")

    return scene_graph


# -----------------------------
# Recherche des images annotées
# -----------------------------

def get_annotated_images(images_dir, annotations_dir):

    images = sorted(
        path for path in images_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_FORMATS
    )

    valid_images = []

    for image_path in images:

        annotation_path = annotations_dir / f"{image_path.stem}.json"

        if annotation_path.exists():
            valid_images.append(image_path)
        else:
            print(f"[IGNORÉ] Annotation absente : {image_path.name}")

    return valid_images

# -----------------------------
# Traitement d'une image
# -----------------------------

def process_image(model, processor, image_path, output_dir):

    print(f"\nAnalyse de : {image_path.name}")

    raw_result = generate_scene_graph(
        model,
        processor,
        image_path
    )

    scene_graph = parse_scene_graph(raw_result)

    output_path = output_dir / f"{image_path.stem}.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            scene_graph,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"[OK] Résultat sauvegardé : {output_path.name}")

    return True


# -----------------------------
# Exécution globale
# -----------------------------

if __name__ == "__main__":

    args = parse_arguments()

    model_name = args.model_name
    images_dir = args.images_dir.resolve()
    annotations_dir = args.annotations_dir.resolve()
    output_dir = args.output_dir.resolve()

    output_dir.mkdir(parents=True, exist_ok=True)

    if args.images:
        images = [image.resolve() for image in args.images]
    else:
        images = get_annotated_images(
            images_dir,
            annotations_dir
        )

    if not images:
        print("Aucune image avec annotation correspondante.")
        raise SystemExit(0)

    print(f"{len(images)} image(s) à traiter.\n")

    model, processor = load_model(model_name)

    success_count = 0
    error_count = 0
    skipped_count = 0

    for image_path in images:

        output_path = output_dir / f"{image_path.stem}.json"

        if output_path.exists() and not OVERWRITE_RESULTS:
            print(f"[IGNORÉ] Résultat déjà présent : {output_path.name}")
            skipped_count += 1
            continue

        try:
            process_image(
                model,
                processor,
                image_path,
                output_dir
            )

            success_count += 1

        except Exception as error:
            print(f"[ERREUR] {image_path.name} : {error}")
            error_count += 1

    print("\n========== BILAN ==========")
    print(f"Réussites : {success_count}")
    print(f"Erreurs   : {error_count}")
    print(f"Ignorées  : {skipped_count}")
    print("===========================")
    if error_count > 0:
        raise SystemExit(1)