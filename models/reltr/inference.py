
import argparse
import ast
import importlib.util
import json
import sys
from pathlib import Path

import torch
import torchvision.transforms as T
from PIL import Image


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RELTR_DIR = Path(__file__).resolve().parent / "reltr_source"

CHECKPOINT_PATH = RELTR_DIR / "ckpt" / "checkpoint0149.pth"
OUTPUT_DIR = PROJECT_ROOT / "results" / "reltr"

sys.path.insert(0, str(RELTR_DIR))

from models import build_model


# --------------------------------------------------
# 2. Load original RelTR configuration and labels
# --------------------------------------------------

def load_original_module():

    original_file = RELTR_DIR / "inference.py"

    spec = importlib.util.spec_from_file_location(
        "reltr_original_inference",
        original_file
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def load_class_names():

    original_file = RELTR_DIR / "inference.py"
    tree = ast.parse(original_file.read_text())

    labels = {}

    for node in ast.walk(tree):

        if isinstance(node, ast.Assign):

            for target in node.targets:

                if isinstance(target, ast.Name):
                    if target.id in ("CLASSES", "REL_CLASSES"):
                        labels[target.id] = ast.literal_eval(node.value)

    return labels["CLASSES"], labels["REL_CLASSES"]


# --------------------------------------------------
# 3. Image preprocessing
# --------------------------------------------------

def preprocess_image(image):

    transform = T.Compose([
        T.Resize(800),
        T.ToTensor(),
        T.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    return transform(image).unsqueeze(0)


# --------------------------------------------------
# 4. Bounding box conversion
# --------------------------------------------------

def rescale_boxes(boxes, image_size):

    img_w, img_h = image_size

    x_c, y_c, w, h = boxes.unbind(1)

    converted = torch.stack([
        x_c - 0.5 * w,
        y_c - 0.5 * h,
        x_c + 0.5 * w,
        y_c + 0.5 * h
    ], dim=1)

    scale = torch.tensor(
        [img_w, img_h, img_w, img_h],
        dtype=torch.float32,
        device=boxes.device
    )

    return converted * scale


# --------------------------------------------------
# 5. Model loading
# --------------------------------------------------

def load_model(device, checkpoint_path):

    print("Chargement de RelTR...")

    # Charger le module d'inférence original
    original = load_original_module()

    # Récupérer la configuration originale
    args = original.get_args_parser().parse_args([])

    # Construire le modèle
    model, criterion, postprocessors = build_model(args)

    # Charger le checkpoint
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model"])

    model.to(device)
    model.eval()

    return model

# --------------------------------------------------
# 6. Inference
# --------------------------------------------------

def predict(image_path, model, device):

    classes, rel_classes = load_class_names()

    image = Image.open(image_path).convert("RGB")

    original_size = image.size

    image_tensor = preprocess_image(image).to(device)

    with torch.inference_mode():

        outputs = model(image_tensor)

    # Probabilities
    rel_probs = outputs["rel_logits"].softmax(-1)[0]
    sub_probs = outputs["sub_logits"].softmax(-1)[0]
    obj_probs = outputs["obj_logits"].softmax(-1)[0]

    # Exclude no-object class when choosing foreground labels
    rel_foreground = rel_probs[:, :-1]
    sub_foreground = sub_probs[:, :-1]
    obj_foreground = obj_probs[:, :-1]

    rel_conf, rel_idx = rel_foreground.max(-1)
    sub_conf, sub_idx = sub_foreground.max(-1)
    obj_conf, obj_idx = obj_foreground.max(-1)

    # Probability of the no-object class
    rel_no_object = rel_probs[:, -1]
    sub_no_object = sub_probs[:, -1]
    obj_no_object = obj_probs[:, -1]

    # Bounding boxes
    sub_boxes = rescale_boxes(
        outputs["sub_boxes"][0],
        original_size
    )

    obj_boxes = rescale_boxes(
        outputs["obj_boxes"][0],
        original_size
    )

    # Global score
    scores = sub_conf * rel_conf * obj_conf

    # Sort all queries by global score
    sorted_indices = torch.argsort(scores, descending=True)

    predictions = []

    for rank, idx in enumerate(sorted_indices):

        i = idx.item()

        prediction = {
            "query_id": i,
            "rank": rank + 1,

            "subject": {
                "label": classes[sub_idx[i].item()],
                "confidence": sub_conf[i].item(),
                "no_object_confidence": sub_no_object[i].item(),
                "bbox": sub_boxes[i].tolist()
            },

            "predicate": {
                "label": rel_classes[rel_idx[i].item()],
                "confidence": rel_conf[i].item(),
                "no_object_confidence": rel_no_object[i].item()
            },

            "object": {
                "label": classes[obj_idx[i].item()],
                "confidence": obj_conf[i].item(),
                "no_object_confidence": obj_no_object[i].item(),
                "bbox": obj_boxes[i].tolist()
            },

            "score": scores[i].item(),

            "passes_original_threshold": (
                sub_conf[i].item() > 0.3
                and rel_conf[i].item() > 0.3
                and obj_conf[i].item() > 0.3
            ),
            
            "passes_no_object_check": (
                sub_conf[i].item() > sub_no_object[i].item()
                and rel_conf[i].item() > rel_no_object[i].item()
                and obj_conf[i].item() > obj_no_object[i].item()
            )
        }

        predictions.append(prediction)

    return {
        "image": Path(image_path).name,
        "model": "RelTR",
        "dataset": "Visual Genome",
        "image_size": {
            "width": original_size[0],
            "height": original_size[1]
        },
        "predictions": predictions
    }


# --------------------------------------------------
# 7. Main
# --------------------------------------------------


def main():

    parser = argparse.ArgumentParser(
        description="Inference du modèle RelTR pour la génération de Scene Graphs."
    )

    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Chemin vers une image unique."
    )

    parser.add_argument(
        "--images",
        nargs="+",
        type=Path,
        default=None,
        help="Liste des images à traiter."
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CHECKPOINT_PATH
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR
    )

    args = parser.parse_args()

    # Déterminer les images à traiter
    if args.images:
        image_paths = args.images
    elif args.image:
        image_paths = [args.image]
    else:
        parser.error("Indiquez --image ou --images.")

    # Initialiser le device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device utilisé : {device}")

    # Vérifier le checkpoint
    checkpoint_path = args.checkpoint.resolve()

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint introuvable : {checkpoint_path}"
        )

    # Charger le modèle une seule fois
    model = load_model(device, checkpoint_path)

    print("Modèle chargé.")

    # Préparer le dossier de sortie
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    success_count = 0
    error_count = 0

    # Traiter chaque image
    for image_path in image_paths:

        try:
            image_path = image_path.resolve()

            print(f"\nAnalyse de : {image_path.name}")

            result = predict(image_path, model, device)

            output_path = output_dir / f"{image_path.stem}.json"

            with open(output_path, "w", encoding="utf-8") as file:
                json.dump(
                    result,
                    file,
                    indent=4,
                    ensure_ascii=False
                )

            print(f"[OK] Résultat sauvegardé : {output_path}")
            print(f"Triplets générés : {len(result['predictions'])}")

            success_count += 1

        except Exception as error:
            print(f"[ERREUR] Échec sur {image_path.name} : {error}")
            error_count += 1

    # Bilan final
    print("\n" + "=" * 40)
    print("BILAN RELTR")
    print("=" * 40)
    print(f"Réussites : {success_count}")
    print(f"Erreurs   : {error_count}")

    if error_count > 0:
        raise SystemExit(1)

if __name__ == "__main__":
    main()