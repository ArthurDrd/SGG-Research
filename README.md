# Scene Graph Generation on Paintings

Comparaison de modèles de génération de graphes de scènes (*Scene Graph Generation*, SGG) à partir d'images de peintures.

## 1. Présentation du projet

Ce projet vise à étudier dans quelle mesure les modèles multimodaux de type Vision-Language Model (VLM) peuvent générer des Scene Graphs cohérents à partir d'images de peintures, comparativement aux modèles spécialisés en Scene Graph Generation.

La problématique étudiée est la suivante :

> Dans quelle mesure les modèles multimodaux (VLM) peuvent-ils générer des Scene Graphs cohérents à partir d'images de peintures, comparativement aux modèles spécialisés en Scene Graph Generation ?

Deux approches sont comparées :

- **RelTR** : modèle spécialisé dans la génération de Scene Graphs, pré-entraîné sur Visual Genome.
- **Qwen2.5-VL-3B-Instruct** : modèle multimodal capable d'analyser des images et de générer des descriptions structurées.

L'objectif est d'évaluer leur capacité à identifier les objets représentés dans une peinture et à décrire les relations entre ces objets.

## 2. Modèles étudiés

### RelTR

Dépôt original : https://github.com/yrcong/RelTR

RelTR est un modèle spécialisé dans la génération de graphes de scènes. Il prédit directement des triplets composés de :

- Un sujet (*subject*).
- Un prédicat (*predicate*).
- Un objet (*object*).

Chaque prédiction possède un score de confiance global calculé à partir des confiances du sujet, du prédicat et de l'objet :

```python
score = subject_confidence * predicate_confidence * object_confidence
```

Les prédictions sont classées par score global décroissant.

### Qwen2.5-VL-3B-Instruct

Modèle : https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct

Qwen est un modèle multimodal capable de comprendre une image et de produire une représentation structurée sous forme de JSON.

Un prompt lui demande d'identifier les objets visibles et les relations entre ces objets, en respectant un format défini.

Les prédictions sont évaluées dans leur ordre de génération. Contrairement à RelTR, aucun score de confiance individuel n'est disponible dans la sortie structurée utilisée par le projet.

## 3. Architecture du projet

```text
SGG-Research/
│
├── .venv-project/
│
├── data/
│   ├── images/
│   ├── annotations/
│   ├── objects_vocabulary.json
│   └── predicates_vocabulary.json
│
├── models/
│   ├── reltr/
│   │   ├── .venv-reltr/
│   │   ├── reltr_source/
│   │   ├── requirements.txt
│   │   └── inference.py
│   │
│   └── qwen/
│       ├── .venv-qwen/
│       ├── requirements.txt
│       └── inference.py
│
├── processing/
│   ├── normalization.py
│   └── label_mapping.json
│
├── evaluation/
│   ├── matching.py
│   ├── metrics.py
│   ├── comparison.py
│   └── visualization.py
│
├── results/
│   ├── reltr/
│   ├── qwen/
│   ├── normalized/
│   ├── matched/
│   ├── metrics/
│   └── comparison/
│       └── plots/
│
├── experiments/
│   └── config.yaml
│
├── annotation_guidelines.md
├── main.py
├── requirements.txt
└── README.md
```

### Description des principaux dossiers

| Dossier | Rôle |
|---|---|
| `data/images/` | Images de peintures à analyser |
| `data/annotations/` | Annotations Ground Truth |
| `models/reltr/` | Code et environnement de RelTR |
| `models/qwen/` | Inférence et environnement de Qwen |
| `processing/` | Normalisation des labels et des relations |
| `evaluation/` | Matching, métriques, comparaison et visualisation |
| `results/` | Résultats intermédiaires et finaux |
| `experiments/` | Configuration des expériences |

## 4. Environnements et dépendances

Le projet utilise trois environnements Python indépendants afin de préserver la compatibilité des dépendances des différents modèles.

| Environnement | Python | Utilisation |
|---|---|---|
| `.venv-project` | 3.14.4 | Pipeline principale, traitement, évaluation et graphiques |
| `.venv-reltr` | 3.10.18 | Inférence RelTR |
| `.venv-qwen` | 3.14.4 | Inférence Qwen |

Les dépendances sont séparées dans trois fichiers :

- `requirements.txt` : environnement principal.
- `models/reltr/requirements.txt` : environnement RelTR.
- `models/qwen/requirements.txt` : environnement Qwen.

Cette séparation est volontaire. Les versions de PyTorch, TorchVision et CUDA diffèrent entre les deux environnements de modèles.

### Prérequis

- Linux ou WSL Ubuntu.
- Python et pyenv pour gérer les versions utilisées par le projet.
- Git avec prise en charge des sous-modules.
- Un GPU NVIDIA compatible CUDA est recommandé pour l'inférence.
- Une connexion Internet est nécessaire pour récupérer le checkpoint RelTR et télécharger Qwen.

### Installation complète depuis un nouveau clone

Les étapes suivantes décrivent la procédure d'installation du projet sur une nouvelle machine.

#### 1. Cloner le dépôt

Récupérer le dépôt GitHub ainsi que son sous-module RelTR :

```bash
git clone --recurse-submodules https://github.com/ArthurDrd/SGG-Research.git
cd SGG-Research
```

Vérifier que le sous-module a bien été récupéré :

```bash
git submodule status
```

#### 2. Vérifier les versions de Python

Le projet utilise Python 3.14.4 pour l'environnement principal et Qwen, ainsi que Python 3.10.18 pour RelTR.

Vérifier les versions disponibles :

```bash
pyenv versions
```

Si nécessaire, installer les versions manquantes :

```bash
pyenv install 3.14.4
pyenv install 3.10.18
```

#### 3. Installer l'environnement principal

Depuis la racine du projet :

```bash
pyenv local 3.14.4

python -m venv .venv-project
source .venv-project/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

#### 4. Installer l'environnement RelTR

```bash
cd models/reltr

pyenv local 3.10.18

python -m venv .venv-reltr
source .venv-reltr/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

#### 5. Installer l'environnement Qwen

Revenir à la racine du projet, puis accéder au dossier Qwen :

```bash
cd ../../models/qwen

pyenv local 3.14.4

python -m venv .venv-qwen
source .venv-qwen/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Les trois environnements doivent être créés séparément. La pipeline utilise automatiquement l'interpréteur Python indiqué dans `experiments/config.yaml` pour chaque modèle.

#### 6. Récupérer les poids de RelTR

RelTR utilise un checkpoint pré-entraîné sur le dataset Visual Genome.

Le checkpoint officiel est disponible sur Google Drive :

https://drive.google.com/file/d/1id6oD_iwiNDD6HyCn2ORgRTIKkPD3tUD/view

Depuis la racine du projet, créer le dossier de destination si nécessaire :

```bash
cd ../..
mkdir -p models/reltr/reltr_source/ckpt
```

Placer le fichier téléchargé à l'emplacement suivant :

```text
models/reltr/reltr_source/ckpt/checkpoint0149.pth
```

Le script `models/reltr/inference.py` utilise cet emplacement par défaut et vérifie que le fichier existe avant de charger le modèle.

Il est également possible de spécifier un autre emplacement avec l'argument `--checkpoint`.

#### 7. Préparer le dataset

Placer les images dans :

```text
data/images/
```

Placer les annotations JSON correspondantes dans :

```text
data/annotations/
```

Chaque image doit posséder une annotation portant le même nom, sans son extension.

Vérifier également la présence des fichiers de vocabulaire :

```text
data/objects_vocabulary.json
data/predicates_vocabulary.json
```

Le format des annotations est détaillé dans la section 6.

#### 8. Vérifier l'installation

Depuis la racine du projet, vérifier que les trois environnements fonctionnent :

```bash
# Environnement principal
source .venv-project/bin/activate
python -c "import matplotlib, yaml; print('Environnement principal OK')"

# Environnement RelTR
source models/reltr/.venv-reltr/bin/activate
python -c "import torch; print('RelTR OK')"

# Environnement Qwen
source models/qwen/.venv-qwen/bin/activate
python -c "import torch, transformers; print('Qwen OK')"
```

#### 9. Lancer la pipeline

Depuis la racine du projet, activer l'environnement principal :

```bash
source .venv-project/bin/activate
```

Lancer ensuite l'expérience :

```bash
python main.py
```

Lors du premier chargement, Qwen2.5-VL-3B-Instruct est automatiquement téléchargé depuis Hugging Face et conservé dans le cache local.

Les résultats sont générés dans les différents sous-dossiers de `results/`.

### Remarques sur l'installation

- Les environnements virtuels ne sont pas versionnés dans Git.
- Le checkpoint RelTR doit être téléchargé manuellement.
- Les poids de Qwen sont récupérés automatiquement lors du premier chargement.
- Les deux modèles doivent être exécutés dans leurs environnements Python respectifs.
- RelTR est pré-entraîné sur Visual Genome. Aucun réentraînement sur le dataset de peintures n'est effectué dans cette expérience.
- Les images, annotations et résultats générés ne sont pas inclus dans le dépôt Git.

## 5. Installation des modèles et récupération des poids

Les poids des modèles ne sont pas inclus dans le dépôt GitHub. Ils doivent être récupérés séparément avant de lancer les inférences.

### RelTR

RelTR utilise un checkpoint pré-entraîné sur le dataset Visual Genome.

Le checkpoint officiel est disponible sur Google Drive :

[Télécharger le checkpoint RelTR – checkpoint0149.pth](https://drive.google.com/file/d/1id6oD_iwiNDD6HyCn2ORgRTIKkPD3tUD/view)

Le fichier doit être placé à cet emplacement :

```text
models/reltr/reltr_source/ckpt/checkpoint0149.pth
```

Le script `models/reltr/inference.py` utilise cet emplacement par défaut et vérifie que le fichier existe avant de charger le modèle.

Il est également possible de spécifier un autre emplacement avec l'argument `--checkpoint`.

### Qwen2.5-VL-3B-Instruct

Qwen est chargé directement depuis Hugging Face grâce à la bibliothèque Transformers.

Le modèle utilisé par défaut est :

```text
Qwen/Qwen2.5-VL-3B-Instruct
```

Aucun téléchargement manuel des poids n'est nécessaire.

Lors du premier lancement de l'inférence, les poids du modèle et les fichiers du processeur sont automatiquement téléchargés depuis Hugging Face et conservés dans le cache local.

Une connexion Internet est donc nécessaire lors de ce premier chargement.

Le nom du modèle peut être modifié avec l'argument `--model-name`.

### Remarques

- Les checkpoints et les poids des modèles ne sont pas versionnés dans Git afin d'éviter d'alourdir le dépôt.
- Le checkpoint RelTR doit être téléchargé manuellement.
- Les poids de Qwen sont récupérés automatiquement lors du premier chargement.
- Les deux modèles doivent être exécutés dans leurs environnements Python respectifs.
- RelTR est pré-entraîné sur Visual Genome. Aucun réentraînement sur le dataset de peintures n'est effectué dans cette expérience.

## 6. Dataset et annotations

Les images sont placées dans :

```text
data/images/
```

Les annotations correspondantes sont placées dans :

```text
data/annotations/
```

Chaque image doit posséder un fichier JSON d'annotation portant le même nom, sans son extension.

Exemple :

```text
data/
├── images/
│   └── painting_001.jpeg
│
└── annotations/
    └── painting_001.json
```

### Format des annotations

Les annotations utilisent une représentation composée d'objets identifiés par des IDs et de relations entre ces objets.

Exemple simplifié :

```json
{
    "objects": [
        {
            "id": 1,
            "label": "person"
        },
        {
            "id": 2,
            "label": "jar"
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
```

Les relations sont représentées sous forme de triplets :

`(subject, predicate, object)`

Les annotations constituent la Ground Truth utilisée pour évaluer les prédictions des modèles. Elles ne servent pas à entraîner les modèles dans cette expérience.

### Vocabulaires

Deux fichiers définissent les labels de référence :

- `objects_vocabulary.json` : vocabulaire des objets.
- `predicates_vocabulary.json` : vocabulaire des prédicats.

Ils permettent notamment de contrôler si les labels produits par les modèles appartiennent aux catégories retenues pour l'expérience.

## 7. Configuration des expériences

Le fichier `experiments/config.yaml` centralise les paramètres de la pipeline.

Il définit notamment :

- Les chemins des images et annotations.
- Les chemins des modèles et checkpoints.
- Les répertoires de sortie.
- Les paramètres d'évaluation.
- Les étapes à exécuter.
- Le comportement de réécriture des résultats.

### Paramètres d'évaluation

```yaml
evaluation:
  matching_output: "results/matched"
  metrics_output: "results/metrics"
  comparison_output: "results/comparison"

  k_values: [1, 5, 10, 20, 50, 100]

  strict_matching: true
  use_bounding_boxes: false
```

Le projet utilise une évaluation fondée sur les triplets, sans comparaison des bounding boxes.

Le paramètre `strict_matching` contrôle le mode de comparaison des labels lors du matching.

### Paramètres d'exécution

```yaml
execution:
  run_reltr: true
  run_qwen: true
  run_normalization: true
  run_matching: true
  run_metrics: true
  run_comparison: true
  run_visualization: true
  overwrite_results: false
```

Chaque étape peut être activée ou désactivée indépendamment.

Lorsque `overwrite_results` est désactivé, les résultats déjà présents sont conservés lorsque les scripts concernés disposent d'une logique de réutilisation des fichiers existants.

Pour recalculer les résultats, il est possible d'activer temporairement cette option.

## 8. Fonctionnement de la pipeline

L'ensemble des étapes est orchestré par `main.py`.

Pour lancer l'expérience depuis la racine du projet :

```bash
source .venv-project/bin/activate
python main.py
```

La pipeline suit sept étapes.

### Étape 1 — Inférence RelTR

Script : `models/reltr/inference.py`

Le modèle analyse chaque image et génère une liste de triplets classés par score de confiance décroissant.

Les résultats sont enregistrés dans :

```text
results/reltr/
```

### Étape 2 — Inférence Qwen

Script : `models/qwen/inference.py`

Qwen analyse chaque image à partir d'un prompt et génère un Scene Graph au format JSON.

Les résultats sont enregistrés dans :

```text
results/qwen/
```

### Étape 3 — Normalisation

Script : `processing/normalization.py`

Cette étape transforme les sorties des deux modèles vers une représentation commune.

Elle permet notamment de :

- Uniformiser les labels à l'aide de `label_mapping.json`.
- Conserver les labels originaux.
- Vérifier l'appartenance aux vocabulaires.
- Préserver les métadonnées des prédictions.
- Conserver l'ordre de classement des relations.

Les résultats sont enregistrés dans :

```text
results/normalized/
```

### Étape 4 — Matching avec la Ground Truth

Script : `evaluation/matching.py`

Chaque triplet prédit est comparé aux triplets annotés manuellement.

Trois statuts sont attribués :

- `correct` : triplet présent dans la Ground Truth et rencontré pour la première fois.
- `duplicate` : triplet correct déjà prédit précédemment.
- `incorrect` : triplet absent de la Ground Truth.

Les triplets annotés qui n'ont pas été retrouvés sont également identifiés.

Les résultats sont enregistrés dans :

```text
results/matched/
```

### Étape 5 — Calcul des métriques

Script : `evaluation/metrics.py`

Les métriques sont calculées individuellement pour chaque image et chaque modèle.

Les valeurs de K utilisées sont :

`[1, 5, 10, 20, 50, 100]`

Les résultats sont enregistrés dans :

```text
results/metrics/
```

### Étape 6 — Comparaison globale

Script : `evaluation/comparison.py`

Les métriques individuelles sont agrégées pour obtenir une comparaison globale des modèles.

Deux méthodes d'agrégation sont utilisées :

- Macro : moyenne des métriques calculées individuellement sur chaque image.
- Micro : agrégation des compteurs avant le calcul des métriques globales.

Les rappels par prédicat sont également agrégés sur l'ensemble du dataset.

Le résultat final est enregistré dans :

```text
results/comparison/comparison.json
```

### Étape 7 — Visualisation

Script : `evaluation/visualization.py`

Les résultats globaux sont représentés sous forme de graphiques comparatifs.

Quatre graphiques sont générés :

- `recall_at_k.png`
- `mean_recall_at_k.png`
- `hallucination_rate.png`
- `redundancy_rate.png`

Ils sont enregistrés dans :

```text
results/comparison/plots/
```

Les graphiques représentent les moyennes macro des métriques.

## 9. Métriques d'évaluation

L'évaluation repose sur une comparaison des triplets prédits avec les triplets annotés manuellement.

### Recall@K

Mesure la proportion de triplets Ground Truth retrouvés parmi les K premières prédictions.

\[
Recall@K =
\frac{\text{Triplets GT retrouvés dans les K premières prédictions}}
{\text{Nombre total de triplets GT}}
\]

Un triplet Ground Truth ne peut être comptabilisé qu'une seule fois.

### Mean Recall@K

Le Mean Recall mesure le rappel moyen par prédicat.

Il permet de limiter l'influence des prédicats fréquents et de mieux observer les performances sur les relations moins représentées.

\[
MeanRecall@K =
\frac{1}{|P|}
\sum_{p \in P} Recall_p@K
\]

où \(P\) représente l'ensemble des prédicats présents dans la Ground Truth.

Un prédicat absent des prédictions obtient un rappel nul.

### Hallucination Rate

Mesure la proportion de prédictions incorrectes parmi les K prédictions effectivement évaluées.

\[
HallucinationRate@K =
\frac{\text{Nombre de prédictions incorrectes}}
{\text{Nombre de prédictions évaluées}}
\]

Les doublons sont comptabilisés séparément et ne sont donc pas inclus dans le numérateur.

### Redundancy Rate

Mesure la proportion de prédictions qui répètent un triplet déjà correctement prédit.

\[
RedundancyRate@K =
\frac{\text{Nombre de prédictions dupliquées}}
{\text{Nombre de prédictions évaluées}}
\]

Cette métrique permet d'étudier la capacité des modèles à éviter les répétitions.

## 10. Précautions méthodologiques

Les deux modèles ne disposent pas du même mécanisme de classement :

| Modèle | Ordre des prédictions |
|---|---|
| RelTR | Score global de confiance décroissant |
| Qwen | Ordre de génération |

Les métriques @K utilisent directement cet ordre. Les résultats doivent donc être interprétés en tenant compte de cette différence.

Par ailleurs :

- Toutes les requêtes RelTR sont conservées, y compris celles qui échouent aux contrôles de confiance ou de classe `no-object`.
- Les doublons de triplets Ground Truth sont dédupliqués lors de l'extraction des annotations.
- Les bounding boxes ne sont pas utilisées dans le matching.
- Les taux d'hallucination et de redondance excluent les doublons du calcul des hallucinations.
- Les moyennes macro et micro décrivent deux aspects différents des performances.

Ces choix doivent être conservés et explicités lors de l'analyse expérimentale.

## 11. État actuel du projet

La structure de la pipeline est implémentée et son fonctionnement technique a été vérifié sur une première image annotée.

Les étapes suivantes sont opérationnelles :

- Inférence RelTR.
- Inférence Qwen.
- Normalisation des sorties.
- Matching avec la Ground Truth.
- Calcul des métriques.
- Comparaison macro et micro.
- Génération des graphiques.

Le dataset complet, composé d'environ 30 à 50 peintures annotées manuellement, reste à intégrer.

Les résultats obtenus avec une seule image servent uniquement à vérifier le fonctionnement de la pipeline. Ils ne permettent pas de tirer de conclusions générales sur les performances des modèles.

## 12. Perspectives

Une fois le dataset complet disponible, les prochaines étapes seront :

1. Exécuter les deux modèles sur l'ensemble des peintures.
2. Vérifier la cohérence et la qualité des annotations.
3. Analyser les métriques globales et par prédicat.
4. Étudier les différences entre les approches spécialisées et multimodales.
5. Examiner qualitativement les erreurs, hallucinations et relations manquantes.
6. Discuter les limites des modèles et les biais éventuels liés à leur classement des prédictions.

L'objectif final est de déterminer dans quelle mesure les modèles multimodaux peuvent constituer une alternative pertinente aux modèles spécialisés pour la génération de Scene Graphs à partir d'images de peintures.