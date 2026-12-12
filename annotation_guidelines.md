# Annotation Guidelines — Scene Graph Generation on Paintings

## 1. Objectif

Ce document définit les conventions utilisées pour annoter manuellement les peintures du dataset destiné à l'évaluation de modèles de Scene Graph Generation (SGG).

Chaque annotation doit représenter les objets visibles dans l'image et les relations sémantiquement pertinentes entre ces objets.

Les annotations constituent le Ground Truth utilisé pour comparer les prédictions des modèles.

## 2. Annotation des objets

### 2.1. Exhaustivité

Annoter tous les objets identifiables et pertinents présents dans la peinture.

Cela comprend :
- Les personnages humains et animaux.
- Les objets manipulés par les personnages.
- Les vêtements et accessoires.
- Les éléments du mobilier.
- Les éléments importants du décor.

Il n'est pas nécessaire d'annoter chaque détail insignifiant du tableau, chaque motif ou chaque élément difficilement identifiable.

### 2.2. Identification

- Chaque instance possède un identifiant unique dans l'image.
- Deux objets distincts possèdent deux identifiants différents, même s'ils appartiennent à la même catégorie.
- Un objet partiellement visible peut être annoté s'il reste identifiable.
- Ne pas inventer d'objet lorsque son identification est incertaine.

### 2.3. Nommage

Utiliser des labels simples, génériques et cohérents.

Exemples :
- `person`
- `horse`
- `dog`
- `jar`
- `glass`
- `table`
- `hat`
- `pipe`
- `cloth`

Privilégier une catégorie générique plutôt qu'une description trop spécifique.

Exemple : utiliser `person` plutôt que `man` ou `woman`, sauf si une distinction de genre est explicitement intégrée au vocabulaire.

## 3. Annotation des relations

Chaque relation est représentée sous la forme :

Subject — Predicate — Object

Exemple :

`person — holding — jar`

### 3.1. Relations à annoter

Annoter les interactions physiques, les relations fonctionnelles et les relations spatiales pertinentes.

Exemples :
- Un personnage tient un objet.
- Un personnage porte un vêtement.
- Un objet repose sur une table.
- Un personnage se trouve derrière un autre personnage.

### 3.2. Direction des relations

Les relations sont orientées.

Exemple :

`person — holding — jar`

ne signifie pas la même chose que :

`jar — holding — person`

Le sujet représente l'entité qui réalise ou caractérise la relation, et l'objet représente l'entité concernée.

### 3.3. Incertitude

- Annoter uniquement les relations suffisamment visibles ou déductibles de manière directe.
- Ne pas déduire une action uniquement à partir du contexte historique ou du titre de l'œuvre.
- En cas d'ambiguïté, ne pas annoter la relation.

## 4. Cohérence du vocabulaire

Utiliser un vocabulaire contrôlé commun à toutes les images.

Les synonymes doivent être harmonisés avant l'évaluation.

Exemples :
- `man`, `woman`, `boy` → `person`
- `jug`, `jar` → catégorie retenue selon la taxonomie définie
- `spectacles`, `glasses` → catégorie retenue selon la taxonomie définie

Ne pas modifier les annotations en fonction des prédictions des modèles.

## 5. Format des annotations

Chaque image possède un fichier JSON indépendant contenant :
- Les informations sur l'œuvre.
- La liste des objets.
- La liste des relations.

Les identifiants des objets sont uniques au sein d'une image.

Toutes les relations doivent référencer des identifiants d'objets existants.

## 6. Principes méthodologiques

- Appliquer les mêmes règles à toutes les peintures.
- Annoter indépendamment des prédictions des modèles.
- Conserver les annotations originales.
- Vérifier les références des relations.
- Ne pas considérer une relation ambiguë comme certaine.
- Documenter les éventuelles exceptions.