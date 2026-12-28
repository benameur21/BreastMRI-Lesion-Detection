# Protocole d'annotation — Groupe 02 (`ACR5`)

## 1. Contexte
- **Jeu de données** : sous-ensemble **ACR5** (IRM mammaires anonymisées).
- **Nombre d'images** : 2 041 images `.jpg` (niveaux de gris, `226×311` ou `227×311` px).
- **Patientes uniques** : 9 identifiants anonymisés (`1, 3, 4, 5, 9, 19, 23, 24, 25`), chacune sur les 8 phases dynamiques `W0` à `W7`.
- **Marqueur sein droit/gauche** : non présent dans les noms de fichiers de `ACR5`.
- **Format de nommage** : `ACR5_<patient_id>_<phase>_<slice_idx>.jpg`

> **Important** : La catégorie `ACR5` est attribuée globalement au sein. Une lésion n'est pas nécessairement visible sur toutes les coupes.

## 2. Classe et outil d'annotation
- **Outil recommandé** : CVAT en environnement local / institutionnel autorisé (ne pas envoyer de données médicales sur une plateforme publique non autorisée).
- **Étiquette unique** : `lesion` (`class_id = 0`).
- **Outil** : Rectangle (bounding box ajustée au plus près de la lésion identifiable).

## 3. Règles d'annotation
1. Tracer une boîte ajustée autour de chaque lésion identifiable.
2. Si plusieurs lésions sont visibles sur une coupe, annoter chacune séparément.
3. Si **aucune lésion n'est visible**, conserver l'image avec un fichier `.txt` **vide** (convention images sans objet).
4. Ne jamais déduire la position d'une lésion uniquement à partir de la catégorie `ACR5`.
5. Documenter tout cas ambigu dans la colonne `notes` de `annotations.csv`.

## 4. Export et format YOLO
- Exporter depuis CVAT au format **Ultralytics YOLO Detection** et placer les `.txt` dans `labels/`.
- Conserver également l'export natif CVAT (XML ou ZIP) dans `cvat_annotations/`.
- Format de chaque ligne d'un fichier `.txt` :
  ```text
  class_id x_center y_center width height
  ```
  avec coordonnées normalisées entre `0` et `1`, et `class_id = 0`.

## 5. Contrôle qualité
Après l'annotation, lancer :
```bash
python scripts/02_validate_annotations.py
```
Ce script vérifie la correspondance image/label, la validité des coordonnées et génère des exemples de superpositions dans `overlays/`.

## 6. Confidentialité & limites
- Aucune donnée médicale ne doit être publiée sur un dépôt public.
- Les annotations sont des références pédagogiques candidates (à valider par un expert avant tout usage clinique ou scientifique).
