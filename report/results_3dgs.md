## Résultats de reconstruction 3D par Gaussian Splatting

## Version 1 : 9 photographies

### 1. Protocole expérimental et jeu de données
- **Données d'entrée** : 9 images aux résolutions hétérogènes (`960x1280`, `1280x960` et `3120x4160`), stockées dans `splatting_data/images/` (sources brutes dans `splatting_data/raw_images/`).
- **Estimation des poses (COLMAP SfM)** : configuration multi-caméras (`single_camera = 0`) avec le modèle `SIMPLE_PINHOLE`. Seules 2 images sur 9 ont été recalées (paire initiale `[7, 8]`), produisant **113 points 3D initiaux** et un coût final d'ajustement de faisceaux (*bundle adjustment*) de **2,20133 px**.
- **Environnement d'entraînement** : Google Colab, GPU **NVIDIA Tesla T4** (cible ≤ 12 Go VRAM), sous-échantillonnage `-r 4` et correctif `<cstdint>` dans `rasterizer_impl.h` pour la compilation CUDA.

### 2. Performances et métriques (3 000 itérations)

| Paramètre / Métrique | Valeur observée |
| :--- | :--- |
| **Images recalées (COLMAP)** | 2 / 9 |
| **Paire initiale SfM** | `[7, 8]` |
| **Coût final bundle adjustment** | `2.20133 px` |
| **Points 3D initiaux** | `113` |
| **GPU / Contrainte VRAM** | NVIDIA Tesla T4 (≤ 12 Go) |
| **Facteur de résolution** | `-r 4` |
| **Itérations d'entraînement** | `3000` |
| **Loss finale** | `0.0105611` |
| **Taille de `point_cloud.ply`** | `5.1M` |
| **Rendus d'entraînement exportés** | `00000.png` (282 Ko), `00001.png` (304 Ko) |

Les métriques détaillées sont dans `results/tables/metrics_3k.json`.

### 3. Analyse qualitative
Les deux rendus correspondent à des vues d'entraînement :

- ![Rendu d'entraînement 00000](../results/figures/00000.png)
- ![Rendu d'entraînement 00001](../results/figures/00001.png)

Cet essai valide l'exécution technique de la chaîne (SfM, compilation CUDA, optimisation, rendu), mais pas la qualité de la reconstruction 3D, puisque seules 2 vues ont été utilisées. Causes probables : trop peu de photos, fonds différents, objet déplacé ou ouvert entre les prises de vue.

## Version 2 : vidéo autour de l'objet

Pour corriger ces problèmes, une nouvelle acquisition a été réalisée : une boîte de thé immobile, filmée en tournant autour. 70 images ont été extraites de la vidéo.

| Paramètre / Métrique | v1 | v2 |
| :--- | :--- | :--- |
| **Images en entrée** | 9 | 70 |
| **Images recalées (COLMAP)** | 2 | 70 |
| **Points 3D initiaux** | 113 | 11 321 |

L'erreur de reprojection moyenne de la v2 est de **0,66 px** (mesure différente du coût de bundle adjustment rapporté pour la v1). L'objet et le protocole ayant tous deux changé, l'amélioration ne peut pas être attribuée au seul nombre d'images.

## Organisation du dépôt
Le dépôt Git (`Wiame2004/projet-3d-gen-splatting`) conserve les données d'entrée légères, les figures et les métriques. Les fichiers 3D volumineux (`*.ply`, `*.splat`, checkpoints) sont exclus via `.gitignore`.