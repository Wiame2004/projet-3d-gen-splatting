## Résultats de reconstruction 3D par Gaussian Splatting

### 1. Protocole expérimental et jeu de données
- **Données d'entrée (jeu principal, v2)** : **70 images** (`img_001` à `img_070`) d'une boîte de thé posée sur une table, extraites d'une vidéo, stockées dans `splatting_data/v2/donnees_v2/images/`.
- **Estimation des poses et nuage initial (COLMAP SfM)** : extraction SIFT (CPU), appariement exhaustif, modèle `SIMPLE_PINHOLE` avec `single_camera = 0`. Les **70 images sur 70** ont été recalées, produisant **11 054 points 3D initiaux** (65 907 observations) pour une erreur de reprojection moyenne de **0,650796 px**. Durée totale de la phase COLMAP : **1 060,6 s** (CPU).
- **Environnement d'entraînement** : **Google Colab**, GPU **NVIDIA Tesla T4** (contrainte cible ≤ 12 Go de VRAM), facteur de sous-échantillonnage `-r 4`, correctifs de compilation CUDA (`<cstdint>` dans `rasterizer_impl.h`, `<cfloat>` pour `simple-knn`).
- **Premier essai (v1, conservé pour comparaison)** : 9 images hétérogènes d'une boîte blanche. Seules 2 images sur 9 étaient recalées au départ ; la couverture était trop faible pour un résultat exploitable, d'où le passage au jeu v2.

### 2. Performances et métriques (3 000 itérations)

| Paramètre / Métrique | v2 (70 images) | v1 (9 images) |
| :--- | :--- | :--- |
| **Images recalées (COLMAP)** | 70 / 70 | 9 / 9 (essai initial) |
| **Points 3D initiaux** | 11 054 | 113 |
| **Erreur de reprojection moyenne** | 0,650796 px | 2,20133 px |
| **Durée COLMAP** | 1 060,6 s | non mesurée |
| **GPU / contrainte VRAM** | Tesla T4 (≤ 12 Go) | Tesla T4 (≤ 12 Go) |
| **Facteur de résolution** | `-r 4` | `-r 4` |
| **Itérations** | 3 000 | 3 000 |
| **Durée d'entraînement** | 56,9 s (≈ 89,7 it/s) | non mesurée |
| **Loss finale** | 0,0744737 | 0,0105611 |
| **Nombre de gaussiennes** | 229 962 | non mesuré |
| **Rendu de 70 vues (approx.)** | 11,5 s | non mesuré |

Remarque : les deux pertes ne sont pas comparables directement, car les scènes, le nombre de vues et le nombre de gaussiennes diffèrent.

### 3. Compression et vitesse
Le nuage de gaussiennes est converti du format `.ply` (formé de tous les attributs, harmoniques sphériques comprises) vers le format compact `.splat` (32 octets par gaussienne : position, échelle, couleur, opacité, rotation).

| Format | Taille | Gain |
| :--- | :--- | :--- |
| `point_cloud.ply` | 54,39 Mo | – |
| `model.splat` | 7,02 Mo | **−87,1 %** |

La conversion prend 0,41 s. Le format `.splat` ne conserve que la couleur de base (composante DC) : les reflets dépendant du point de vue sont perdus, ce qui constitue le compromis qualité / taille de cette compression.

Le temps de rendu des 70 vues (11,5 s) est une approximation, car il inclut le chargement du modèle et l'écriture des images.

### 4. Visualisation
La scène `model.splat` est affichée dans l'application web (Flask + Three.js, onglet « Scène 3D Gaussian Splatting »). La visionneuse est une approximation par sprites de points, sans tri ni anisotropie des gaussiennes. Un filtre optionnel masque les gaussiennes parasites (échelle supérieure au 97e centile ou opacité inférieure à 0,3). Les rendus d'entraînement du premier essai restent dans `results/figures/` :

- ![Rendu d'entraînement 00000](../results/figures/00000.png)
- ![Rendu d'entraînement 00001](../results/figures/00001.png)

Capture de la scène v2 : `results/figures/scene_v2_viewer.png` (à ajouter).

### 5. Analyse
Avec 70 vues recalées et un nuage initial de 11 054 points, la chaîne complète (SfM, extensions CUDA `diff-gaussian-rasterization`, `simple-knn` et `fused-ssim`, optimisation, rendu, compression) fonctionne en moins d'une minute d'entraînement sur T4. Les gaussiennes parasites (« floaters ») apparaissent surtout en périphérie de la scène, là où peu de vues se recoupent ; la surface brillante de la table, qui produit des reflets, est également une source d'erreur. Pistes d'amélioration : passer à 7 000 itérations, photographier en lumière diffuse pour éviter les reflets, et masquer l'arrière-plan.

### 6. Organisation du dépôt
Le dépôt Git (`Wiame2004/projet-3d-gen-splatting`) conserve les données légères, les figures (`results/figures/`) et les tableaux de métriques (`results/tables/metrics_3k.json` pour la v1, `results/tables/metrics_v2_colab.json` pour la v2). Les fichiers volumineux (`*.ply`, `*.splat`, checkpoints) et les dossiers temporaires sont exclus via `.gitignore`.