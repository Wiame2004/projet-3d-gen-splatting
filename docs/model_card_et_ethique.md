# Fiche des Modèles, Licences et Réflexion Éthique (Model Card)

**Projet :** Génération de Formes 3D et Reconstruction de Scènes par 3D Gaussian Splatting
**Auteures :** Wiame El Hadraoui – Douae Benabou
**Dépôt GitHub :** [https://github.com/Wiame2004/projet-3d-gen-splatting](https://github.com/Wiame2004/projet-3d-gen-splatting)
**Date :** Décembre 2026

---

## 1. Sources et Licences des Données

### 1.1. Génération de formes 3D (`data/`)
* **Origine :** Sous-ensemble de **ModelNet10**, 4 catégories : `bed`, `chair`, `sofa`, `table` (1 500 objets).
* **Prétraitement :** Nuages de 2 048 points, centrés et mis à l'échelle (`data/processed/`).
* **Licence et usage :** Jeu de données académique public, utilisé à des fins de recherche et d'enseignement. Les fichiers volumineux sont exclus de Git.

### 1.2. Reconstruction 3D (`splatting_data/`)
* **v1 :** 9 photographies d'une petite boîte blanche à motifs floraux, résolutions hétérogènes (`960 × 1280`, `1280 × 960`, `3120 × 4160`).
* **v2 :** 70 images (`1280 × 720`) extraites d'une vidéo réalisée autour d'une boîte de thé immobile.
* **Droits :** Prises de vue réalisées pour ce projet académique.

---

## 2. Fiches Techniques des Modèles

### 2.1. Auto-Encodeur de Nuages de Points (`PointNetAE`)
* **Rôle :** Encodage, reconstruction et essai de génération de formes 3D simples.
* **Architecture :** Encodeur inspiré de PointNet (convolutions 1D et *Max Pooling*) et décodeur entièrement connecté.
* **Fonction de perte :** *Chamfer Distance*.
* **Entraînement :** 15 époques, batch 16, optimiseur Adam.

### 2.2. Reconstruction par 3D Gaussian Splatting (`3DGS`)
* **Rôle :** Synthèse de vues d'une scène réelle à partir d'images 2D.
* **v1 :** COLMAP en multi-caméras, 2/9 images recalées, 113 points initiaux, coût de bundle adjustment de `2,20133 px`. Entraînement de 3 000 itérations avec `-r 4`, perte finale `0,0105611`, modèle de `5,1 Mo`.
* **v2 :** COLMAP en caméra unique, 70/70 images recalées, 11 321 points initiaux, erreur de reprojection moyenne de `0,66 px`. Entraînement prévu sur 7 000 itérations.
* **Environnement :** Google Colab, GPU NVIDIA Tesla T4.

---

## 3. Limites Techniques et Biais

* **v1 :** Trop peu de vues, fonds différents et objet déplacé ou ouvert : seules 2 images ont été recalées, la géométrie n'est pas fiable.
* **v2 :** L'emballage comporte une bande dorée brillante. Les reflets changent avec l'angle de vue et peuvent créer des artefacts.
* **PointNetAE :** Entraîné sur 4 catégories seulement. L'espace latent n'est pas régularisé, les formes générées depuis un vecteur aléatoire sont peu reconnaissables (un VAE serait une amélioration possible).

---

## 4. Réflexion Éthique

* Les images peuvent contenir des marques commerciales et des éléments d'un intérieur privé. Il faut les vérifier avant toute publication.
* Scanner des personnes ou des lieux privés exige un consentement.
* Une reconstruction 3D ne doit pas être présentée comme