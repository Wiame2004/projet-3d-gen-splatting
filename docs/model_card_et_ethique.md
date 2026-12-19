# Fiche des Modèles, Licences et Réflexion Éthique (Model Card)

**Projet :** Génération de Formes 3D et Reconstruction de Scènes par 3D Gaussian Splatting  
**Auteures :** Wiame El Hadraoui – Douae Benabou  
**Dépôt GitHub :** [https://github.com/Wiame2004/projet-3d-gen-splatting](https://github.com/Wiame2004/projet-3d-gen-splatting)  
**Date :** Décembre 2026  

---

## 1. Sources et Licences des Données

### 1.1. Jeu de données — Génération de formes 3D (`data/`)
* **Origine :** Sous-ensemble de **ModelNet10** (Princeton), 4 catégories d'objets du quotidien : `bed`, `chair`, `sofa`, `table`. Soit **1 500 objets**, échantillonnés en nuages de **2 048 points** et répartis en 1 050 objets d'entraînement, 225 de validation et 225 de test.
* **Option ShapeNetCore :** le script `src/fetch_shapenet.py` permet de construire le même jeu à partir de **ShapeNetCore** (Hugging Face, `ShapeNet/ShapeNetCore`). Ce jeu est soumis à une acceptation de conditions d'accès (usage non commercial, recherche et enseignement) ; la demande d'accès est en attente de validation et les résultats présentés ici sont obtenus avec ModelNet10.
* **Prétraitement :** conversion des maillages en nuages de points, centrage et mise à l'échelle (stockés dans `data/processed/`). Les fichiers volumineux bruts sont exclus du suivi de version.
* **Licence et usage :** jeux de données académiques publics, utilisés strictement à des fins de recherche et d'enseignement (non commercial). Les sources sont citées : Wu et al., *3D ShapeNets* (ModelNet) ; Chang et al., *ShapeNet: An Information-Rich 3D Model Repository* (2015).

### 1.2. Jeu de données — Reconstruction 3D (`splatting_data/v2/donnees_v2/images/`)
* **Origine :** jeu original de **70 images** (`img_001` à `img_070`) d'une boîte de thé posée sur une table en bois, extraites d'une vidéo filmée par les membres de l'équipe. Aucune personne n'apparaît dans les images.
* **Caractéristiques techniques :** images acquises sans calibration matérielle préalable ; la table brillante provoque des reflets. Un premier essai de 9 photographies (boîte blanche, `splatting_data/images/`) est conservé pour comparaison.
* **Licence et droits :** images originales réalisées par Wiame El Hadraoui et Douae Benabou, libres de droits dans le cadre de ce projet académique.

---

## 2. Fiches Techniques des Modèles (Model Cards)

### 2.1. Modèle 1 : Auto-Encodeur de Nuages de Points (`PointNetAE`)
* **Rôle :** encodage et reconstruction/génération de formes géométriques 3D simples à partir de nuages de points.
* **Architecture :** encodeur inspiré de PointNet (extraction de caractéristiques invariantes aux permutations par convolutions 1D et *Max Pooling*), espace latent de dimension 256, couplé à un décodeur entièrement connecté reconstituant les coordonnées $(x, y, z)$.
* **Fonction de perte :** *Chamfer Distance* (distance bidirectionnelle moyenne entre points générés et points cibles).
* **Entraînement :** 50 époques, batch 32, Adam (lr 0,001), sur GPU NVIDIA Tesla T4 (Google Colab) en 4,3 minutes, pour un pic de 1,82 Go de VRAM.
* **Résultats :** Chamfer Distance de test **0,004926** (validation : 0,004792). Checkpoint : `results/checkpoints/pointnet_ae.pt`.
* **Cas d'usage prévu :** apprentissage de représentations latentes 3D compactes et génération de mobilier synthétique simple, via l'application web (reconstruction, génération, interpolation).

### 2.2. Modèle 2 : Reconstruction de Scène par 3D Gaussian Splatting (`3DGS`)
* **Rôle :** synthèse de nouvelles vues d'une scène réelle à partir d'images 2D.
* **Pipeline :**
  1. Calibration et reconstruction éparse par Structure-from-Motion via **COLMAP** (`single_camera=0`, modèle `SIMPLE_PINHOLE`) : **70/70 images recalées**, **11 054 points** initiaux, erreur de reprojection moyenne de **0,650796 px**, en 1 060,6 s sur CPU.
  2. Optimisation de gaussiennes 3D anisotropes (position, covariance/rotation, opacité, harmoniques sphériques) sur **3 000 itérations** avec facteur de sous-échantillonnage `-r 4` : 56,9 s sur T4, perte finale **0,0744737**, **229 962 gaussiennes**.
  3. Compression du `.ply` vers le format `.splat` et affichage dans l'application web (Three.js).
* **Environnement matériel :** Google Colab, GPU **NVIDIA Tesla T4** ($\le 12\text{ Go}$ de VRAM, CUDA 13.0, `TORCH_CUDA_ARCH_LIST="7.5"`).
* **Artefacts produits :** `point_cloud.ply` (**54,39 Mo**) et `model.splat` (**7,02 Mo**, soit **−87,1 %**), exclus du dépôt Git via `.gitignore`.

---

## 3. Limites Techniques et Biais

* **Qualité des prises de vue (3DGS) :** les reflets de la table brillante et les zones vues sous peu d'angles produisent des gaussiennes parasites (« floaters ») en périphérie de la scène. Le visualiseur propose un filtre qui les masque, sans les supprimer du modèle.
* **Compromis résolution / mémoire / temps :** le facteur `-r 4` et l'arrêt à 3 000 itérations limitent la restitution des micro-textures par rapport à un entraînement complet (7 000 à 30 000 itérations).
* **Perte de qualité due à la compression :** le format `.splat` ne conserve que la couleur de base ; les effets dépendant du point de vue (reflets) sont perdus. Le visualiseur web est une approximation (sprites de points, sans tri ni anisotropie), moins fidèle que le rendu CUDA d'origine.
* **Mesures de vitesse approximatives :** le temps de rendu de 70 vues (11,5 s) inclut le chargement du modèle ; il ne s'agit pas d'une mesure d'images par seconde précise.
* **Généralisation géométrique (`PointNetAE`) :** le modèle est entraîné uniquement sur 4 catégories rigides (`bed`, `chair`, `sofa`, `table`) et sur des objets synthétiques normalisés ; il ne généralise pas à d'autres catégories ni à des scans réels bruités. Les formes générées par interpolation restent lissées et peu détaillées.
* **Biais de données :** ModelNet10 et ShapeNet contiennent surtout du mobilier occidental ; les formes générées reflètent cette distribution. Les déséquilibres entre catégories influencent la qualité de reconstruction de chacune.
* **Reproductibilité :** graine fixée à 42 pour le découpage des données ; les résultats peuvent varier légèrement selon le GPU et les versions de bibliothèques.

---

## 4. Réflexion Éthique

* **Vie privée :** les images de reconstruction ne contiennent aucune personne ni donnée personnelle identifiable. Toute reconstruction d'un lieu privé ou de personnes nécessiterait leur consentement.
* **Droits et licences :** les jeux ModelNet10 et ShapeNetCore sont réservés à la recherche et à l'enseignement ; ce projet ne doit pas être utilisé à des fins commerciales sans vérifier ces licences. Les modèles 3D d'origine appartiennent à leurs auteurs.
* **Usage détourné :** la reconstruction 3D réaliste peut servir à reproduire des lieux ou objets sans autorisation. Le projet est limité à un objet du quotidien photographié par les auteures.
* **Impact environnemental :** les entraînements restent courts (4,3 min pour PointNetAE, 56,9 s pour 3DGS, hors COLMAP sur CPU), ce qui limite la consommation d'énergie.
* **Transparence :** les limites ci-dessus, notamment l'approximation du visualiseur et la perte due à la compression, sont indiquées pour éviter de surestimer les résultats.