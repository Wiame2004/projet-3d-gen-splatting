Projet 6 — Génération de formes 3D et reconstruction de scène (Gaussian Splatting)

Auteures : Wiame El Hadraoui et Douae Benabou · Encadrant : Mohammed El Hassouni · EMSI Rabat · 2026-2027

Présentation

Ce projet combine la génération de formes 3D simples (nuages de points) et la reconstruction d'une scène réelle photographiée (boîte de thé, 70 images extraites d'une vidéo) par 3D Gaussian Splatting, avec une étude de compression et de performances sur GPU (≤ 12 Go VRAM, Google Colab, Tesla T4). Une application web (Flask + Three.js) permet d'explorer les résultats.

Rapport et démonstration
Rapport final : report/Rapport_Projet_6_wiame-douae.pdf
Vidéo de démonstration : demo/DEMO.mp4
Résultats détaillés : report/results_3dgs.md et docs/model_card_et_ethique.md
Résultats principaux
Partie	Résultat
Données de génération	ModelNet10, 4 catégories (bed, chair, sofa, table), 1 500 objets, 2 048 points (1 050 / 225 / 225)
PointNetAE	50 époques, batch 32, Chamfer de test 0,004926, 1,82 Go de VRAM, 4,3 min sur T4
COLMAP	70 / 70 images recalées, 11 054 points 3D, erreur de reprojection 0,650796 px, 1 060,6 s (CPU)
3D Gaussian Splatting	3 000 itérations en 56,9 s, perte finale 0,0744737, 229 962 gaussiennes
Compression	.ply 54,39 Mo → .splat 7,02 Mo (−87,1 %, 0,41 s)
Rendu	70 vues en 11,5 s (approximatif, inclut le chargement du modèle)
Structure du dépôt
notebooks/ : notebooks (génération 3D, splatting ; 3dgs_colab_propre.ipynb exécute COLMAP, l'entraînement, la compression et les mesures sur Colab)
src/ : code Python modulaire et réutilisable
configs/ : paramètres des expériences
data/ : jeu de données (nuages de points normalisés dans data/processed/)
splatting_data/ : images de la scène réelle (jeu principal : v2/donnees_v2/images/, 70 images)
results/ : figures, tableaux chiffrés (results/tables/), checkpoint (results/checkpoints/)
demo/ : scène model.splat pour la visionneuse et vidéo de démonstration DEMO.mp4
webapp/ : application web Flask + Three.js (visionneuse 3D, reconstruction, génération)
report/ : rapport final et résultats de la reconstruction
docs/ : licences, fiche du modèle et réflexion éthique
Installation
bash
git clone https://github.com/Wiame2004/projet-3d-gen-splatting
cd projet-3d-gen-splatting
pip install -r requirements.txt
Entraîner le modèle
bash
python -m src.train_gen3d --epochs 50     # écrit results/checkpoints/pointnet_ae.pt

Sur CPU l'entraînement est très lent : utilisez de préférence un GPU (Colab T4 : environ 4 min).

Reconstruction 3D Gaussian Splatting (Colab)

Ouvrez notebooks/3dgs_colab_propre.ipynb sur Google Colab (GPU T4), envoyez images.zip (les 70 images) puis exécutez les cellules : COLMAP, entraînement (3 000 itérations), rendu, compression .ply → .splat et metrics_colab.json. Placez model.splat dans demo/ et metrics_colab.json dans results/tables/metrics_v2_colab.json.

Lancer l'application web
bash
python -m webapp.app                      # puis ouvrir http://127.0.0.1:5000

Sous Windows, si l'activation de l'environnement est bloquée : .\.venv\Scripts\python.exe -m webapp.app.

Jeu de données : exploration 3D des nuages de points et statistiques par catégorie.
Reconstruction et génération : reconstruction PointNetAE avec Chamfer Distance, génération de nouvelles formes par catégorie, interpolation dans l'espace latent.
Scène 3D Gaussian Splatting : visionneuse de demo/model.splat. Envoyez point_cloud.ply depuis la page : il est converti en .splat (taille avant/après affichée). Une case permet de masquer les gaussiennes parasites. La visionneuse est une approximation (points, sans tri ni anisotropie) du rendu d'origine.
Option : données ShapeNetCore (Hugging Face)

Le jeu ShapeNetCore est protégé : demandez l'accès sur la page du dataset ShapeNet/ShapeNetCore, créez un jeton d'accès (lecture) puis :

bash
export HF_TOKEN=hf_xxx            # Windows PowerShell : $env:HF_TOKEN="hf_xxx"
python -m src.fetch_shapenet --per-category 400 --num-points 2048

Le script télécharge les 4 catégories, extrait 400 objets par catégorie (1 600 au total), les échantillonne en nuages de points normalisés et réécrit data/processed/ (points_*.npy, labels_*.npy, names_*.json, metadata.json). --zip-dir <dossier> permet d'utiliser des archives <synset>.zip déjà téléchargées. Ne partagez jamais votre jeton. Les résultats ci-dessus sont obtenus avec ModelNet10.

Licences

Données utilisées à des fins de recherche et d'enseignement uniquement (voir docs/model_card_et_ethique.md).