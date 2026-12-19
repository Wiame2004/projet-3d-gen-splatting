"""Récupère un sous-ensemble de ShapeNetCore depuis Hugging Face et le transforme
en nuages de points normalisés (même format que ``data/processed/``).

Étapes :
  1. téléchargement de l'archive ``<synset>.zip`` de chaque catégorie depuis le dépôt
     Hugging Face ``ShapeNet/ShapeNetCore`` (jeu protégé : il faut accepter les
     conditions sur la page du dataset puis fournir un jeton ``HF_TOKEN``) ;
  2. extraction ciblée de ``models/model_normalized.obj`` pour N objets par catégorie ;
  3. échantillonnage de surface + centrage + sphère unité + découpage train/val/test
     (réutilise ``prepare_dataset`` de ``dataset_3d.py``).

Exemples :
    export HF_TOKEN=hf_xxx
    python -m src.fetch_shapenet --per-category 400 --num-points 2048
    python -m src.fetch_shapenet --zip-dir ./mes_zips      # archives déjà téléchargées
"""
import argparse
import os
import random
import zipfile
from pathlib import Path

from src.dataset_3d import prepare_dataset

REPO_ID = "ShapeNet/ShapeNetCore"

# Identifiants WordNet (synsets) ShapeNetCore des 4 catégories du projet
SYNSETS = {
    "bed": "02818832",
    "chair": "03001627",
    "sofa": "04256520",
    "table": "04379243",
}


def get_zip(synset: str, zip_dir: Path | None, cache_dir: Path, token: str | None) -> Path:
    """Renvoie le chemin local de l'archive d'une catégorie (locale ou téléchargée)."""
    if zip_dir is not None:
        p = zip_dir / f"{synset}.zip"
        if not p.exists():
            raise FileNotFoundError(p)
        return p

    from huggingface_hub import HfApi, hf_hub_download

    files = HfApi(token=token).list_repo_files(REPO_ID, repo_type="dataset")
    candidates = [f for f in files if f.endswith(".zip") and synset in f]
    if not candidates:
        raise RuntimeError(
            f"Aucune archive pour {synset} dans {REPO_ID}. Vérifiez que vous avez accepté "
            "les conditions d'accès sur la page du dataset et que HF_TOKEN est valide."
        )
    return Path(
        hf_hub_download(REPO_ID, candidates[0], repo_type="dataset",
                        token=token, cache_dir=str(cache_dir))
    )


def extract_models(zip_path: Path, out_dir: Path, limit: int, seed: int) -> int:
    """Extrait `limit` fichiers model_normalized.obj de l'archive, un par objet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        objs = sorted(n for n in zf.namelist() if n.endswith("models/model_normalized.obj"))
        random.Random(seed).shuffle(objs)
        n = 0
        for name in objs[:limit]:
            model_id = name.split("/")[-3]
            (out_dir / f"{model_id}.obj").write_bytes(zf.read(name))
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--categories", nargs="+", default=list(SYNSETS), choices=list(SYNSETS))
    ap.add_argument("--per-category", type=int, default=400,
                    help="objets par catégorie (4 x 400 = 1600, dans la plage 500-2000 du sujet)")
    ap.add_argument("--num-points", type=int, default=2048, choices=[1024, 2048])
    ap.add_argument("--raw-dir", default="data/shapenet_raw")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--zip-dir", default=None, help="dossier contenant déjà <synset>.zip")
    ap.add_argument("--cache-dir", default="data/.hf_cache")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw = Path(args.raw_dir)
    zip_dir = Path(args.zip_dir) if args.zip_dir else None
    for cat in args.categories:
        zp = get_zip(SYNSETS[cat], zip_dir, Path(args.cache_dir), args.token)
        n = extract_models(zp, raw / cat, args.per_category, args.seed)
        print(f"[{cat}] {n} maillages extraits depuis {zp.name}")

    prepare_dataset(
        raw_dir=str(raw),
        out_dir=args.out_dir,
        categories=args.categories,
        num_points=args.num_points,
        max_total_objects=args.per_category * len(args.categories),
        seed=args.seed,
        up_axis="y",       # model_normalized.obj de ShapeNet est orienté Y-up
        source="ShapeNetCore (Hugging Face)",
    )


if __name__ == "__main__":
    main()
