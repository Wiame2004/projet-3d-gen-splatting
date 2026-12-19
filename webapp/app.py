"""Application web (Flask + Three.js) du Projet 6 : génération et reconstruction 3D.

Lancer depuis la racine du dépôt :
    python -m webapp.app            # http://127.0.0.1:5000

Fonctionnalités :
  * exploration du jeu de données (nuages de points train/val/test, statistiques) ;
  * reconstruction d'une forme par PointNetAE + Chamfer Distance ;
  * génération de nouvelles formes et interpolation dans l'espace latent ;
  * visionneuse de la scène reconstruite par 3D Gaussian Splatting (.splat),
    avec conversion .ply -> .splat (compression) par envoi de fichier.
"""
import json
import tempfile
import threading
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
CKPT = ROOT / "results" / "checkpoints" / "pointnet_ae.pt"
DEMO_DIR = ROOT / "demo"
SPLAT_PATH = DEMO_DIR / "model.splat"
# Version H.264 de la vidéo (l'original est en MPEG-4 Part 2, illisible dans un navigateur)
VIDEO_NAME = "demo_3dgs_3k_web.mp4"
SPLITS = ("train", "val", "test")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 400 * 1024 * 1024  # .ply de scène : quelques centaines de Mo max

_lock = threading.Lock()
_cache: dict = {}


# --------------------------------------------------------------------------- données
def meta() -> dict:
    p = DATA_DIR / "metadata.json"
    if not p.exists():
        return {}
    m = json.loads(p.read_text(encoding="utf-8"))
    m.setdefault("up_axis", "z")  # ModelNet est orienté Z-up ; ShapeNet (Y-up) l'écrit explicitement
    m.setdefault("source", "ModelNet10")
    return m


def load_split(split: str):
    key = ("split", split)
    if key not in _cache:
        pts = np.load(DATA_DIR / f"points_{split}.npy", mmap_mode="r")
        labels = np.load(DATA_DIR / f"labels_{split}.npy")
        names_p = DATA_DIR / f"names_{split}.json"
        names = json.loads(names_p.read_text(encoding="utf-8")) if names_p.exists() else None
        _cache[key] = (pts, labels, names)
    return _cache[key]


def sample_name(split: str, idx: int, cats: list[str]) -> str:
    _, labels, names = load_split(split)
    return names[idx] if names else f"{cats[int(labels[idx])]}/{split}_{idx:04d}"


# --------------------------------------------------------------------------- modèle
def get_model():
    """Charge PointNetAE (import paresseux de torch). Renvoie None si indisponible."""
    if "model" in _cache:
        return _cache["model"]
    if not CKPT.exists():
        _cache["model"] = None
        return None
    try:
        import torch
        from src.pointcloud_model import PointNetAE

        ck = torch.load(CKPT, map_location="cpu")
        model = PointNetAE(num_points=ck["num_points"], latent_dim=ck["latent_dim"])
        model.load_state_dict(ck["state_dict"])
        model.eval()
        _cache["model"] = (model, ck)
    except Exception as exc:  # torch absent, checkpoint incompatible...
        app.logger.warning("Modèle indisponible : %s", exc)
        _cache["model"] = None
    return _cache["model"]


def encode(points: np.ndarray) -> np.ndarray:
    import torch

    model, _ = get_model()
    with torch.no_grad():
        return model.encode(torch.from_numpy(np.ascontiguousarray(points)).float()).numpy()


def decode(z: np.ndarray) -> np.ndarray:
    import torch

    model, _ = get_model()
    with torch.no_grad():
        return model.decode(torch.from_numpy(z).float()).numpy()


def latent_stats() -> dict:
    """Moyenne et écart-type des codes latents du jeu d'entraînement, par catégorie."""
    if "zstats" not in _cache:
        pts, labels, _ = load_split("train")
        z = np.concatenate([encode(pts[i:i + 128]) for i in range(0, len(pts), 128)])
        stats = {}
        for c in np.unique(labels):
            zc = z[labels == c]
            stats[int(c)] = (zc.mean(0), zc.std(0))
        stats["all"] = (z.mean(0), z.std(0))
        _cache["zstats"] = stats
    return _cache["zstats"]


def chamfer(a: np.ndarray, b: np.ndarray) -> float:
    import torch
    from src.pointcloud_model import chamfer_distance

    return float(chamfer_distance(torch.from_numpy(a)[None], torch.from_numpy(b)[None]))


def need_model():
    if get_model() is None:
        return jsonify(error="Modèle indisponible : lancez d'abord "
                             "`python -m src.train_gen3d` (installe aussi torch)."), 503
    return None


def pack(points: np.ndarray) -> list:
    return np.round(np.asarray(points, dtype=np.float32).reshape(-1), 4).tolist()


# --------------------------------------------------------------------------- routes pages
@app.get("/")
def index():
    return render_template("index.html")


@app.get("/demo/<path:name>")
def demo_files(name):
    return send_from_directory(DEMO_DIR, name, conditional=True)


# --------------------------------------------------------------------------- API
@app.get("/api/info")
def api_info():
    m = meta()
    mdl = get_model()
    return jsonify(
        dataset=m or None,
        model={"available": mdl is not None,
               **({"latent_dim": mdl[1]["latent_dim"], "epochs": mdl[1].get("epochs"),
                   "test_chamfer": mdl[1].get("test_chamfer")} if mdl else {})},
        splat={"available": SPLAT_PATH.exists(),
               "size_mb": round(SPLAT_PATH.stat().st_size / 2**20, 2) if SPLAT_PATH.exists() else None},
        video=(DEMO_DIR / VIDEO_NAME).exists() and f"/demo/{VIDEO_NAME}",
    )


@app.get("/api/stats")
def api_stats():
    m = meta()
    if not m:
        return jsonify(error="Jeu de données absent (data/processed/)."), 404
    cats = m["categories"]
    rows = {c: {"train": 0, "val": 0, "test": 0, "extent": None} for c in cats}
    ext = {c: [] for c in cats}
    for s in SPLITS:
        pts, labels, _ = load_split(s)
        for ci, c in enumerate(cats):
            sel = np.where(labels == ci)[0]
            rows[c][s] = int(len(sel))
            if len(sel):
                p = np.asarray(pts[sel])
                ext[c].append((p.max(1) - p.min(1)))
    for c in cats:
        if ext[c]:
            rows[c]["extent"] = np.round(np.concatenate(ext[c]).mean(0), 3).tolist()
    return jsonify(categories=cats, rows=rows, num_points=m["num_points"],
                   source=m["source"], total=m["total_saved"])


@app.get("/api/samples")
def api_samples():
    m = meta()
    split = request.args.get("split", "test")
    if split not in SPLITS or not m:
        return jsonify(error="split invalide ou données absentes"), 400
    cat = request.args.get("category")
    cats = m["categories"]
    _, labels, _ = load_split(split)
    out = []
    for i in range(len(labels)):
        if cat and cats[int(labels[i])] != cat:
            continue
        out.append({"idx": i, "name": sample_name(split, i, cats), "category": cats[int(labels[i])]})
    return jsonify(out)


@app.get("/api/points/<split>/<int:idx>")
def api_points(split, idx):
    m = meta()
    if split not in SPLITS or not m:
        return jsonify(error="split invalide"), 400
    pts, labels, _ = load_split(split)
    if not 0 <= idx < len(pts):
        return jsonify(error="indice hors limites"), 404
    cats = m["categories"]
    return jsonify(points=pack(pts[idx]), name=sample_name(split, idx, cats),
                   category=cats[int(labels[idx])], up_axis=m["up_axis"])


@app.post("/api/reconstruct")
def api_reconstruct():
    if (err := need_model()):
        return err
    body = request.get_json(force=True)
    split, idx = body.get("split", "test"), int(body.get("idx", 0))
    if split not in SPLITS:
        return jsonify(error="échantillon invalide"), 400
    pts, _, _ = load_split(split)
    if not 0 <= idx < len(pts):
        return jsonify(error="échantillon invalide"), 400
    with _lock:
        x = np.asarray(pts[idx], dtype=np.float32)
        z = encode(x[None])
        rec = decode(z)[0]
        cd = chamfer(rec, x)
    return jsonify(points=pack(rec), chamfer=cd, up_axis=meta()["up_axis"])


@app.post("/api/generate")
def api_generate():
    if (err := need_model()):
        return err
    body = request.get_json(force=True)
    m = meta()
    cats = m["categories"]
    category = body.get("category")
    seed = int(body.get("seed", 0))
    temp = float(np.clip(float(body.get("temperature", 1.0)), 0.0, 3.0))
    with _lock:
        stats = latent_stats()
        key = cats.index(category) if category in cats else "all"
        mu, sd = stats[key]
        z = (mu + temp * sd * np.random.default_rng(seed).standard_normal(mu.shape))[None]
        gen = decode(z.astype(np.float32))[0]
    return jsonify(points=pack(gen), up_axis=m["up_axis"], category=category or "toutes")


@app.post("/api/interpolate")
def api_interpolate():
    if (err := need_model()):
        return err
    body = request.get_json(force=True)
    a, b = body["a"], body["b"]
    ts = [float(t) for t in body.get("ts", [0.0, 0.25, 0.5, 0.75, 1.0])][:11]
    with _lock:
        pa, _, _ = load_split(a["split"])
        pb, _, _ = load_split(b["split"])
        za = encode(np.asarray(pa[int(a["idx"])], dtype=np.float32)[None])[0]
        zb = encode(np.asarray(pb[int(b["idx"])], dtype=np.float32)[None])[0]
        shapes = [pack(decode(((1 - t) * za + t * zb)[None].astype(np.float32))[0]) for t in ts]
    return jsonify(ts=ts, shapes=shapes, up_axis=meta()["up_axis"])


@app.post("/api/splat/upload")
def api_splat_upload():
    """Reçoit un point_cloud.ply (3DGS) et le convertit en demo/model.splat."""
    f = request.files.get("file")
    if f is None or not f.filename.lower().endswith((".ply", ".splat")):
        return jsonify(error="Envoyez un fichier .ply (3DGS) ou .splat."), 400
    DEMO_DIR.mkdir(exist_ok=True)
    if f.filename.lower().endswith(".splat"):
        f.save(SPLAT_PATH)
        return jsonify(stats={"splat_size_mb": round(SPLAT_PATH.stat().st_size / 2**20, 2)})
    from src.compress_ply import ply_to_splat

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "in.ply"
        f.save(tmp)
        try:
            stats = ply_to_splat(tmp, SPLAT_PATH)
        except Exception as exc:
            return jsonify(error=f"PLY invalide ou non 3DGS : {exc}"), 400
    return jsonify(stats=stats)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
