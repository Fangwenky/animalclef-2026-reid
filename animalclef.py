"""Reproducible global-descriptor pipeline for AnimalCLEF 2026."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import adjusted_rand_score


SPECIES = ("LynxID2025", "SalamanderID2025", "SeaTurtleID2022", "TexasHornedLizards")
MODEL = "hf-hub:BVRA/MegaDescriptor-T-224"
MEGA_REVISION = "3ea58ff6c6195bc748bb86c111ff40c32bdddcba"
MEGA_L384 = "hf-hub:BVRA/MegaDescriptor-L-384"
MEGA_L384_REVISION = "33b3c6f4ee0c386a4126cc3dcd23843920613fa1"
MIEWID = "conservationxlabs/miewid-msv3"
MIEWID_REVISION = "4f1d7f2b521149e5fe34bb85f377248ce9971a7d"
REVISIONS = {MODEL: MEGA_REVISION, MEGA_L384: MEGA_L384_REVISION, MIEWID: MIEWID_REVISION}


def metadata(root):
    frame = pd.read_csv(Path(root) / "metadata.csv", dtype={"image_id": str})
    required = {"image_id", "path", "split", "identity"}
    if not required.issubset(frame):
        raise ValueError(f"metadata.csv missing columns: {sorted(required - set(frame))}")
    if frame.empty:
        raise ValueError("metadata.csv is empty")
    for column in ("image_id", "path", "split"):
        if frame[column].isna().any() or frame[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Empty {column} in metadata.csv")
    frame["image_id"] = frame["image_id"].astype(str)
    if frame["image_id"].duplicated().any():
        raise ValueError("Duplicate image_id in metadata.csv")
    frame["split"] = frame["split"].astype(str).str.lower()
    if not frame["split"].isin(["train", "test"]).all():
        raise ValueError("split must be train or test")
    frame["dataset_key"] = frame["path"].astype(str).str.replace("\\", "/", regex=False).str.extract(
        r"(?:^|/)images/([^/]+)/")[0]
    if "dataset" in frame:
        frame["dataset_key"] = frame["dataset_key"].fillna(frame["dataset"])
    if frame["dataset_key"].isna().any() or not frame["dataset_key"].isin(SPECIES).all():
        raise ValueError("Cannot infer a valid species from metadata paths/dataset")
    return frame


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_sha256(frame):
    payload = list(zip(frame["image_id"].astype(str), frame["path"].astype(str)))
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def resolve_device(requested="auto", torch_module=None):
    if requested not in {"auto", "cuda", "mps", "cpu"}:
        raise ValueError(f"Unknown device: {requested}")
    if torch_module is None:
        import torch as torch_module
    cuda = getattr(torch_module, "cuda", None)
    mps = getattr(getattr(torch_module, "backends", None), "mps", None)
    available = {"cpu": True, "cuda": bool(cuda and cuda.is_available()),
                 "mps": bool(mps and mps.is_available())}
    if requested == "auto":
        return next(name for name in ("cuda", "mps", "cpu") if available[name])
    if not available[requested]:
        raise RuntimeError(f"Requested device is unavailable: {requested}")
    return requested


def normalize_crop_box(box, width, height, padding=0.0, min_area_ratio=0.0):
    """Clamp an xyxy pixel box; invalid or too-small boxes return None (full-image fallback)."""
    if width <= 0 or height <= 0 or not math.isfinite(padding) or padding < 0:
        raise ValueError("Invalid image size or padding")
    if not math.isfinite(min_area_ratio) or not 0 <= min_area_ratio <= 1:
        raise ValueError("min_area_ratio must be in [0, 1]")
    try:
        if box is None or len(box) != 4:
            return None
        x1, y1, x2, y2 = map(float, box)
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
            return None
        x1, x2 = max(0.0, x1), min(float(width), x2)
        y1, y2 = max(0.0, y1), min(float(height), y2)
        if x2 <= x1 or y2 <= y1 or (x2 - x1) * (y2 - y1) < width * height * min_area_ratio:
            return None
        dx, dy = (x2 - x1) * padding, (y2 - y1) * padding
        return [max(0, math.floor(x1 - dx)), max(0, math.floor(y1 - dy)),
                min(width, math.ceil(x2 + dx)), min(height, math.ceil(y2 + dy))]
    except (TypeError, ValueError, OverflowError):
        return None


def load_image_rgb(path, preprocess="default", target_size=None, crop_box=None):
    from PIL import Image, ImageOps

    if preprocess not in {"default", "letterbox"}:
        raise ValueError("preprocess must be default or letterbox")
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    box = normalize_crop_box(crop_box, *image.size)
    if box is not None:
        image = image.crop(box)
    if preprocess == "letterbox":
        side = max(image.size) if target_size is None else target_size
        if not isinstance(side, (int, np.integer)) or side < 1:
            raise ValueError("target_size must be a positive integer")
        image = ImageOps.pad(image, (int(side), int(side)), color=(124, 116, 104),
                             method=Image.Resampling.BICUBIC)
    # No horizontal-flip TTA: an animal's opposite flanks can have different identity markings.
    return image


def normalize_rows(vectors):
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[1] == 0 or not np.isfinite(vectors).all():
        raise ValueError("Embeddings must be a finite 2-D array with nonempty feature dimension")
    norms = np.linalg.norm(vectors.astype(np.float64), axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Zero-norm embedding")
    return (vectors / norms).astype(np.float32)


def features(root, frame, output, batch_size, model_name, device="auto", preprocess="default", crops=None):
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if len(frame) == 0:
        raise ValueError("Cannot embed an empty frame")
    if model_name not in REVISIONS:
        raise ValueError(f"Unsupported model: {model_name}")
    if preprocess not in {"default", "letterbox"}:
        raise ValueError("preprocess must be default or letterbox")
    if isinstance(crops, (str, Path)):
        crops = json.loads(Path(crops).read_text())
    if crops is not None and not isinstance(crops, dict):
        raise ValueError("crops must map image_id to pixel boxes")
    import torch
    device = resolve_device(device, torch)
    if model_name in (MODEL, MEGA_L384):
        import timm
        from timm.data import create_transform, resolve_model_data_config
        model = timm.create_model(f"{model_name}@{REVISIONS[model_name]}", pretrained=True,
                                  num_classes=0).to(device).eval()
        data_config = resolve_model_data_config(model)
        transform = create_transform(**data_config, is_training=False)
        side = data_config["input_size"][-1]
    else:
        from torchvision import transforms as T
        from transformers import AutoModel
        model = AutoModel.from_pretrained(MIEWID, revision=MIEWID_REVISION,
                                           trust_remote_code=True).to(device).eval()
        side = 440
        transform = T.Compose([T.Resize((side, side)), T.ToTensor(),
                               T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(frame), batch_size):
            batch = frame.iloc[start:start + batch_size]
            tensors = [transform(load_image_rgb(Path(root) / str(row.path), preprocess, side,
                                                 (crops or {}).get(str(row.image_id))))
                       for row in batch.itertuples()]
            output_tensor = model(torch.stack(tensors).to(device))
            vectors.append(output_tensor.cpu().numpy().astype(np.float32))
            print(f"Embedded {min(start + batch_size, len(frame))}/{len(frame)}", flush=True)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, image_id=frame["image_id"].to_numpy(dtype=str),
                        embeddings=normalize_rows(np.concatenate(vectors)), model=model_name,
                        model_revision=REVISIONS[model_name], preprocess=preprocess,
                        manifest_sha256=manifest_sha256(frame), schema_version="2")
    print(f"Saved {output}")


def load_features(path, frame, model_name=None, expected_weight=None, check_norm=True):
    with np.load(path, allow_pickle=False) as saved:
        ids = saved["image_id"].astype(str)
        if not np.array_equal(ids, frame["image_id"].astype(str).to_numpy()):
            raise ValueError("Feature cache image_id differs from metadata order")
        if model_name is not None and saved["model"].item() != model_name:
            raise ValueError("Feature cache does not match model")
        if "manifest_sha256" in saved and saved["manifest_sha256"].item() != manifest_sha256(frame):
            raise ValueError("Feature cache manifest differs from metadata paths/order")
        if expected_weight is not None and "fusion_weight" in saved:
            if float(saved["fusion_weight"].item()) != float(expected_weight):
                raise ValueError("Feature cache fusion_weight differs from requested weight")
        vectors = saved["embeddings"].astype(np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(frame) or vectors.shape[1] == 0:
        raise ValueError("Feature cache embeddings have invalid shape")
    if not np.isfinite(vectors).all():
        raise ValueError("Feature cache contains nonfinite values")
    norms = np.linalg.norm(vectors.astype(np.float64), axis=1)
    if np.any(norms == 0):
        raise ValueError("Feature cache contains zero-norm embeddings")
    if check_norm and np.any(np.abs(norms - 1) > 1e-3):
        raise ValueError("Feature cache is not L2 normalized; use normalize_rows explicitly")
    return vectors


def fusion_model_name(base_a, base_b, weight, species_weights=None):
    if species_weights:
        tag = hashlib.sha256(json.dumps([base_a, base_b, weight, species_weights],
                                        sort_keys=True).encode()).hexdigest()[:16]
        return f"fusion-species-adaptive-{tag}"
    if base_a == MODEL and base_b == MIEWID and float(f"{weight:.2f}") == weight:
        return f"fusion-mega-{weight:.2f}"
    tag = "mega" if (base_a, base_b) == (MODEL, MIEWID) else hashlib.sha256(
        json.dumps([base_a, base_b]).encode()).hexdigest()[:16]
    return f"fusion-{tag}-{weight!r}"


def fuse_features(frame, mega_path, miewid_path, output, weight, species_weights=None):
    weight = float(weight)
    if not np.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("Fusion weight must be between 0 and 1")
    if species_weights is not None and not isinstance(species_weights, dict):
        raise ValueError("species_weights must be a species-to-weight mapping")
    species_weights = {} if species_weights is None else dict(species_weights)
    if set(species_weights) - set(SPECIES):
        raise ValueError("Unknown species in fusion weights")
    for key, value in species_weights.items():
        if not isinstance(value, (int, float)) or not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid fusion weight for {key}")
    with np.load(mega_path) as cache:
        base_a = str(cache["model"].item())
    with np.load(miewid_path) as cache:
        base_b = str(cache["model"].item())
    mega = normalize_rows(load_features(mega_path, frame, base_a, check_norm=False))
    miewid = normalize_rows(load_features(miewid_path, frame, base_b, check_norm=False))
    if species_weights:
        if "dataset_key" not in frame:
            raise ValueError("species_weights requires frame loaded via metadata() with dataset_key")
        weights = np.asarray([species_weights.get(s, weight) for s in frame["dataset_key"]])[:, None]
    else:
        weights = np.full((len(frame), 1), weight, dtype=np.float64)
    vectors = normalize_rows(np.concatenate([np.sqrt(weights) * mega,
                                             np.sqrt(1 - weights) * miewid], axis=1))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, image_id=frame["image_id"].to_numpy(dtype=str), embeddings=vectors,
                        model=fusion_model_name(base_a, base_b, weight, species_weights),
                        fusion_weight=weight, species_weights_json=json.dumps(species_weights, sort_keys=True),
                        base_model_a=base_a, base_model_b=base_b,
                        source_sha256_a=file_sha256(mega_path), source_sha256_b=file_sha256(miewid_path),
                        manifest_sha256=manifest_sha256(frame), schema_version="2")
    print(f"Saved {output}")


class LocalPairs(dict):
    """Canonical unordered scores plus cache provenance for required-cache checks."""
    def __init__(self):
        super().__init__()
        self.caches = []


def load_local_pairs(paths, expected_species=None, metric="auto"):
    if not paths:
        return None
    if metric not in {"auto", "matches", "inliers", "inlier_ratio", "coverage"}:
        raise ValueError("Unknown local-match metric")
    pairs = LocalPairs()
    for path in paths:
        with np.load(path, allow_pickle=False) as cache:
            ids = cache["image_id"].astype(str)
            if ids.ndim != 1 or len(set(ids)) != len(ids) or np.any(np.char.str_len(np.char.strip(ids)) == 0):
                raise ValueError("Local cache image_id must be unique and nonempty")
            species = str(cache["species"].item()) if "species" in cache else None
            if species is not None and species not in SPECIES:
                raise ValueError("Unknown local-cache species")
            if expected_species is not None and species != expected_species:
                raise ValueError("Local-cache species does not match expected_species")
            row, col = cache["row"], cache["col"]
            has_geometry = bool(cache["has_geometry"].item()) if "has_geometry" in cache else ("inliers" in cache)
            score_key = ("inliers" if ("inliers" in cache and has_geometry) else "matches") if metric == "auto" else metric
            if score_key not in cache:
                raise ValueError(f"Local cache has no {score_key}")
            for key in ("row", "col", "matches", "inliers", "inlier_ratio", "coverage"):
                if key not in cache:
                    continue
                values = cache[key]
                if values.ndim != 1 or len(values) != len(row) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid local-cache array: {key}")
                if np.any(values < 0):
                    raise ValueError(f"Negative local-cache values: {key}")
                if key in {"inlier_ratio", "coverage"} and np.any(values > 1):
                    raise ValueError(f"Local-cache {key} must be in [0, 1]")
            for indices in (row, col):
                if not np.issubdtype(indices.dtype, np.integer) or np.any(indices >= len(ids)):
                    raise ValueError("Local-cache indices out of bounds or noninteger")
            if "inliers" in cache and "matches" in cache and np.any(cache["inliers"] > cache["matches"]):
                raise ValueError("Local-cache inliers exceed matches")
            if "split_scope" in cache and cache["split_scope"].item() not in {"all", "train", "test"}:
                raise ValueError("Invalid local-cache split_scope")
            for i, j, score in zip(row, col, cache[score_key]):
                if i == j:
                    continue
                key = tuple(sorted((ids[i], ids[j])))
                pairs[key] = max(pairs.get(key, 0.0), float(score))
            source = str(Path(path).resolve())
            if not any(c["path"] == source for c in pairs.caches):
                pairs.caches.append({"path": source, "species": species, "image_id": frozenset(ids),
                                     "source_model": str(cache["source_model"].item()) if "source_model" in cache else None,
                                     "source_features_sha256": str(cache["source_features_sha256"].item()) if "source_features_sha256" in cache else None,
                                     "split_scope": str(cache["split_scope"].item()) if "split_scope" in cache else "all"})
    return pairs


def add_local_scores(similarity, left_ids, right_ids, pairs, alpha, min_matches=25.0, scale_matches=55.0):
    result = np.array(similarity, dtype=float, copy=True)
    if result.shape != (len(left_ids), len(right_ids)) or not np.isfinite(result).all():
        raise ValueError("Invalid local-score similarity matrix")
    if not np.isfinite([alpha, min_matches, scale_matches]).all() or alpha < 0 or min_matches < 0 or scale_matches <= 0:
        raise ValueError("Invalid local-score scale/alpha")
    if len(set(left_ids)) != len(left_ids) or len(set(right_ids)) != len(right_ids):
        raise ValueError("Local-score image IDs must be unique")
    if pairs is None or alpha == 0:
        return result
    canonical = {}
    records = ((a, b, score) for (a, b), score in pairs.items()) if isinstance(pairs, dict) else pairs
    for first, second, score in records:
        if not np.isfinite(score) or score < 0:
            raise ValueError("Invalid local-match score")
        if first != second:
            key = tuple(sorted((str(first), str(second))))
            canonical[key] = max(canonical.get(key, 0.0), float(score))
    left_index = {str(value): i for i, value in enumerate(left_ids)}
    right_index = {str(value): i for i, value in enumerate(right_ids)}
    for (first, second), score in canonical.items():
        bonus = alpha * np.clip((score - min_matches) / scale_matches, 0, 1)
        for a, b in ((first, second), (second, first)):
            if a in left_index and b in right_index:
                i, j = left_index[a], right_index[b]
                result[i, j] = min(1.0, result[i, j] + bonus)
    return result


def center_and_normalize(vectors, mean=None):
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or not len(vectors) or not np.isfinite(vectors).all():
        raise ValueError("Centering requires finite nonempty 2-D vectors")
    mean = vectors.mean(axis=0) if mean is None else np.asarray(mean)
    if mean.shape not in {(vectors.shape[1],), (1, vectors.shape[1])} or not np.isfinite(mean).all():
        raise ValueError("Invalid centering mean")
    return normalize_rows(vectors - mean)


def k_reciprocal_rerank(query, reference=None, k1=15, k2=4, lambda_value=0.3):
    """Symmetric self similarity, or the query/reference block of a joint reranking."""
    if not isinstance(k1, int) or not isinstance(k2, int) or k1 < 1 or k2 < 1:
        raise ValueError("Reranking k1/k2 must be positive integers")
    if not np.isfinite(lambda_value) or not 0 <= lambda_value <= 1:
        raise ValueError("lambda_value must be in [0, 1]")
    nq = len(query)
    vectors = normalize_rows(query if reference is None else np.concatenate([query, reference]))
    n = len(vectors)
    if n == 0:
        return np.empty((nq, 0))
    if n == 1:
        single = np.ones((1, 1), dtype=np.float32)
        return single if reference is None else single[:nq, nq:]
    distance = np.clip((1 - vectors @ vectors.T) / 2, 0, 1)
    np.fill_diagonal(distance, -1)
    rank = np.argsort(distance, axis=1, kind="stable")
    np.fill_diagonal(distance, 0)
    k1, k2 = min(k1, n - 1), min(k2, n)
    reciprocal = []
    for i in range(n):
        forward = rank[i, :k1 + 1]
        reciprocal.append(forward[np.any(rank[forward, :k1 + 1] == i, axis=1)])
    rows, cols, weights = [], [], []
    half = max(1, k1 // 2)
    for i, neighbors in enumerate(reciprocal):
        expanded = set(neighbors.tolist())
        for candidate in neighbors:
            forward = rank[candidate, :half + 1]
            back = forward[np.any(rank[forward, :half + 1] == candidate, axis=1)]
            if len(np.intersect1d(back, neighbors)) >= 2 * len(back) / 3:
                expanded.update(back.tolist())
        expanded = np.asarray(sorted(expanded), dtype=int)
        value = np.exp(-distance[i, expanded])
        value /= value.sum()
        rows.extend([i] * len(expanded)); cols.extend(expanded); weights.extend(value)
    affinity = csr_matrix((weights, (rows, cols)), shape=(n, n))
    if k2 > 1:
        expansion = csr_matrix((np.full(n * k2, 1 / k2),
                                (np.repeat(np.arange(n), k2), rank[:, :k2].ravel())), shape=(n, n))
        affinity = (expansion @ affinity).tocsr()
    inverted = affinity.tocsc()
    jaccard = np.ones((n, n), dtype=np.float32)
    for i in range(n):
        intersection = np.zeros(n)
        for col, weight in zip(affinity[i].indices, affinity[i].data):
            start, end = inverted.indptr[col:col + 2]
            intersection[inverted.indices[start:end]] += np.minimum(weight, inverted.data[start:end])
        jaccard[i] = 1 - intersection / np.maximum(2 - intersection, 1e-12)
    result = np.clip(1 - ((1 - lambda_value) * jaccard + lambda_value * distance), 0, 1)
    result = (result + result.T) / 2
    np.fill_diagonal(result, 1)
    return result if reference is None else result[:nq, nq:]


def hierarchy(vectors, similarity=None):
    if len(vectors) < 2:
        return None
    distances = (squareform(2 * (1 - similarity), checks=False) if similarity is not None
                 else pdist(vectors, metric="cosine"))
    if not np.isfinite(distances).all():
        raise ValueError("Nonfinite clustering distance")
    return linkage(np.maximum(distances, 0), method="average")


def clusters(tree, size, threshold):
    if tree is None:
        return np.ones(size, dtype=int)
    return fcluster(tree, t=2 * (1 - threshold), criterion="distance")


def _neighbor_graph(similarity, threshold, k, high_edges=False):
    scores = np.asarray(similarity, dtype=float)
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1] or not np.isfinite(scores).all():
        raise ValueError("Expected a finite square similarity matrix")
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k < 1:
        raise ValueError("graph_k must be positive")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("cluster threshold must be in [0, 1]")
    n = len(scores)
    if n < 2:
        return csr_matrix((n, n))
    k = min(k, n - 1)
    work = scores.copy()
    np.fill_diagonal(work, -np.inf)
    neighbors = np.argpartition(work, -k, axis=1)[:, -k:]
    rows = np.repeat(np.arange(n), k)
    cols = neighbors.ravel()
    candidates = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    edges = candidates.multiply(candidates.T)
    if high_edges:
        high = coo_matrix((scores[rows, cols] >= threshold + (1 - threshold) / 2,
                           (rows, cols)), shape=(n, n)).tocsr()
        edges = edges.maximum(high.maximum(high.T))
    edges = edges.tocoo()
    values = scores[edges.row, edges.col]
    keep = values >= threshold
    return coo_matrix((values[keep], (edges.row[keep], edges.col[keep])), shape=(n, n)).tocsr()


def graph_clusters(similarity, threshold, k):
    adjacency = _neighbor_graph(similarity, threshold, k)
    if len(similarity) < 2:
        return np.ones(len(similarity), dtype=int)
    # Keep zero-score edges at threshold=0, as in the original boolean graph.
    adjacency.data[:] = 1
    return connected_components(adjacency, directed=False)[1]


def anchored_cw_clusters(similarity, threshold, k, anchor_labels=None, seed=2026, max_iter=30):
    """Weighted CW with fixed known-identity anchors and conflict edge removal."""
    if not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError("max_iter must be >= 1")
    graph = _neighbor_graph(similarity, threshold, k, high_edges=True).tolil()
    n = graph.shape[0]
    anchors = [None] * n if anchor_labels is None else list(anchor_labels)
    if len(anchors) != n:
        raise ValueError("anchor_labels length differs from similarity")
    anchors = [None if a is None or str(a) in {"", "-1", "nan"} else str(a) for a in anchors]
    names = {a: i + n for i, a in enumerate(sorted({a for a in anchors if a is not None}))}
    labels = np.asarray([names[a] if a is not None else i for i, a in enumerate(anchors)])
    for i in range(n):
        for j in list(graph.rows[i]):
            if anchors[i] is not None and anchors[j] is not None and anchors[i] != anchors[j]:
                graph[i, j] = 0
    graph = graph.tocsr(); graph.eliminate_zeros()
    random = np.random.default_rng(seed)
    for _ in range(max_iter):
        changed = False
        for i in random.permutation(n):
            if anchors[i] is not None:
                continue
            start, end = graph.indptr[i:i + 2]
            votes = Counter()
            for j, weight in zip(graph.indices[start:end], graph.data[start:end]):
                votes[labels[j]] += float(weight)
            if not votes:
                continue
            best_score = max(votes.values())
            tied = sorted(label for label, value in votes.items() if value == best_score)
            best = labels[i] if labels[i] in tied else tied[0]
            if best != labels[i]:
                labels[i] = best; changed = True
        if not changed:
            break
    return np.unique(labels, return_inverse=True)[1]


def identity_scores(query, reference, reference_ids, similarities=None, agg="max", top_m=3):
    if agg not in {"max", "topm", "prototype"} or not isinstance(top_m, int) or top_m < 1:
        raise ValueError("Invalid identity aggregation/top_m")
    reference_ids = np.asarray(reference_ids).astype(str)
    if reference_ids.shape != (len(reference),):
        raise ValueError("reference_ids length differs from reference")
    if len(reference) == 0:
        return np.array([], dtype=str), np.empty((len(query), 0))
    similarities = ((query @ reference.T + 1) / 2 if similarities is None else np.asarray(similarities))
    if similarities.shape != (len(query), len(reference)) or not np.isfinite(similarities).all():
        raise ValueError("Invalid reference similarities")
    identities, inverse = np.unique(reference_ids, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    groups = np.split(order, np.cumsum(np.bincount(inverse))[:-1])
    scores = []
    for indices in groups:
        values = similarities[:, indices]
        if agg == "max":
            scores.append(values.max(axis=1))
            continue
        count = min(top_m, len(indices))
        top = np.partition(values, values.shape[1] - count, axis=1)[:, -count:].mean(axis=1)
        if agg == "prototype":
            centroid = reference[indices].mean(axis=0)
            norm = np.linalg.norm(centroid)
            if norm > 0:
                top = (top + (query @ (centroid / norm) + 1) / 2) / 2
        scores.append(top)
    return identities, np.column_stack(scores)


def _confident_anchors(prepared, threshold, margin):
    identities, scores = prepared
    anchors = np.full(len(scores), None, dtype=object)
    if len(identities):
        best = scores.argmax(axis=1)
        first = scores[np.arange(len(scores)), best]
        second = np.partition(scores, -2, axis=1)[:, -2] if len(identities) > 1 else np.zeros(len(scores))
        confident = (first >= threshold) & (first - second >= margin)
        anchors[confident] = identities[best[confident]]
    return anchors


def predict(query, reference, reference_ids, groups, attach_threshold, margin=0.03, prepared=None,
            agg="max", top_m=3, split_conflicts=False, diagnostics=None):
    """Attach clusters; optionally split conflicting confident identity anchors first."""
    if not np.isfinite([attach_threshold, margin]).all() or not 0 <= attach_threshold <= 1 or not 0 <= margin <= 1:
        raise ValueError("Invalid attachment threshold/margin")
    groups = np.asarray(groups)
    if groups.shape != (len(query),):
        raise ValueError("groups length differs from query")
    prepared = identity_scores(query, reference, reference_ids, agg=agg, top_m=top_m) if prepared is None else prepared
    identities, scores = prepared
    if scores.shape != (len(query), len(identities)) or not np.isfinite(scores).all():
        raise ValueError("Invalid prepared identity scores")
    anchors = _confident_anchors(prepared, attach_threshold, margin)
    refined = groups.astype(str).astype(object)
    if split_conflicts:
        for group in np.unique(groups):
            indices = np.flatnonzero(groups == group)
            known = sorted({a for a in anchors[indices] if a is not None})
            if len(known) > 1:
                # Uncertain images stay separate instead of being forced into either known identity.
                for i in indices:
                    refined[i] = json.dumps([str(group), anchors[i]])
    result = np.asarray([f"new:{g}" for g in refined], dtype=object)
    if len(identities):
        for group in np.unique(refined):
            mask = refined == group
            median = np.median(scores[mask], axis=0)
            best = int(median.argmax())
            runner = np.partition(median, -2)[-2] if len(median) > 1 else 0.0
            if median[best] >= attach_threshold and median[best] - runner >= margin:
                result[mask] = f"known:{identities[best]}"
    if diagnostics is not None:
        diagnostics.update(pre_anchor_labels=groups.copy(), split_labels=refined.copy(),
                           post_anchor_labels=result.copy(), anchor_labels=anchors.copy())
    return result


DEFAULTS = {
    "cluster_method": "average", "graph_k": 10, "cluster_threshold": 0.8,
    "attach_threshold": 0.8, "attach_margin": 0.03, "attach_agg": "max", "attach_top_m": 3,
    "local_alpha": 0.0, "local_min_matches": 25.0, "local_scale_matches": 55.0,
    "rerank": False, "center": False, "split_conflicts": False, "required_local_caches": [],
}


def _species_config(experiment, species):
    result = {key: experiment.get(key, value) for key, value in DEFAULTS.items()}
    result.update({key: value for key, value in experiment["species"][species].items() if key in DEFAULTS})
    # v1 average-linkage reports used null for the unused graph_k field.
    if result["graph_k"] is None and str(experiment.get("schema_version", "1")) == "1" and result["cluster_method"] == "average":
        result["graph_k"] = 10
    return result


def validate_config_schema(experiment):
    if not isinstance(experiment, dict) or not isinstance(experiment.get("species"), dict):
        raise ValueError("Config must contain a species mapping")
    if str(experiment.get("schema_version", "1")) not in {"1", "2"}:
        raise ValueError("Unsupported config schema_version")
    if set(experiment["species"]) != set(SPECIES):
        raise ValueError("Config species must cover exactly the four supported species")
    scopes = [experiment] + list(experiment["species"].values())
    for scope in scopes:
        if not isinstance(scope, dict):
            raise ValueError("Each species config must be an object")
        for key in ("required_local_caches", "local_caches"):
            if key in scope and (not isinstance(scope[key], list) or
                                 any(not isinstance(p, str) or not p for p in scope[key])):
                raise ValueError(f"{key} must be a list of nonempty cache paths")
        if "cluster_method" in scope and scope["cluster_method"] not in {"average", "graph", "anchored_cw"}:
            raise ValueError("Unknown cluster_method")
    for species in SPECIES:
        if "cluster_threshold" not in experiment["species"][species] and "cluster_threshold" not in experiment:
            raise ValueError(f"Missing cluster_threshold for {species}")
    configurations = [("global", {key: experiment.get(key, value) for key, value in DEFAULTS.items()})]
    configurations += [(species, _species_config(experiment, species)) for species in SPECIES]
    for species, options in configurations:
        if options["graph_k"] is None and str(experiment.get("schema_version", "1")) == "1" and options["cluster_method"] == "average":
            options["graph_k"] = 10
        for key in ("cluster_threshold", "attach_threshold", "attach_margin", "local_alpha"):
            value = options[key]
            if value is None and key == "attach_threshold":
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{species}: {key} must be in [0, 1]")
        for key in ("graph_k", "attach_top_m"):
            if isinstance(options[key], bool) or not isinstance(options[key], int) or options[key] < 1:
                raise ValueError(f"{species}: {key} must be a positive integer")
        for key in ("local_min_matches", "local_scale_matches"):
            value = options[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0 or (key == "local_scale_matches" and value == 0):
                raise ValueError(f"{species}: invalid {key}")
        if options["attach_agg"] not in {"max", "topm", "prototype"}:
            raise ValueError(f"{species}: invalid attach_agg")
        for key in ("center", "split_conflicts"):
            if not isinstance(options[key], bool):
                raise ValueError(f"{key} must be boolean")
        rerank = options["rerank"]
        if not isinstance(rerank, (bool, dict)):
            raise ValueError("rerank must be boolean or a parameter mapping")
        if isinstance(rerank, dict):
            if set(rerank) - {"k1", "k2", "lambda_value"}:
                raise ValueError("Unknown rerank parameter")
            for key in ("k1", "k2"):
                if key in rerank and (isinstance(rerank[key], bool) or not isinstance(rerank[key], int) or rerank[key] < 1):
                    raise ValueError(f"rerank {key} must be positive")
            value = rerank.get("lambda_value", 0.3)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("rerank lambda_value must be in [0, 1]")
    return experiment


def _check_local_caches(experiment, local_pairs, frame):
    provenance = getattr(local_pairs, "caches", [])
    species_by_id = dict(zip(frame["image_id"].astype(str), frame["dataset_key"]))
    for cache in provenance:
        actual = {species_by_id.get(i) for i in cache["image_id"]}
        if None in actual or (cache["species"] is not None and actual - {cache["species"]}):
            raise ValueError("Local-cache IDs do not belong to its declared metadata species")
        if cache["source_model"] is not None and "model" in experiment and cache["source_model"] != experiment["model"]:
            raise ValueError("Local-cache source_model differs from config")
    for species in SPECIES:
        options = _species_config(experiment, species)
        required = list(experiment.get("required_local_caches", []))
        required += experiment.get("local_caches", [])
        required += experiment["species"][species].get("required_local_caches", [])
        required += experiment["species"][species].get("local_caches", [])
        for name in required:
            matches = [c for c in provenance if c["path"] == str(Path(name).resolve()) or
                       (Path(name).name == name and Path(c["path"]).name == name)]
            if len(matches) != 1:
                raise ValueError(f"Missing or ambiguous required local cache: {name}")
            if name in experiment["species"][species].get("required_local_caches", []) + experiment["species"][species].get("local_caches", []):
                if matches[0]["species"] != species:
                    raise ValueError(f"Required local cache species mismatch: {name}")
        if options["local_alpha"] > 0:
            ids = set(frame.loc[frame["dataset_key"] == species, "image_id"].astype(str))
            covered = any(c["species"] == species or bool(c["image_id"] & ids) for c in provenance)
            if provenance and not covered and experiment["species"][species].get("local_alpha", 0) > 0:
                raise ValueError(f"Missing local cache for {species}")
            if local_pairs is None:
                raise ValueError(f"{species} requires --local-cache")


def _prepare_case(query, reference, reference_ids, query_ids, reference_image_ids, options,
                  local_pairs=None, center_mean=None):
    query, reference = np.asarray(query), np.asarray(reference)
    if options["center"]:
        if center_mean is None:
            # With no training references, centering is explicitly transductive and label-free.
            pool = reference if len(reference) else query
            if not len(pool):
                raise ValueError("Centering needs a nonempty training/calibration/query pool")
            center_mean = pool.mean(axis=0)
        query = center_and_normalize(query, center_mean) if len(query) else query.copy()
        reference = center_and_normalize(reference, center_mean) if len(reference) else reference.copy()
    if options["rerank"] is not False:
        parameters = options["rerank"] if isinstance(options["rerank"], dict) else {}
        full = k_reciprocal_rerank(np.concatenate([query, reference]), **parameters)
        pair_similarity, reference_similarity = full[:len(query), :len(query)], full[:len(query), len(query):]
    else:
        pair_similarity = np.clip((query @ query.T + 1) / 2, 0, 1)
        reference_similarity = np.clip((query @ reference.T + 1) / 2, 0, 1)
    local_options = (options["local_alpha"], options["local_min_matches"], options["local_scale_matches"])
    pair_similarity = add_local_scores(pair_similarity, query_ids, query_ids, local_pairs, *local_options)
    reference_similarity = add_local_scores(reference_similarity, query_ids, reference_image_ids, local_pairs, *local_options)
    prepared = identity_scores(query, reference, reference_ids, reference_similarity,
                               options["attach_agg"], options["attach_top_m"])
    return {"query": query, "reference": reference, "reference_ids": np.asarray(reference_ids).astype(str),
            "pair_similarity": pair_similarity, "identity_scores": prepared,
            "tree": hierarchy(query, pair_similarity) if options["cluster_method"] == "average" else None,
            "cluster_cache": {}}


def case_clusters(case, threshold, method, k, anchor_labels=None):
    key = (threshold, method, k, None if anchor_labels is None else tuple(anchor_labels))
    if key not in case["cluster_cache"]:
        if method == "graph":
            groups = graph_clusters(case["pair_similarity"], threshold, k)
        elif method == "anchored_cw":
            groups = anchored_cw_clusters(case["pair_similarity"], threshold, k, anchor_labels)
        elif method == "average":
            tree = case.get("tree")
            if tree is None:
                tree = hierarchy(case["query"], case["pair_similarity"])
            groups = clusters(tree, len(case["query"]), threshold)
        else:
            raise ValueError("Unknown cluster_method")
        case["cluster_cache"][key] = groups
    return case["cluster_cache"][key]


def _run_case(case, options):
    threshold = options["attach_threshold"]
    anchors = (_confident_anchors(case["identity_scores"], threshold, options["attach_margin"])
               if threshold is not None else None)
    groups = case_clusters(case, options["cluster_threshold"], options["cluster_method"],
                           options["graph_k"], anchors if options["cluster_method"] == "anchored_cw" else None)
    diagnostics = {}
    if threshold is None:
        labels = np.asarray([f"new:{g}" for g in groups], dtype=object)
        diagnostics.update(pre_anchor_labels=groups.copy(), post_anchor_labels=labels.copy())
    else:
        labels = predict(case["query"], case["reference"], case["reference_ids"], groups, threshold,
                         options["attach_margin"], case["identity_scores"], options["attach_agg"],
                         options["attach_top_m"], options["split_conflicts"], diagnostics)
    return groups, labels, diagnostics


def validation_case(frame, vectors, random, method, local_pairs=None, local_alpha=0,
                    options=None, center_mean=None, query_size=None):
    """Partition one identity-disjoint pool; never borrow references from another pool."""
    names = frame["identity"].astype(str).to_numpy()
    unique, counts = np.unique(names, return_counts=True)
    eligible = unique[counts >= 2].copy()
    random.shuffle(eligible)
    known = set(eligible[:max(1, int(len(eligible) * 0.6))])
    reference_indices, query_indices = [], []
    for name in unique:
        indices = np.flatnonzero(names == name)
        random.shuffle(indices)
        if name in known:
            cut = max(1, len(indices) // 2)
            reference_indices.extend(indices[:cut]); query_indices.extend(indices[cut:])
        else:
            query_indices.extend(indices)
    query_indices = np.asarray(query_indices, dtype=int)
    reference_indices = np.asarray(reference_indices, dtype=int)
    if query_size is not None:
        if query_size < 1:
            raise ValueError("query_size must be positive")
        if len(query_indices) > query_size:
            query_indices = np.sort(random.choice(query_indices, query_size, replace=False))
    options = dict(DEFAULTS, cluster_method=method, local_alpha=local_alpha) if options is None else options
    image_ids = frame["image_id"].astype(str).to_numpy()
    case = _prepare_case(vectors[query_indices], vectors[reference_indices], names[reference_indices],
                         image_ids[query_indices], image_ids[reference_indices], options, local_pairs, center_mean)
    case["truth"] = names[query_indices]
    case["query_ids"] = image_ids[query_indices]
    case["reference_image_ids"] = image_ids[reference_indices]
    case["requested_queries"] = query_size
    return case


def evaluate(case, cluster_threshold, attach_threshold, method, k, options=None):
    options = dict(DEFAULTS) if options is None else dict(options)
    options.update(cluster_threshold=cluster_threshold, attach_threshold=attach_threshold,
                   cluster_method=method, graph_k=k)
    return float(adjusted_rand_score(case["truth"], _run_case(case, options)[1]))


def pair_errors(truth, labels):
    def pairs(counts):
        return sum(size * (size - 1) // 2 for size in counts.values())
    true_pairs = pairs(Counter(truth))
    predicted_pairs = pairs(Counter(labels))
    correct_pairs = pairs(Counter(zip(truth, labels)))
    return {"false_merge_pairs": predicted_pairs - correct_pairs,
            "false_split_pairs": true_pairs - correct_pairs}


def _case_metrics(case, options):
    groups, labels, diagnostics = _run_case(case, options)
    truth = case["truth"]
    result = {"holdout_ari": float(adjusted_rand_score(truth, labels)),
              "pre_anchor_ari": float(adjusted_rand_score(truth, groups)),
              "holdout_queries": len(truth), "holdout_predicted_clusters": len(set(labels)),
              "requested_queries": case.get("requested_queries"),
              "query_size_matched": case.get("requested_queries") in (None, len(truth))}
    for prefix, prediction in (("pre_anchor_", groups), ("post_anchor_", labels)):
        result.update({prefix + key: value for key, value in pair_errors(truth, prediction).items()})
    result.update(pair_errors(truth, labels))
    known = np.isin(truth, case["reference_ids"])
    attached = np.asarray([str(label).startswith("known:") for label in labels])
    correct = labels == np.char.add("known:", truth.astype(str))
    result["known_attach_accuracy"] = float(correct[known].mean()) if known.any() else None
    result["wrong_known_attach_rate"] = float((attached & ~correct)[known].mean()) if known.any() else None
    result["novel_false_attach_rate"] = float(attached[~known].mean()) if (~known).any() else None
    identities, scores = case["identity_scores"]
    ranking = np.argsort(-scores, axis=1, kind="stable")
    for k in (1, 5):
        hit = np.any(identities[ranking[:, :k]] == truth[:, None], axis=1)
        result[f"recall_at_{k}"] = float(hit[known].mean()) if known.any() else None
    # Lists make the before/after association auditable in the JSON report.
def _case_metrics(case, options, include_predictions=False):
    groups, labels, diagnostics = _run_case(case, options)
    truth = case["truth"]
    result = {"holdout_ari": float(adjusted_rand_score(truth, labels)),
              "pre_anchor_ari": float(adjusted_rand_score(truth, groups)),
              "holdout_queries": len(truth), "holdout_predicted_clusters": len(set(labels)),
              "requested_queries": case.get("requested_queries"),
              "query_size_matched": case.get("requested_queries") in (None, len(truth))}
    for prefix, prediction in (("pre_anchor_", groups), ("post_anchor_", labels)):
        result.update({prefix + key: value for key, value in pair_errors(truth, prediction).items()})
    result.update(pair_errors(truth, labels))
    known = np.isin(truth, case["reference_ids"])
    attached = np.asarray([str(label).startswith("known:") for label in labels])
    correct = labels == np.char.add("known:", truth.astype(str))
    result["known_attach_accuracy"] = float(correct[known].mean()) if known.any() else None
    result["wrong_known_attach_rate"] = float((attached & ~correct)[known].mean()) if known.any() else None
    result["novel_false_attach_rate"] = float(attached[~known].mean()) if (~known).any() else None
    identities, scores = case["identity_scores"]
    ranking = np.argsort(-scores, axis=1, kind="stable")
    for k in (1, 5):
        hit = np.any(identities[ranking[:, :k]] == truth[:, None], axis=1)
        result[f"recall_at_{k}"] = float(hit[known].mean()) if known.any() else None
    if include_predictions:
        result["query_image_id"] = case.get("query_ids", np.arange(len(truth))).tolist()
        result["pre_anchor_labels"] = diagnostics["pre_anchor_labels"].tolist()
        result["post_anchor_labels"] = labels.tolist()
    return result, labels


def select_unsupervised_threshold(pair_similarity, thresholds=None, min_singleton_ratio=0.05,
                                  max_singleton_ratio=0.95, max_largest_cluster_ratio=0.25,
                                  cluster_method="average", graph_k=10, allow_fallback=False):
    """Select a stable nondegenerate plateau without consulting identity labels."""
    similarity = np.asarray(pair_similarity, dtype=float)
    if similarity.ndim != 2 or similarity.shape[0] != similarity.shape[1] or not np.isfinite(similarity).all():
        raise ValueError("Expected finite square similarities")
    if not np.allclose(similarity, similarity.T, atol=1e-6) or np.any((similarity < 0) | (similarity > 1)):
        raise ValueError("Unsupervised similarity must be symmetric and in [0, 1]")
    if not 0 <= min_singleton_ratio <= max_singleton_ratio <= 1 or not 0 < max_largest_cluster_ratio <= 1:
        raise ValueError("Invalid cluster-ratio bounds")
    if cluster_method not in {"average", "graph", "anchored_cw"}:
        raise ValueError("Unknown cluster_method")
    if thresholds is None:
        indices = np.unique(np.linspace(0, max(0, len(similarity) - 1), min(512, len(similarity)), dtype=int))
        sample = similarity[np.ix_(indices, indices)]
        off_diagonal = sample[np.triu_indices(len(sample), 1)]
        quantiles = np.quantile(off_diagonal, np.linspace(0.01, 0.99, 40)) if len(off_diagonal) else []
        thresholds = np.concatenate([np.arange(0.55, 0.976, 0.005), quantiles])
    thresholds = np.asarray(list(thresholds), dtype=float)
    if thresholds.ndim != 1 or not len(thresholds) or not np.isfinite(thresholds).all() or np.any((thresholds < 0) | (thresholds > 1)):
        raise ValueError("Invalid threshold candidates")
    thresholds = np.unique(thresholds)
    n = len(similarity)
    if n < 2:
        raise ValueError("Unsupervised threshold selection needs at least two images")
    tree = hierarchy(np.empty((n, 0)), similarity) if cluster_method == "average" else None
    labelings, valid, nontrivial = [], [], []
    for threshold in thresholds:
        if cluster_method == "average":
            labels = clusters(tree, n, threshold)
        elif cluster_method == "graph":
            labels = graph_clusters(similarity, threshold, graph_k)
        else:
            labels = anchored_cw_clusters(similarity, threshold, graph_k)
        sizes = np.unique(labels, return_counts=True)[1]
        singleton = np.sum(sizes == 1) / n
        labelings.append(labels)
        is_nontrivial = 1 < len(sizes) < n
        nontrivial.append(is_nontrivial)
        valid.append(min_singleton_ratio <= singleton <= max_singleton_ratio and
                     sizes.max() / n <= max_largest_cluster_ratio and is_nontrivial)
    active = valid
    if not any(active):
        if not allow_fallback:
            raise ValueError("No nondegenerate unsupervised threshold satisfies cluster-ratio bounds")
        active = nontrivial if any(nontrivial) else [True] * len(thresholds)
    stability = []
    for i, labels in enumerate(labelings):
        neighbors = [j for j in (i - 1, i + 1) if 0 <= j < len(thresholds)]
        stability.append(np.mean([adjusted_rand_score(labels, labelings[j]) for j in neighbors]) if neighbors else 1.0)
    best = max(stability[i] for i in range(len(thresholds)) if active[i])
    candidates = [i for i in range(len(thresholds)) if active[i] and stability[i] >= best - 0.01]
    # Prefer the longest contiguous stability plateau, then its midpoint.
    runs = np.split(np.asarray(candidates), np.flatnonzero(np.diff(candidates) > 1) + 1)
    run = max(runs, key=lambda r: (len(r), float(np.mean(np.asarray(stability)[r])), -int(r[0])))
    return float(thresholds[run[len(run) // 2]])


def _select_plateau_pair(cal_scores, candidates):
    """Select the most stable threshold pair within 0.01 ARI of the calibration optimum."""
    cal_scores = np.asarray(cal_scores, dtype=float)
    if cal_scores.ndim == 1:
        summary = cal_scores
        worst = cal_scores
    else:
        summary = np.median(cal_scores, axis=0)
        worst = cal_scores.min(axis=0)
    plateau = np.flatnonzero(summary >= summary.max() - 0.01)
    midpoint = np.median(np.asarray(candidates)[plateau], axis=0)
    best = max(plateau, key=lambda i: (float(worst[i]),
                                       -float(np.linalg.norm(np.asarray(candidates[i]) - midpoint)), -int(i)))
    return candidates[best], int(best)


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def validate(frame, vectors, output, seed, model_name, method, graph_k, local_pairs=None, local_alpha=0,
             seeds=None, export_config=None, match_test_size=False, experiment=None, include_predictions=False):
    seeds = [seed] if seeds is None else ([int(s) for s in seeds.split(",")] if isinstance(seeds, str) else list(seeds))
    if not seeds or len(set(seeds)) != len(seeds) or any(not isinstance(s, (int, np.integer)) for s in seeds):
        raise ValueError("seeds must be a nonempty list of distinct integers")
    if experiment is None:
        experiment = {"schema_version": 2, "model": model_name, "cluster_method": method,
                      "graph_k": graph_k, "local_alpha": local_alpha if local_pairs is not None else 0,
                      "species": {s: {"cluster_threshold": 0.8, "attach_threshold": None if s == SPECIES[-1] else 0.8}
                                  for s in SPECIES}}
    validate_config_schema(experiment)
    if experiment.get("model", model_name) != model_name:
        raise ValueError("Config and features refer to different models")
    _check_local_caches(experiment, local_pairs, frame)
    clean = {"schema_version": 2, "model": model_name,
             "species": {s: _species_config(experiment, s) for s in SPECIES}}
    for key in ("required_local_caches", "local_caches"):
        if key in experiment:
            clean[key] = list(experiment[key])
        for s in SPECIES:
            if key in experiment["species"][s]:
                clean["species"][s][key] = list(experiment["species"][s][key])
    if getattr(local_pairs, "caches", None):
        # Store portable cache basenames rather than absolute local host paths.
        clean["required_local_caches"] = sorted(set(clean.get("required_local_caches", [])) |
                                                 {Path(c["path"]).name for c in local_pairs.caches})
    report = {"schema_version": 2, "seed": int(seed), "seeds": [int(s) for s in seeds], "model": model_name,
              "cluster_method": method, "graph_k": graph_k, "species": {}, "per_seed": []}
    cases = {}
    per_seed_options = {s: [] for s in SPECIES[:-1]}
    per_seed_cal_scores = {s: [] for s in SPECIES[:-1]}
    positions = {value: i for i, value in enumerate(frame["image_id"].astype(str))}
    candidates = [(round(float(c), 3), round(float(a), 3))
                  for c in np.arange(0.55, 0.951, 0.025) for a in np.arange(0.65, 0.951, 0.05)]
    for species in SPECIES[:-1]:
        subset = frame[(frame["dataset_key"] == species) & (frame["split"] == "train") & frame["identity"].notna()]
        identities = subset["identity"].astype(str).unique()
        if len(identities) < 8:
            raise ValueError(f"Need at least eight identities to validate {species}")
        base_options = clean["species"][species]
        species_cases = []
        metrics = []
        for current_seed in seeds:
            random = np.random.default_rng(current_seed)
            ids = identities.copy(); random.shuffle(ids)
            cut = min(len(ids) - 2, max(4, int(len(ids) * 0.75)))
            calibration = subset[subset["identity"].astype(str).isin(ids[:cut])]
            holdout = subset[subset["identity"].astype(str).isin(ids[cut:])]
            cal_vectors = vectors[[positions[i] for i in calibration["image_id"]]]
            hold_vectors = vectors[[positions[i] for i in holdout["image_id"]]]
            mean = cal_vectors.mean(axis=0) if base_options["center"] else None
            target = int(((frame["dataset_key"] == species) & (frame["split"] == "test")).sum()) if match_test_size else None
            if target == 0:
                raise ValueError(f"No test query size for {species}")
            cal_case = validation_case(calibration, cal_vectors, random, base_options["cluster_method"], local_pairs,
                                       options=base_options, center_mean=mean, query_size=target)
            hold_case = validation_case(holdout, hold_vectors, random, base_options["cluster_method"], local_pairs,
                                        options=base_options, center_mean=mean, query_size=target)
            # Tune strictly on THIS seed's calibration pool to prevent cross-seed holdout leakage.
            seed_scores = np.asarray([evaluate(cal_case, c, a, base_options["cluster_method"],
                                               base_options["graph_k"], base_options)
                                      for c, a in candidates], dtype=float)
            (best_c, best_a), best_idx = _select_plateau_pair(seed_scores, candidates)
            seed_opt = dict(base_options, cluster_threshold=best_c, attach_threshold=best_a)
            per_seed_options[species].append(seed_opt)
            per_seed_cal_scores[species].append(seed_scores)
            species_cases.append((cal_case, hold_case))
            result, _ = _case_metrics(hold_case, seed_opt, include_predictions=include_predictions)
            result["cluster_threshold"] = best_c
            result["attach_threshold"] = best_a
            result["calibration_ari"] = float(seed_scores[best_idx])
            result["calibration_queries"] = len(cal_case["query"])
            metrics.append(result)
        # Aggregate deployment thresholds across all calibration pools AFTER unbiased per-seed holdout evaluation.
        (deploy_c, deploy_a), _ = _select_plateau_pair(np.asarray(per_seed_cal_scores[species]), candidates)
        base_options.update(cluster_threshold=deploy_c, attach_threshold=deploy_a)
        cases[species] = species_cases
        numeric_keys = [key for key in metrics[0]
                        if key not in {"query_image_id", "pre_anchor_labels", "post_anchor_labels", "query_size_matched"}]
        summary_stats = {}
        for key in numeric_keys:
            vals = [m[key] for m in metrics if m[key] is not None]
            summary_stats[key] = float(np.mean(vals)) if vals else None
            if len(vals) > 1 and key == "holdout_ari":
                summary_stats["holdout_ari_std"] = float(np.std(vals, ddof=1))
        report["species"][species] = dict(base_options, **summary_stats)
        report["species"][species]["deployed_cluster_threshold"] = deploy_c
        report["species"][species]["deployed_attach_threshold"] = deploy_a
        report["species"][species]["query_size_matched"] = all(m["query_size_matched"] for m in metrics)
        print(species, "holdout_ari", report["species"][species]["holdout_ari"], flush=True)
    for i, current_seed in enumerate(seeds):
        pooled_truth, pooled_prediction, seed_species = [], [], {}
        for species in SPECIES[:-1]:
            hold = cases[species][i][1]
            seed_opt = per_seed_options[species][i]
            metrics, labels = _case_metrics(hold, seed_opt, include_predictions=include_predictions)
            metrics["cluster_threshold"] = seed_opt["cluster_threshold"]
            metrics["attach_threshold"] = seed_opt["attach_threshold"]
            seed_species[species] = metrics
            pooled_truth.extend(f"{species}:{v}" for v in hold["truth"])
            pooled_prediction.extend(f"{species}:{v}" for v in labels)
        report["per_seed"].append({"seed": int(current_seed), "species": seed_species,
                                   "macro_holdout_ari_three_species": float(np.mean([m["holdout_ari"] for m in seed_species.values()])),
                                   "pooled_holdout_ari_three_species": float(adjusted_rand_score(pooled_truth, pooled_prediction))})
    for key in ("macro_holdout_ari_three_species", "pooled_holdout_ari_three_species"):
        vals = [r[key] for r in report["per_seed"]]
        report[key] = float(np.mean(vals))
        if len(vals) > 1:
            report[f"{key}_std"] = float(np.std(vals, ddof=1))
    # THL selection sees no identity labels, including when labels exist in a private dataset.
    species = SPECIES[-1]
    test = frame[(frame["dataset_key"] == species) & (frame["split"] == "test")]
    if len(test) < 2:
        test = frame[frame["dataset_key"] == species]
    if len(test) < 2:
        raise ValueError("THL unsupervised calibration needs at least two images")
    query = vectors[[positions[i] for i in test["image_id"]]]
    options = clean["species"][species]
    train = frame[(frame["dataset_key"] == species) & (frame["split"] == "train")]
    mean = vectors[[positions[i] for i in train["image_id"]]].mean(axis=0) if len(train) and options["center"] else None
    case = _prepare_case(query, query[:0], np.array([], dtype=str), test["image_id"].to_numpy(dtype=str), [],
                         options, local_pairs, mean)
    try:
        options["cluster_threshold"] = select_unsupervised_threshold(
            case["pair_similarity"], cluster_method=options["cluster_method"], graph_k=options["graph_k"])
        thl_source = "unsupervised_plateau"
    except ValueError:
        options["cluster_threshold"] = select_unsupervised_threshold(
            case["pair_similarity"], cluster_method=options["cluster_method"], graph_k=options["graph_k"],
            allow_fallback=True)
        thl_source = "unsupervised_fallback"
    options["attach_threshold"] = None
    report["species"][species] = dict(options, threshold_source=thl_source, holdout_ari=None)
    validate_config_schema(clean)
    # Keep v1 --config usable as submission input while keeping --export-config metric-free.
    for key in ("required_local_caches", "local_caches"):
        if key in clean:
            report[key] = clean[key]
    _write_json(output, report)
    if export_config is not None:
        _write_json(export_config, clean)
    print(f"Saved {output}")
    return report


def submit(root, frame, vectors, config_path, output, local_pairs=None):
    experiment = validate_config_schema(json.loads(Path(config_path).read_text()))
    _check_local_caches(experiment, local_pairs, frame)
    positions = {value: i for i, value in enumerate(frame["image_id"].astype(str))}
    predictions = {}
    for species in SPECIES:
        test = frame[(frame["dataset_key"] == species) & (frame["split"] == "test")]
        train = frame[(frame["dataset_key"] == species) & (frame["split"] == "train") & frame["identity"].notna()]
        if test.empty:
            raise ValueError(f"No test images for {species}")
        query = vectors[[positions[i] for i in test["image_id"]]]
        reference = vectors[[positions[i] for i in train["image_id"]]]
        options = _species_config(experiment, species)
        calibration = frame[(frame["dataset_key"] == species) & (frame["split"] == "train")]
        mean = (vectors[[positions[i] for i in calibration["image_id"]]].mean(axis=0)
                if options["center"] and len(calibration) else None)
        case = _prepare_case(query, reference, train["identity"].to_numpy(dtype=str),
                             test["image_id"].to_numpy(dtype=str), train["image_id"].to_numpy(dtype=str),
                             options, local_pairs, mean)
        _, labels, _ = _run_case(case, options)
        numbering = {label: i for i, label in enumerate(dict.fromkeys(labels))}
        for image_id, label in zip(test["image_id"], labels):
            predictions[str(image_id)] = f"cluster_{species}_{numbering[label]}"
        print(f"{species}: {len(test)} images, {len(numbering)} clusters", flush=True)
    sample = pd.read_csv(Path(root) / "sample_submission.csv", dtype={"image_id": str})
    if list(sample.columns) != ["image_id", "cluster"]:
        raise ValueError("Unexpected sample submission columns")
    ids = sample["image_id"].astype(str)
    if ids.duplicated().any() or len(ids) != len(predictions) or set(ids) != set(predictions):
        raise ValueError("Prediction image IDs differ from sample submission")
    sample["cluster"] = ids.map(predictions)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(output, index=False)
    print(f"Saved {output}")


def simulate_unsupervised(frame, vectors, output, species=None, thresholds=None):
    report = {"schema_version": 2, "species": {}}
    for name in ([species] if species else SPECIES):
        if name not in SPECIES:
            raise ValueError("Unknown species")
        subset = frame[(frame["dataset_key"] == name) & (frame["split"] == "train") & frame["identity"].notna()]
        if len(subset) < 2:
            subset = frame[(frame["dataset_key"] == name) & (frame["split"] == "test")]
        if len(subset) < 2:
            raise ValueError(f"Need at least two images for {name}")
        positions = {value: i for i, value in enumerate(frame["image_id"])}
        query = vectors[[positions[i] for i in subset["image_id"]]]
        pair = np.clip((query @ query.T + 1) / 2, 0, 1)
        try:
            threshold = select_unsupervised_threshold(pair, thresholds)
            source = "unsupervised_plateau"
        except ValueError:
            threshold = select_unsupervised_threshold(pair, thresholds, allow_fallback=True)
            source = "unsupervised_fallback"
        groups = clusters(hierarchy(query, pair), len(query), threshold)
        result = {"cluster_threshold": threshold, "threshold_source": source,
                  "queries": len(query), "clusters": len(set(groups))}
        # Labels are first accessed after the threshold has been frozen.
        if subset["identity"].notna().all():
            truth = subset["identity"].astype(str).to_numpy()
            result.update(transfer_ari=float(adjusted_rand_score(truth, groups)), **pair_errors(truth, groups))
        report["species"][name] = result
    _write_json(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["features", "validate", "submit", "simulate-unsupervised"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--features", type=Path, default=Path("features.npz"))
    parser.add_argument("--config", type=Path, default=Path("results/baseline.json"))
    parser.add_argument("--input-config", type=Path, help="Optional per-species validation settings")
    parser.add_argument("--export-config", type=Path)
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--seeds", help="Comma-separated validation split seeds")
    parser.add_argument("--match-test-size", action="store_true")
    parser.add_argument("--model", choices=["mega", "mega-l384", "miewid", "fusion"], default="mega")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--preprocess", choices=["default", "letterbox"], default="default")
    parser.add_argument("--crops", type=Path)
    parser.add_argument("--fusion-weight", type=float, default=0.5)
    parser.add_argument("--species-weights", type=Path, help="JSON species-to-fusion-weight mapping")
    parser.add_argument("--mega-features", type=Path, default=Path("features.npz"))
    parser.add_argument("--miewid-features", type=Path, default=Path("miewid_features.npz"))
    parser.add_argument("--cluster-method", choices=["average", "graph", "anchored_cw"], default="average")
    parser.add_argument("--graph-k", type=int, default=10)
    parser.add_argument("--local-cache", type=Path, action="append")
    parser.add_argument("--local-alpha", type=float, default=0.12)
    parser.add_argument("--local-min-matches", type=float, default=25.0)
    parser.add_argument("--local-scale-matches", type=float, default=55.0)
    parser.add_argument("--attach-margin", type=float, default=0.03)
    parser.add_argument("--attach-agg", choices=["max", "topm", "prototype"], default="max")
    parser.add_argument("--attach-top-m", type=int, default=3)
    parser.add_argument("--split-conflicts", action="store_true")
    parser.add_argument("--center", action="store_true")
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--species", choices=SPECIES)
    args = parser.parse_args()
    frame = metadata(args.data)
    species_weights = json.loads(args.species_weights.read_text()) if args.species_weights else None
    model_name = {"mega": MODEL, "mega-l384": MEGA_L384, "miewid": MIEWID}.get(args.model)
    if args.command == "features":
        if args.model == "fusion":
            fuse_features(frame, args.mega_features, args.miewid_features, args.features,
                          args.fusion_weight, species_weights)
        else:
            features(args.data, frame, args.features, args.batch_size, model_name,
                     args.device, args.preprocess, args.crops)
        return
    vectors = load_features(args.features, frame, model_name,
                            args.fusion_weight if args.model == "fusion" else None)
    if args.model == "fusion":
        with np.load(args.features) as cache:
            model_name = str(cache["model"].item())
            if not model_name.startswith("fusion-"):
                raise ValueError("--model fusion requires a fusion feature cache")
            if species_weights is not None and ("species_weights_json" not in cache or
                                                json.loads(cache["species_weights_json"].item()) != species_weights):
                raise ValueError("Fusion species weights differ from feature cache")
    pairs = load_local_pairs(args.local_cache)
    if pairs is not None and any(c["source_features_sha256"] for c in pairs.caches):
        source_hash = file_sha256(args.features)
        if any(c["source_features_sha256"] not in (None, source_hash) for c in pairs.caches):
            raise ValueError("Local-cache source_features_sha256 differs from --features")
    if args.command == "validate":
        experiment = (json.loads(args.input_config.read_text()) if args.input_config else
                      {"schema_version": 2, "model": model_name, "cluster_method": args.cluster_method,
                       "graph_k": args.graph_k, "local_alpha": args.local_alpha if pairs is not None else 0,
                       "local_min_matches": args.local_min_matches, "local_scale_matches": args.local_scale_matches,
                       "attach_margin": args.attach_margin, "attach_agg": args.attach_agg,
                       "attach_top_m": args.attach_top_m, "split_conflicts": args.split_conflicts,
                       "center": args.center, "rerank": args.rerank,
                       "species": {s: {"cluster_threshold": 0.8,
                                       "cluster_method": "average" if s == SPECIES[-1] else args.cluster_method,
                                       "attach_threshold": None if s == SPECIES[-1] else 0.8} for s in SPECIES}})
        validate(frame, vectors, args.config, args.seed, model_name, args.cluster_method, args.graph_k,
                 pairs, args.local_alpha, args.seeds, args.export_config, args.match_test_size, experiment)
    elif args.command == "submit":
        if json.loads(args.config.read_text())["model"] != model_name:
            raise ValueError("Config and --model refer to different feature extractors")
        submit(args.data, frame, vectors, args.config, args.output, pairs)
    else:
        simulate_unsupervised(frame, vectors, args.output, args.species)


if __name__ == "__main__":
    main()
