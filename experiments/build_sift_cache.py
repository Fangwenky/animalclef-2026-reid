"""Compute isolated-pool SIFT caches for global-descriptor nearest-neighbor pairs."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from animalclef import SPECIES, file_sha256, load_features, metadata
from experiments.sift_probe import extract_sift_features, match_score, symmetric_local_match


def candidate_pairs(vectors, neighbors):
    if not isinstance(neighbors, int) or isinstance(neighbors, bool) or neighbors < 1:
        raise ValueError("neighbors must be >= 1")
    vectors = np.asarray(vectors)
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("Invalid feature vectors")
    n = len(vectors)
    if n < 2:
        return []
    similarity = vectors @ vectors.T
    np.fill_diagonal(similarity, -np.inf)
    k = min(neighbors, n - 1)
    near = np.argsort(-similarity, axis=1, kind="stable")[:, :k]
    return sorted({tuple(sorted((i, int(j)))) for i, row in enumerate(near) for j in row if i != j})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--features", type=Path, default=Path("fusion05_features.npz"))
    parser.add_argument("--model-name", help="Expected cache model; defaults to reading the cache")
    parser.add_argument("--species", choices=SPECIES, default="SalamanderID2025")
    parser.add_argument("--neighbors", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["legacy", "symmetric"], default="symmetric")
    parser.add_argument("--split-scope", choices=["all", "train", "test"], default="all")
    parser.add_argument("--root-sift", action="store_true")
    parser.add_argument("--no-ransac", action="store_true")
    parser.add_argument("--crops", type=Path)
    args = parser.parse_args()
    if args.neighbors < 1:
        parser.error("--neighbors must be >= 1")
    frame = metadata(args.data)
    vectors = load_features(args.features, frame, args.model_name)
    with np.load(args.features) as saved:
        model_name = str(saved["model"].item())
    mask = frame.dataset_key == args.species
    if args.split_scope != "all":
        mask &= frame.split == args.split_scope
    subset = frame[mask].reset_index(drop=True)
    vectors = vectors[np.flatnonzero(mask)]
    pairs = candidate_pairs(vectors, args.neighbors)
    crops = json.loads(args.crops.read_text()) if args.crops else {}
    if not isinstance(crops, dict):
        raise ValueError("crops must map image_id to pixel boxes")
    needed = sorted({i for pair in pairs for i in pair})
    detector = cv2.SIFT_create(nfeatures=1000)
    descriptors = {}
    for n, i in enumerate(needed, 1):
        row = subset.iloc[i]
        descriptors[i] = extract_sift_features(args.data / row.path, detector, root_sift=args.root_sift,
                                              crop_box=crops.get(str(row.image_id)))
        if n % 250 == 0:
            print("descriptors", n, "/", len(needed), flush=True)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    records = []
    for n, (i, j) in enumerate(pairs, 1):
        kp1, desc1, shape1 = descriptors[i]
        kp2, desc2, shape2 = descriptors[j]
        if args.mode == "legacy":
            count = match_score(desc1, desc2, matcher)
            result = {"matches": count, "inliers": 0, "inlier_ratio": 0.0, "coverage": 0.0}
        else:
            score = symmetric_local_match(kp1, desc1, kp2, desc2, shape1, shape2, matcher,
                                           use_ransac=not args.no_ransac)
            result = {"matches": score["mutual_matches"], "inliers": score["inliers"],
                      "inlier_ratio": score["inlier_ratio"], "coverage": score["coverage"]}
        records.append(result)
        if n % 5000 == 0:
            print("pairs", n, "/", len(pairs), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    has_geometry = args.mode == "symmetric" and not args.no_ransac
    payload = dict(
        image_id=subset.image_id.to_numpy(dtype=str),
        row=np.asarray([p[0] for p in pairs], dtype=np.int64),
        col=np.asarray([p[1] for p in pairs], dtype=np.int64),
        matches=np.asarray([r["matches"] for r in records], dtype=np.int32),
        species=args.species, source_model=model_name,
        source_features_sha256=file_sha256(args.features), schema_version="2", mode=args.mode,
        split_scope=args.split_scope, neighbors=args.neighbors, root_sift=args.root_sift,
        use_ransac=not args.no_ransac, has_geometry=has_geometry,
    )
    if has_geometry:
        payload["inliers"] = np.asarray([r["inliers"] for r in records], dtype=np.int32)
        payload["inlier_ratio"] = np.asarray([r["inlier_ratio"] for r in records], dtype=np.float32)
        payload["coverage"] = np.asarray([r["coverage"] for r in records], dtype=np.float32)
    np.savez_compressed(args.output, **payload)
    print("saved", args.output, "pairs", len(pairs))


if __name__ == "__main__":
    main()
