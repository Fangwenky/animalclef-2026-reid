"""Measure whether local SIFT matches help animal retrieval."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

from animalclef import load_features, load_image_rgb, metadata


def extract_sift_features(path, detector, max_side=600, root_sift=True, crop_box=None):
    if not isinstance(max_side, int) or max_side < 1:
        raise ValueError("max_side must be positive")
    image = np.asarray(load_image_rgb(path, crop_box=crop_box))
    image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    height, width = image.shape
    scale = min(1.0, max_side / max(height, width))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    keypoints, descriptors = detector.detectAndCompute(image, None)
    if descriptors is not None:
        descriptors = np.asarray(descriptors, dtype=np.float32)
        if not np.isfinite(descriptors).all() or np.any(descriptors < 0):
            raise ValueError("Invalid SIFT descriptors")
        if root_sift:
            descriptors = np.sqrt(descriptors / np.maximum(descriptors.sum(axis=1, keepdims=True), 1e-12))
    return keypoints, descriptors, image.shape


def sift_descriptors(path, detector):
    return extract_sift_features(path, detector, root_sift=False)[1]


def match_score(left, right, matcher):
    if left is None or right is None or len(left) < 2 or len(right) < 2:
        return 0
    return sum(len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance
               for pair in matcher.knnMatch(left, right, k=2))


def _point_array(keypoints):
    if keypoints is None:
        return np.empty((0, 2), dtype=np.float32)
    return np.asarray([point.pt if hasattr(point, "pt") else point for point in keypoints],
                      dtype=np.float32).reshape(-1, 2)


def symmetric_local_match(kp1, desc1, kp2, desc2, img_shape1, img_shape2, matcher,
                          ratio=0.75, use_ransac=True, ransac_thresh=5.0):
    """Mutual ratio matches with canonical image order and seeded geometric verification."""
    if not np.isfinite(ratio) or not 0 < ratio < 1 or not np.isfinite(ransac_thresh) or ransac_thresh <= 0:
        raise ValueError("Invalid ratio/RANSAC threshold")
    empty = {"mutual_matches": 0, "inliers": 0, "inlier_ratio": 0.0, "coverage": 0.0}
    p1, p2 = _point_array(kp1), _point_array(kp2)
    for points, desc, shape in ((p1, desc1, img_shape1), (p2, desc2, img_shape2)):
        if len(shape) < 2 or min(shape[:2]) <= 0 or not np.isfinite(shape[:2]).all():
            raise ValueError("Invalid image shape")
        if not np.isfinite(points).all():
            raise ValueError("Nonfinite keypoints")
        if desc is None:
            if len(points):
                raise ValueError("Keypoints without descriptors")
        elif np.asarray(desc).ndim != 2 or len(desc) != len(points) or not np.isfinite(desc).all():
            raise ValueError("Descriptor/keypoint shape mismatch")
    if desc1 is None or desc2 is None or len(desc1) < 2 or len(desc2) < 2:
        return empty
    d1, d2 = np.asarray(desc1, dtype=np.float32), np.asarray(desc2, dtype=np.float32)
    if d1.shape[1] != d2.shape[1] or d1.shape[1] == 0:
        raise ValueError("Descriptor dimensions differ")
    # A total content order makes A/B swaps run exactly the same matcher and RANSAC call.
    key1 = (tuple(img_shape1), p1.tobytes(), d1.tobytes())
    key2 = (tuple(img_shape2), p2.tobytes(), d2.tobytes())
    if key2 < key1:
        p1, p2, d1, d2, img_shape1, img_shape2 = p2, p1, d2, d1, img_shape2, img_shape1
    def good_matches(left, right):
        return {(pair[0].queryIdx, pair[0].trainIdx)
                for pair in matcher.knnMatch(left, right, k=2)
                if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance}
    forward, backward = good_matches(d1, d2), good_matches(d2, d1)
    mutual = sorted((i, j) for i, j in forward if (j, i) in backward)
    count = len(mutual)
    if not count:
        return empty
    a = np.asarray([p1[i] for i, _ in mutual], dtype=np.float32)
    b = np.asarray([p2[j] for _, j in mutual], dtype=np.float32)
    # Sort correspondences geometrically so RANSAC sampling is independent of feature enumeration.
    order = np.lexsort((b[:, 1], b[:, 0], a[:, 1], a[:, 0]))
    a, b = a[order], b[order]
    mask = np.ones(count, dtype=bool)
    if use_ransac:
        mask[:] = False
        if count >= 4:
            cv2.setRNGSeed(2026)
            try:
                transform, inliers = cv2.findHomography(a, b, cv2.RANSAC, ransac_thresh)
            except cv2.error:
                transform, inliers = None, None
            if transform is not None and inliers is not None and np.isfinite(transform).all():
                mask = inliers.ravel().astype(bool)
    inliers = int(mask.sum())
    coverage = 0.0
    if inliers >= 3:
        area_a = float(cv2.contourArea(cv2.convexHull(a[mask]))) / (img_shape1[0] * img_shape1[1])
        area_b = float(cv2.contourArea(cv2.convexHull(b[mask]))) / (img_shape2[0] * img_shape2[1])
        coverage = float(np.clip(min(area_a, area_b), 0, 1))
    return {"mutual_matches": count, "inliers": inliers,
            "inlier_ratio": inliers / count, "coverage": coverage}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--features", type=Path, default=Path("fusion05_features.npz"))
    parser.add_argument("--species", default="SalamanderID2025")
    parser.add_argument("--model-name")
    args = parser.parse_args()
    frame = metadata(args.data)
    vectors = load_features(args.features, frame, args.model_name)
    mask = (frame.dataset_key == args.species) & (frame.split == "train") & frame.identity.notna()
    subset = frame[mask].reset_index(drop=True)
    vectors = vectors[np.flatnonzero(mask)]
    scores = (vectors @ vectors.T + 1) / 2
    np.fill_diagonal(scores, -np.inf)
    rng = np.random.default_rng(42)
    selected = rng.choice(len(subset), size=min(200, len(subset)), replace=False)
    k = min(10, max(0, len(subset) - 1))
    top = np.argsort(scores[selected], axis=1, kind="stable")[:, -k:] if k else np.empty((len(selected), 0), dtype=int)
    pairs = sorted({tuple(sorted((int(i), int(j)))) for i, row in zip(selected, top) for j in row if i != j})
    needed = sorted({i for pair in pairs for i in pair})
    detector = cv2.SIFT_create(nfeatures=1000)
    descriptors = {i: sift_descriptors(args.data / subset.path[i], detector) for i in needed}
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    truth, global_scores, local_scores = [], [], []
    for i, j in pairs:
        truth.append(subset.identity[i] == subset.identity[j])
        global_scores.append(scores[i, j])
        local_scores.append(match_score(descriptors[i], descriptors[j], matcher))
    print("species", args.species, "pairs", len(pairs), "positives", sum(truth))
    if len(set(truth)) == 2:
        print("global_auc", roc_auc_score(truth, global_scores))
        print("local_auc", roc_auc_score(truth, local_scores))
    for label in (False, True):
        values = np.asarray(local_scores)[np.asarray(truth, dtype=bool) == label]
        if len(values):
            print(label, "local_quantiles", np.quantile(values, [0.25, 0.5, 0.75, 0.9, 0.99]))


if __name__ == "__main__":
    main()
