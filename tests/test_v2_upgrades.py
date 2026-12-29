"""Comprehensive P0 + P1 regression, contract, invariance, and synthetic end-to-end tests."""

import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from animalclef import (
    MEGA_L384,
    MIEWID,
    MODEL,
    SPECIES,
    add_local_scores,
    anchored_cw_clusters,
    center_and_normalize,
    clusters,
    fuse_features,
    fusion_model_name,
    graph_clusters,
    hierarchy,
    identity_scores,
    k_reciprocal_rerank,
    load_features,
    load_image_rgb,
    load_local_pairs,
    manifest_sha256,
    metadata,
    normalize_crop_box,
    normalize_rows,
    predict,
    resolve_device,
    select_unsupervised_threshold,
    simulate_unsupervised,
    submit,
    validate,
    validate_config_schema,
)
from experiments.build_sift_cache import candidate_pairs
from experiments.crop_animals import select_primary_box
from experiments.sift_probe import extract_sift_features, symmetric_local_match


def _fake_torch(cuda=False, mps=False):
    mod = types.SimpleNamespace()
    mod.cuda = types.SimpleNamespace(is_available=lambda: cuda)
    mod.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps))
    return mod


def _build_synthetic_dataset(root: Path, n_ids_per_species=12, imgs_per_id=4, dim=16, seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    vectors_a = []
    vectors_b = []
    sample_rows = []
    img_counter = 0

    for sp_idx, sp in enumerate(SPECIES):
        sp_dir = root / "images" / sp
        sp_dir.mkdir(parents=True, exist_ok=True)
        # Create distinct orthogonal-ish subspaces per species
        if sp == "TexasHornedLizards":
            # Zero training images, 24 test images across 8 latent individuals
            for k in range(8):
                center = rng.normal(size=dim)
                center /= np.linalg.norm(center)
                for j in range(3):
                    img_id = f"img_{img_counter:04d}"
                    img_counter += 1
                    rel = f"images/{sp}/{img_id}.png"
                    rows.append({"image_id": img_id, "path": rel, "split": "test", "identity": np.nan})
                    sample_rows.append({"image_id": img_id, "cluster": "cluster_0"})
                    v1 = center + 0.08 * rng.normal(size=dim)
                    v2 = center + 0.08 * rng.normal(size=dim)
                    vectors_a.append(v1 / np.linalg.norm(v1))
                    vectors_b.append(v2 / np.linalg.norm(v2))
            continue

        # Train identities (n_ids_per_species)
        train_centers = []
        for k in range(n_ids_per_species):
            center = rng.normal(size=dim)
            center /= np.linalg.norm(center)
            train_centers.append(center)
            ident = f"{sp}_id_{k:02d}"
            for j in range(imgs_per_id):
                img_id = f"img_{img_counter:04d}"
                img_counter += 1
                rel = f"images/{sp}/{img_id}.png"
                rows.append({"image_id": img_id, "path": rel, "split": "train", "identity": ident})
                v1 = center + 0.12 * rng.normal(size=dim)
                v2 = center + 0.10 * rng.normal(size=dim)
                vectors_a.append(v1 / np.linalg.norm(v1))
                vectors_b.append(v2 / np.linalg.norm(v2))

        # Test images: mix of known + novel identities
        for k in range(4):
            center = train_centers[k] if k < 2 else rng.normal(size=dim)
            center = center / np.linalg.norm(center)
            for j in range(2):
                img_id = f"img_{img_counter:04d}"
                img_counter += 1
                rel = f"images/{sp}/{img_id}.png"
                rows.append({"image_id": img_id, "path": rel, "split": "test", "identity": np.nan})
                sample_rows.append({"image_id": img_id, "cluster": "cluster_0"})
                v1 = center + 0.10 * rng.normal(size=dim)
                v2 = center + 0.10 * rng.normal(size=dim)
                vectors_a.append(v1 / np.linalg.norm(v1))
                vectors_b.append(v2 / np.linalg.norm(v2))

    frame = pd.DataFrame(rows)
    frame.to_csv(root / "metadata.csv", index=False)
    pd.DataFrame(sample_rows).to_csv(root / "sample_submission.csv", index=False)
    frame = metadata(root)
    va = normalize_rows(np.asarray(vectors_a, dtype=np.float32))
    vb = normalize_rows(np.asarray(vectors_b, dtype=np.float32))
    return frame, va, vb


def _save_textured_image(path: Path, seed: int, shift_xy=(0, 0)):
    rng = np.random.default_rng(seed)
    canvas = np.full((240, 320, 3), 128, dtype=np.uint8)
    for _ in range(45):
        cx = int(rng.integers(30, 290)) + shift_xy[0]
        cy = int(rng.integers(30, 210)) + shift_xy[1]
        r = int(rng.integers(6, 20))
        color = tuple(int(c) for c in rng.integers(10, 245, size=3))
        cv2.circle(canvas, (cx, cy), r, color, -1)
    for _ in range(25):
        p1 = (int(rng.integers(20, 300)) + shift_xy[0], int(rng.integers(20, 220)) + shift_xy[1])
        p2 = (int(rng.integers(20, 300)) + shift_xy[0], int(rng.integers(20, 220)) + shift_xy[1])
        color = tuple(int(c) for c in rng.integers(10, 245, size=3))
        cv2.line(canvas, p1, p2, color, 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(path)


class DeviceAndPreprocessTest(unittest.TestCase):
    def test_resolve_device_priority_and_explicit_errors(self):
        self.assertEqual(resolve_device("auto", _fake_torch(cuda=True, mps=True)), "cuda")
        self.assertEqual(resolve_device("auto", _fake_torch(cuda=False, mps=True)), "mps")
        self.assertEqual(resolve_device("auto", _fake_torch(cuda=False, mps=False)), "cpu")
        self.assertEqual(resolve_device("cuda", _fake_torch(cuda=True)), "cuda")
        with self.assertRaises(RuntimeError):
            resolve_device("cuda", _fake_torch(cuda=False, mps=True))
        with self.assertRaises(RuntimeError):
            resolve_device("mps", _fake_torch(cuda=True, mps=False))
        with self.assertRaises(ValueError):
            resolve_device("tpu", _fake_torch())

    def test_letterbox_exif_and_crop_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "rect.png"
            Image.new("RGB", (200, 100), color=(20, 180, 60)).save(img_path)
            lb = load_image_rgb(img_path, preprocess="letterbox", target_size=128)
            self.assertEqual(lb.size, (128, 128))
            cropped = load_image_rgb(img_path, preprocess="default", crop_box=[20, 10, 120, 90])
            self.assertEqual(cropped.size, (100, 80))
            fallback = load_image_rgb(img_path, preprocess="default", crop_box=[100, 50, 20, 10])
            self.assertEqual(fallback.size, (200, 100))

    def test_crop_box_helpers(self):
        self.assertEqual(normalize_crop_box([10, 10, 90, 90], 100, 100, padding=0.1), [2, 2, 98, 98])
        self.assertIsNone(normalize_crop_box([10, 10, 11, 11], 100, 100, min_area_ratio=0.05))
        box = select_primary_box(
            [{"xyxy": [0, 0, 20, 20]}, {"xyxy": [10, 10, 80, 80]}], 100, 100, padding=0.0
        )
        self.assertEqual(box, [10, 10, 80, 80])


class FeatureAndCacheContractTest(unittest.TestCase):
    def test_fusion_weight_collision_eliminated_and_cache_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame, va, vb = _build_synthetic_dataset(root, n_ids_per_species=4, imgs_per_id=2)
            ids = frame["image_id"].to_numpy(dtype=str)
            m_hash = manifest_sha256(frame)
            p_a = root / "mega.npz"
            p_b = root / "miewid.npz"
            np.savez_compressed(p_a, image_id=ids, embeddings=va, model=MODEL, manifest_sha256=m_hash)
            np.savez_compressed(p_b, image_id=ids, embeddings=vb, model=MIEWID, manifest_sha256=m_hash)

            f1 = root / "f501.npz"
            f2 = root / "f504.npz"
            fuse_features(frame, p_a, p_b, f1, 0.501)
            fuse_features(frame, p_a, p_b, f2, 0.504)
            self.assertNotEqual(
                fusion_model_name(MODEL, MIEWID, 0.501),
                fusion_model_name(MODEL, MIEWID, 0.504),
            )
            self.assertEqual(fusion_model_name(MODEL, MIEWID, 0.5), "fusion-mega-0.50")
            # Exact weight mismatch must fail
            with self.assertRaises(ValueError):
                load_features(f1, frame, expected_weight=0.504)
            loaded = load_features(f1, frame, expected_weight=0.501)
            self.assertTrue(np.allclose(np.linalg.norm(loaded, axis=1), 1.0, atol=1e-4))

            # Species-adaptive fusion produces unit-norm vectors and distinct model tag
            f_sp = root / "f_sp.npz"
            fuse_features(frame, p_a, p_b, f_sp, 0.5, species_weights={"LynxID2025": 0.2, "SeaTurtleID2022": 0.8})
            v_sp = load_features(f_sp, frame)
            self.assertTrue(np.allclose(np.linalg.norm(v_sp, axis=1), 1.0, atol=1e-4))

            # Non-unit or NaN cache must fail
            bad_nan = root / "bad_nan.npz"
            broken = va.copy()
            broken[0, 0] = np.nan
            np.savez_compressed(bad_nan, image_id=ids, embeddings=broken, model=MODEL)
            with self.assertRaises(ValueError):
                load_features(bad_nan, frame, MODEL)

            bad_norm = root / "bad_norm.npz"
            np.savez_compressed(bad_norm, image_id=ids, embeddings=va * 3.0, model=MODEL)
            with self.assertRaises(ValueError):
                load_features(bad_norm, frame, MODEL, check_norm=True)

    def test_metadata_rejects_empty_and_invalid_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame([{"image_id": "", "path": "images/LynxID2025/a.jpg", "split": "train", "identity": "1"}]).to_csv(
                root / "metadata.csv", index=False
            )
            with self.assertRaises(ValueError):
                metadata(root)
            pd.DataFrame([{"image_id": "1", "path": "images/LynxID2025/a.jpg", "split": "val", "identity": "1"}]).to_csv(
                root / "metadata.csv", index=False
            )
            with self.assertRaises(ValueError):
                metadata(root)


class LocalMatchingAndIdempotencyTest(unittest.TestCase):
    def test_add_local_scores_is_idempotent_and_non_mutating(self):
        ids = np.array(["a", "b", "c"])
        base = np.full((3, 3), 0.7)
        base_copy = base.copy()
        once = add_local_scores(base, ids, ids, [("a", "b", 80)], 0.12)
        twice = add_local_scores(base, ids, ids, [("a", "b", 80), ("a", "b", 80), ("b", "a", 80)], 0.12)
        self.assertTrue(np.array_equal(base, base_copy))
        self.assertTrue(np.allclose(once, twice))
        self.assertAlmostEqual(once[0, 1], 0.82)
        self.assertAlmostEqual(once[1, 0], 0.82)

    def test_load_local_pairs_deduplicates_duplicate_cache_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "sal.npz"
            np.savez_compressed(
                cache,
                image_id=np.array(["a", "b", "c"]),
                row=np.array([0, 1], dtype=np.int64),
                col=np.array([1, 0], dtype=np.int64),
                matches=np.array([60, 80], dtype=np.int32),
                species="SalamanderID2025",
            )
            p1 = load_local_pairs([cache])
            p2 = load_local_pairs([cache, cache])
            self.assertEqual(dict(p1), dict(p2))
            self.assertEqual(p1[("a", "b")], 80.0)
            self.assertEqual(len(p2.caches), 1)

    def test_candidate_pairs_guards_neighbors_and_single_item(self):
        vecs = normalize_rows(np.eye(4, dtype=np.float32))
        with self.assertRaises(ValueError):
            candidate_pairs(vecs, 0)
        self.assertEqual(candidate_pairs(vecs[:1], 5), [])
        pairs = candidate_pairs(vecs, 2)
        self.assertTrue(all(i < j for i, j in pairs))

    def test_symmetric_local_match_order_invariant_and_discriminates_ransac(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1, p2, p3 = root / "a.png", root / "b.png", root / "c.png"
            _save_textured_image(p1, seed=101, shift_xy=(0, 0))
            _save_textured_image(p2, seed=101, shift_xy=(8, -6))
            _save_textured_image(p3, seed=999, shift_xy=(0, 0))
            detector = cv2.SIFT_create(nfeatures=600)
            matcher = cv2.BFMatcher(cv2.NORM_L2)
            kp1, d1, s1 = extract_sift_features(p1, detector, root_sift=True)
            kp2, d2, s2 = extract_sift_features(p2, detector, root_sift=True)
            kp3, d3, s3 = extract_sift_features(p3, detector, root_sift=True)

            ab = symmetric_local_match(kp1, d1, kp2, d2, s1, s2, matcher, use_ransac=True)
            ba = symmetric_local_match(kp2, d2, kp1, d1, s2, s1, matcher, use_ransac=True)
            ac = symmetric_local_match(kp1, d1, kp3, d3, s1, s3, matcher, use_ransac=True)
            self.assertEqual(ab, ba)
            self.assertGreater(ab["inliers"], 15)
            self.assertGreater(ab["inliers"], ac["inliers"])
            self.assertGreater(ab["coverage"], 0.05)


class P1AlgorithmAndEndToEndTest(unittest.TestCase):
    def test_center_and_k_reciprocal_rerank_properties(self):
        rng = np.random.default_rng(12)
        vecs = normalize_rows(rng.normal(size=(12, 8)).astype(np.float32))
        centered = center_and_normalize(vecs)
        self.assertTrue(np.allclose(np.linalg.norm(centered, axis=1), 1.0, atol=1e-4))
        sim = k_reciprocal_rerank(centered, k1=4, k2=2, lambda_value=0.3)
        self.assertEqual(sim.shape, (12, 12))
        self.assertTrue(np.allclose(sim, sim.T, atol=1e-6))
        self.assertTrue(np.allclose(np.diag(sim), 1.0, atol=1e-6))
        self.assertTrue(((sim >= 0) & (sim <= 1)).all())

    def test_anchored_cw_severs_conflicting_anchors_and_conflict_split_works(self):
        # Construct 4 queries connected by a false bridge edge (1 <-> 2), but anchored to distinct IDs A vs B.
        sim = np.array([
            [1.00, 0.94, 0.20, 0.15],
            [0.94, 1.00, 0.88, 0.20],
            [0.20, 0.88, 1.00, 0.94],
            [0.15, 0.20, 0.94, 1.00],
        ])
        # Raw connected components merges all 4 across the 0.88 bridge
        raw = graph_clusters(sim, threshold=0.85, k=2)
        self.assertEqual(len(set(raw)), 1)
        # Conflict-aware anchored_cw severs the conflicting 1<->2 bridge
        anchored = anchored_cw_clusters(sim, threshold=0.85, k=2, anchor_labels=["idA", "idA", "idB", "idB"], seed=2026)
        self.assertEqual(anchored[0], anchored[1])
        self.assertEqual(anchored[2], anchored[3])
        self.assertNotEqual(anchored[0], anchored[2])

        # Also verify predict(..., split_conflicts=True) splits an already-merged conflicting cluster
        query = normalize_rows(np.array([[1, 0, 0], [0.99, 0.1, 0], [0, 1, 0], [0, 0.99, 0.1]], dtype=np.float32))
        ref = normalize_rows(np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32))
        ref_ids = np.array(["idA", "idB"])
        merged_groups = np.array([1, 1, 1, 1])
        diag = {}
        labels = predict(query, ref, ref_ids, merged_groups, 0.9, margin=0.05,
                         agg="topm", top_m=2, split_conflicts=True, diagnostics=diag)
        self.assertEqual(list(labels), ["known:idA", "known:idA", "known:idB", "known:idB"])
        self.assertEqual(len(set(diag["split_labels"])), 2)

    def test_identity_scores_topm_and_prototype(self):
        query = normalize_rows(np.array([[1.0, 0.0, 0.0]], dtype=np.float32))
        ref = normalize_rows(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.9, 0.1, 0.0]], dtype=np.float32))
        ref_ids = np.array(["noisy", "noisy", "consistent"])
        _, max_s = identity_scores(query, ref, ref_ids, agg="max")
        _, topm_s = identity_scores(query, ref, ref_ids, agg="topm", top_m=2)
        _, proto_s = identity_scores(query, ref, ref_ids, agg="prototype", top_m=2)
        # Under max, 'noisy' (which has one outlier match + one orthogonal image) beats 'consistent';
        # under topm/prototype, 'consistent' beats 'noisy'.
        self.assertGreater(max_s[0, 1], max_s[0, 0])
        self.assertGreater(topm_s[0, 0], topm_s[0, 1])
        self.assertGreater(proto_s[0, 0], proto_s[0, 1])

    def test_config_schema_rejects_invalid_and_accepts_all_legacy_results(self):
        repo_root = Path(__file__).resolve().parent.parent
        for path in sorted((repo_root / "results").glob("*.json")):
            validate_config_schema(json.loads(path.read_text()))
        for path in sorted((repo_root / "configs").glob("*.json")):
            validate_config_schema(json.loads(path.read_text()))

        bad = json.loads((repo_root / "configs" / "v1_best_submission.json").read_text())
        bad["species"]["LynxID2025"]["cluster_method"] = "bogus"
        with self.assertRaises(ValueError):
            validate_config_schema(bad)

        bad_k = json.loads((repo_root / "configs" / "v1_best_submission.json").read_text())
        bad_k["species"]["LynxID2025"]["graph_k"] = 0
        with self.assertRaises(ValueError):
            validate_config_schema(bad_k)

    def test_end_to_end_multiseed_validate_export_simulate_and_submit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame, va, vb = _build_synthetic_dataset(root, n_ids_per_species=12, imgs_per_id=4, dim=16, seed=19)
            ids = frame["image_id"].to_numpy(dtype=str)
            m_hash = manifest_sha256(frame)
            p_a, p_b, p_f = root / "mega.npz", root / "miew.npz", root / "fusion.npz"
            np.savez_compressed(p_a, image_id=ids, embeddings=va, model=MODEL, manifest_sha256=m_hash)
            np.savez_compressed(p_b, image_id=ids, embeddings=vb, model=MIEWID, manifest_sha256=m_hash)
            fuse_features(frame, p_a, p_b, p_f, 0.5)
            vecs = load_features(p_f, frame, "fusion-mega-0.50", expected_weight=0.5)

            report_path = root / "out" / "val_report.json"
            cfg_path = root / "out" / "clean_config.json"
            report = validate(
                frame, vecs, report_path, 2026, "fusion-mega-0.50", "anchored_cw", 5,
                seeds=[2026, 2027], export_config=cfg_path, match_test_size=True,
            )
            self.assertIn("macro_holdout_ari_three_species", report)
            self.assertIn("pooled_holdout_ari_three_species", report)
            self.assertEqual(len(report["per_seed"]), 2)
            for sp in SPECIES[:-1]:
                self.assertIn("pre_anchor_ari", report["species"][sp])
                self.assertIn("recall_at_1", report["species"][sp])
                self.assertIn("wrong_known_attach_rate", report["species"][sp])
            exported = json.loads(cfg_path.read_text())
            self.assertEqual(exported["schema_version"], 2)
            # Exported config must be metric-free and portable (no absolute host paths)
            self.assertNotIn("holdout_ari", exported["species"]["LynxID2025"])
            for c in exported.get("required_local_caches", []):
                self.assertFalse(Path(c).is_absolute())

            sim_path = root / "out" / "sim_unsupervised.json"
            sim_rep = simulate_unsupervised(frame, vecs, sim_path, species="LynxID2025")
            self.assertIn("transfer_ari", sim_rep["species"]["LynxID2025"])

            sub_path = root / "nested" / "dir" / "submission.csv"
            submit(root, frame, vecs, cfg_path, sub_path)
            self.assertTrue(sub_path.exists())
            sub = pd.read_csv(sub_path, dtype={"image_id": str})
            sample = pd.read_csv(root / "sample_submission.csv", dtype={"image_id": str})
            self.assertEqual(list(sub.columns), ["image_id", "cluster"])
            self.assertTrue((sub["image_id"] == sample["image_id"]).all())
            self.assertTrue(sub["cluster"].notna().all())

    def test_verify_repo_script_passes(self):
        repo_root = Path(__file__).resolve().parent.parent
        proc = subprocess.run(
            [sys.executable, str(repo_root / "scripts" / "verify_repo.py")],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)

    def test_colab_benchmark_runner_end_to_end_with_cached_features(self):
        from experiments.benchmark_v2 import run_benchmark

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            work = root / "work"
            caches = work / "caches"
            caches.mkdir(parents=True, exist_ok=True)
            frame, va, vb = _build_synthetic_dataset(data, n_ids_per_species=10, imgs_per_id=4, dim=16, seed=31)
            for idx, row in enumerate(frame.itertuples()):
                _save_textured_image(data / row.path, seed=200 + (idx % 10), shift_xy=(idx % 4, -(idx % 3)))
            ids = frame["image_id"].to_numpy(dtype=str)
            m_hash = manifest_sha256(frame)
            np.savez_compressed(caches / "mega_t224_default.npz", image_id=ids, embeddings=va, model=MODEL, manifest_sha256=m_hash)
            np.savez_compressed(caches / "miewid_default.npz", image_id=ids, embeddings=vb, model=MIEWID, manifest_sha256=m_hash)
            np.savez_compressed(caches / "miewid_letterbox.npz", image_id=ids, embeddings=vb, model=MIEWID, manifest_sha256=m_hash)

            run_benchmark(data, work, seeds=(2026, 2027), device="cpu", batch_size=8, skip_l384=True)
            self.assertTrue((work / "benchmark_summary.md").exists())
            self.assertTrue((work / "benchmark_summary.csv").exists())
            self.assertTrue((work / "submission_v2.csv").exists())
            self.assertTrue((work / "reports" / "stage4_hidden_label_unsupervised_sim.json").exists())
            sub = pd.read_csv(work / "submission_v2.csv", dtype={"image_id": str})
            sample = pd.read_csv(data / "sample_submission.csv", dtype={"image_id": str})
            self.assertTrue((sub["image_id"] == sample["image_id"]).all())
            self.assertTrue(sub["cluster"].notna().all())


if __name__ == "__main__":
    unittest.main()
