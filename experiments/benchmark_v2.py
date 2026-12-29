"""Controlled v1 vs v2 ablation runner designed for Google Colab CUDA GPU verification."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from animalclef import (  # noqa: E402
    MEGA_L384,
    MIEWID,
    MODEL,
    SPECIES,
    fuse_features,
    load_features,
    load_local_pairs,
    metadata,
    simulate_unsupervised,
    submit,
    validate,
)


def _run(cmd):
    print(">>", " ".join(str(x) for x in cmd), flush=True)
    subprocess.run([str(x) for x in cmd], check=True)


def _ensure_feature(py, data, model_flag, out_path, device, batch_size, preprocess="default", crops=None):
    if out_path.exists():
        print(f"[cache hit] {out_path}", flush=True)
        return
    cmd = [py, str(ROOT / "animalclef.py"), "features", "--data", data, "--model", model_flag,
           "--features", out_path, "--device", device, "--batch-size", batch_size,
           "--preprocess", preprocess]
    if crops is not None:
        cmd.extend(["--crops", crops])
    _run(cmd)


def _ensure_sift(py, data, features_path, species, out_path, mode="symmetric", split_scope="all",
                 neighbors=30, root_sift=True, crops=None):
    if out_path.exists():
        print(f"[cache hit] {out_path}", flush=True)
        return
    cmd = [py, str(ROOT / "experiments" / "build_sift_cache.py"), "--data", data,
           "--features", features_path, "--species", species, "--neighbors", neighbors,
           "--mode", mode, "--split-scope", split_scope, "--output", out_path]
    if root_sift and mode == "symmetric":
        cmd.append("--root-sift")
    if crops is not None:
        cmd.extend(["--crops", crops])
    _run(cmd)


def _species_adaptive_weight_search(frame, mega_vectors, miewid_vectors, seeds):
    """Coarse inner-calibration weight selection per species (leak-free: uses seed calibration pools only)."""
    import numpy as np
    from animalclef import evaluate, validation_case

    weights = {}
    grid = [0.0, 0.25, 0.5, 0.75, 1.0]
    positions = {value: i for i, value in enumerate(frame["image_id"].astype(str))}
    for sp in SPECIES[:-1]:
        subset = frame[(frame["dataset_key"] == sp) & (frame["split"] == "train") & frame["identity"].notna()]
        ids_all = subset["identity"].astype(str).unique()
        best_w, best_score = 0.5, -1.0
        for w in grid:
            fused = np.concatenate([np.sqrt(w) * mega_vectors, np.sqrt(1.0 - w) * miewid_vectors], axis=1)
            scores = []
            for seed in seeds:
                rng = np.random.default_rng(seed)
                ids = ids_all.copy()
                rng.shuffle(ids)
                cut = min(len(ids) - 2, max(4, int(len(ids) * 0.75)))
                cal = subset[subset["identity"].astype(str).isin(ids[:cut])]
                cal_vec = fused[[positions[i] for i in cal["image_id"]]]
                cal_case = validation_case(cal, cal_vec, rng, "average")
                s = max(evaluate(cal_case, round(float(c), 3), round(float(a), 3), "average", 10)
                        for c in np.arange(0.60, 0.926, 0.05) for a in (0.70, 0.80, 0.85))
                scores.append(s)
            mean_s = float(np.mean(scores))
            if mean_s > best_score:
                best_score, best_w = mean_s, w
        weights[sp] = best_w
        print(f"[species-weight] {sp}: selected mega_weight={best_w:.2f} (cal ARI={best_score:.4f})", flush=True)
    weights[SPECIES[-1]] = 0.5
    return weights


def summarize_reports(entries, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "benchmark_summary.csv"
    md_path = out_dir / "benchmark_summary.md"
    fields = [
        "stage", "lynx_ari", "salamander_ari", "seaturtle_ari",
        "macro_ari_3sp", "pooled_ari_3sp",
        "lynx_false_merge", "lynx_known_attach", "lynx_novel_false_attach",
        "thl_threshold", "thl_source",
    ]
    rows = []
    for name, rep in entries:
        sp = rep["species"]
        rows.append({
            "stage": name,
            "lynx_ari": f"{sp['LynxID2025']['holdout_ari']:.4f}",
            "salamander_ari": f"{sp['SalamanderID2025']['holdout_ari']:.4f}",
            "seaturtle_ari": f"{sp['SeaTurtleID2022']['holdout_ari']:.4f}",
            "macro_ari_3sp": f"{rep['macro_holdout_ari_three_species']:.4f}",
            "pooled_ari_3sp": f"{rep['pooled_holdout_ari_three_species']:.4f}",
            "lynx_false_merge": f"{sp['LynxID2025']['false_merge_pairs']:.1f}",
            "lynx_known_attach": f"{(sp['LynxID2025']['known_attach_accuracy'] or 0.0):.4f}",
            "lynx_novel_false_attach": f"{(sp['LynxID2025']['novel_false_attach_rate'] or 0.0):.4f}",
            "thl_threshold": f"{sp['TexasHornedLizards']['cluster_threshold']:.3f}",
            "thl_source": sp["TexasHornedLizards"].get("threshold_source", "unknown"),
        })
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# AnimalCLEF 2026 v2 Colab Controlled Ablation Summary",
        "",
        "| Stage | Lynx ARI | Salamander ARI | SeaTurtle ARI | Macro ARI (3sp) | Pooled ARI (3sp) | Lynx False Merge | Lynx Known Acc | Lynx Novel FA | THL Threshold |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['stage']} | {r['lynx_ari']} | {r['salamander_ari']} | {r['seaturtle_ari']} "
            f"| {r['macro_ari_3sp']} | {r['pooled_ari_3sp']} | {r['lynx_false_merge']} "
            f"| {r['lynx_known_attach']} | {r['lynx_novel_false_attach']} | {r['thl_threshold']} ({r['thl_source']}) |"
        )
    md_path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {csv_path} and {md_path}", flush=True)
    return csv_path, md_path


def run_benchmark(data_dir, work_dir, seeds=(2026, 2027, 2028), device="auto", batch_size=16,
                  crops_path=None, skip_l384=False, match_test_size=False):
    py = sys.executable
    data_dir, work_dir = Path(data_dir), Path(work_dir)
    cache_dir = work_dir / "caches"
    rep_dir = work_dir / "reports"
    cfg_dir = work_dir / "configs"
    for d in (cache_dir, rep_dir, cfg_dir):
        d.mkdir(parents=True, exist_ok=True)

    frame = metadata(data_dir)
    mega_t = cache_dir / "mega_t224_default.npz"
    miewid_def = cache_dir / "miewid_default.npz"
    miewid_lb = cache_dir / "miewid_letterbox.npz"
    mega_l = cache_dir / "mega_l384_letterbox.npz"

    _ensure_feature(py, data_dir, "mega", mega_t, device, batch_size, "default")
    _ensure_feature(py, data_dir, "miewid", miewid_def, device, batch_size, "default")
    _ensure_feature(py, data_dir, "miewid", miewid_lb, device, batch_size, "letterbox", crops_path)
    if not skip_l384:
        _ensure_feature(py, data_dir, "mega-l384", mega_l, device, max(4, batch_size // 2), "letterbox", crops_path)

    # 1. Stage A: v1 baseline fusion (Mega-T-224 + MiewID default, equal weight 0.5)
    f_v1 = cache_dir / "fusion_v1_eq05.npz"
    if not f_v1.exists():
        fuse_features(frame, mega_t, miewid_def, f_v1, 0.5)
    vec_v1 = load_features(f_v1, frame, "fusion-mega-0.50", expected_weight=0.5)
    entries = []

    rep_v1 = validate(
        frame, vec_v1, rep_dir / "stage1_v1_fusion_fixed_protocol.json",
        seeds[0], "fusion-mega-0.50", "average", 10, seeds=list(seeds),
        export_config=cfg_dir / "stage1_v1_fusion.json", match_test_size=match_test_size,
    )
    entries.append(("1_v1_fusion_fixed_protocol", rep_v1))

    # 2. Stage B: Backbone + Letterbox (+ optional crops) + species-adaptive fusion weights
    primary_a = mega_t if skip_l384 else mega_l
    vec_a = load_features(primary_a, frame, MODEL if skip_l384 else MEGA_L384)
    vec_b = load_features(miewid_lb, frame, MIEWID)
    sp_weights = _species_adaptive_weight_search(frame, vec_a, vec_b, seeds)
    (cfg_dir / "species_weights.json").write_text(json.dumps(sp_weights, indent=2) + "\n")

    f_v2 = cache_dir / "fusion_v2_adaptive.npz"
    fuse_features(frame, primary_a, miewid_lb, f_v2, 0.5, species_weights=sp_weights)
    import numpy as np
    with np.load(f_v2) as saved:
        model_v2 = str(saved["model"].item())
    vec_v2 = load_features(f_v2, frame, model_v2)

    rep_v2_feat = validate(
        frame, vec_v2, rep_dir / "stage2_v2_backbone_letterbox_adaptive.json",
        seeds[0], model_v2, "average", 10, seeds=list(seeds),
        export_config=cfg_dir / "stage2_v2_feat.json", match_test_size=match_test_size,
    )
    entries.append(("2_v2_backbone_letterbox_adaptive", rep_v2_feat))

    # 3. Stage C: Pool-isolated Symmetric RootSIFT + RANSAC (train-only for validation, all for submit)
    sal_train_sift = cache_dir / "salamander_sym_ransac_train.npz"
    sal_all_sift = cache_dir / "salamander_sym_ransac_all.npz"
    thl_all_sift = cache_dir / "thl_sym_ransac_all.npz"
    _ensure_sift(py, data_dir, f_v2, "SalamanderID2025", sal_train_sift, "symmetric", "train", 30, True, crops_path)
    _ensure_sift(py, data_dir, f_v2, "SalamanderID2025", sal_all_sift, "symmetric", "all", 30, True, crops_path)
    _ensure_sift(py, data_dir, f_v2, "TexasHornedLizards", thl_all_sift, "symmetric", "all", 30, True, crops_path)

    val_pairs = load_local_pairs([sal_train_sift, thl_all_sift], metric="auto")
    template = json.loads((ROOT / "configs" / "v2_p1_colab_template.json").read_text())
    template["model"] = model_v2
    template["species"]["SalamanderID2025"]["required_local_caches"] = [sal_train_sift.name]
    template["species"]["TexasHornedLizards"]["required_local_caches"] = [thl_all_sift.name]

    rep_v2_full = validate(
        frame, vec_v2, rep_dir / "stage3_v2_p1_anchored_ransac_rerank.json",
        seeds[0], model_v2, "anchored_cw", 10, local_pairs=val_pairs, local_alpha=0.15,
        seeds=list(seeds), export_config=cfg_dir / "stage3_v2_p1_val.json",
        match_test_size=match_test_size, experiment=template,
    )
    entries.append(("3_v2_p1_anchored_ransac_rerank", rep_v2_full))

    # 4. Hidden-label unsupervised THL calibration validation on labelled species
    simulate_unsupervised(frame, vec_v2, rep_dir / "stage4_hidden_label_unsupervised_sim.json")

    # 5. Export final submission config referencing full train+test SIFT caches and build submission_v2.csv
    final_cfg = json.loads((cfg_dir / "stage3_v2_p1_val.json").read_text())
    final_cfg["required_local_caches"] = [sal_all_sift.name, thl_all_sift.name]
    final_cfg["species"]["SalamanderID2025"]["required_local_caches"] = [sal_all_sift.name]
    final_cfg["species"]["TexasHornedLizards"]["required_local_caches"] = [thl_all_sift.name]
    final_cfg_path = cfg_dir / "v2_p1_submission.json"
    final_cfg_path.write_text(json.dumps(final_cfg, indent=2) + "\n")

    sub_pairs = load_local_pairs([sal_all_sift, thl_all_sift], metric="auto")
    submit(data_dir, frame, vec_v2, final_cfg_path, work_dir / "submission_v2.csv", sub_pairs)
    summarize_reports(entries, work_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("colab_runs/v2_p1"))
    parser.add_argument("--seeds", default="2026,2027,2028")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--crops", type=Path)
    parser.add_argument("--skip-l384", action="store_true", help="Skip MegaDescriptor-L-384 for faster smoke runs")
    parser.add_argument("--match-test-size", action="store_true")
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    run_benchmark(args.data, args.work_dir, seeds, args.device, args.batch_size,
                  args.crops, args.skip_l384, args.match_test_size)


if __name__ == "__main__":
    main()
