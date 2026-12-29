"""Verify numeric, schema, and provenance consistency across results, configs, README, and paper."""

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from animalclef import SPECIES, validate_config_schema  # noqa: E402


V1_GROUPS = [
    ("MegaDescriptor", ["baseline_seed2026.json", "baseline_seed2027.json", "baseline_seed2028.json"]),
    ("MiewID", ["miewid_seed2026.json", "miewid_seed2027.json", "miewid_seed2028.json"]),
    ("Equal-weight fusion", ["fusion05_seed2026.json", "fusion05_seed2027.json", "fusion05_seed2028.json"]),
    ("Fusion + mutual-kNN graph", ["fusion05_graph10_seed2026.json", "fusion05_graph10_seed2027.json", "fusion05_graph10_seed2028.json"]),
    ("Fusion + Salamander SIFT", ["fusion05_sift30_seed2026.json", "fusion05_sift30_seed2027.json", "fusion05_sift30_seed2028.json"]),
]

TEX_LABELS = {
    "MegaDescriptor": "MegaDescriptor",
    "MiewID": "MiewID",
    "Equal-weight fusion": "等权融合",
    "Fusion + mutual-kNN graph": "融合 + 互近邻图",
    "Fusion + Salamander SIFT": "融合 + 蝾螈 SIFT",
}


def mean_std(values):
    mean = sum(values) / len(values)
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1)) if len(values) > 1 else 0.0
    return mean, std


def compute_v1_summary(results_dir):
    rows = []
    for label, files in V1_GROUPS:
        loaded = [json.loads((results_dir / name).read_text()) for name in files]
        per_species = {}
        for sp in SPECIES[:-1]:
            per_species[sp] = mean_std([doc["species"][sp]["holdout_ari"] for doc in loaded])
        pooled = mean_std([doc["pooled_holdout_ari_three_species"] for doc in loaded])
        macro = mean_std([sum(doc["species"][sp]["holdout_ari"] for sp in SPECIES[:-1]) / 3.0 for doc in loaded])
        rows.append({"method": label, "species": per_species, "pooled": pooled, "macro": macro})
    return rows


def format_markdown_table(rows):
    lines = [
        "| Method | Lynx | Salamander | Sea turtle | Macro (3 labelled) | Pooled (3 labelled) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['method']} "
            f"| {row['species']['LynxID2025'][0]:.3f} "
            f"| {row['species']['SalamanderID2025'][0]:.3f} "
            f"| {row['species']['SeaTurtleID2022'][0]:.3f} "
            f"| {row['macro'][0]:.3f} "
            f"| {row['pooled'][0]:.3f} |"
        )
    return "\n".join(lines)


def format_latex_table(rows):
    def fmt(pair):
        m, s = pair
        return f"${m:.3f}\\pm{s:.3f}$".replace("0.", ".")

    lines = [
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"方法 & 猞猁 & 蝾螈 & 蠵龟 & 宏平均 & 合并 \\",
        r"\midrule",
    ]
    for row in rows:
        name = TEX_LABELS[row["method"]]
        lines.append(
            f"{name} & {fmt(row['species']['LynxID2025'])} & {fmt(row['species']['SalamanderID2025'])} "
            f"& {fmt(row['species']['SeaTurtleID2022'])} & {fmt(row['macro'])} & {fmt(row['pooled'])} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines)


def verify_repository(root=ROOT):
    errors = []
    results_dir = root / "results"
    configs_dir = root / "configs"

    # 1. Validate all configs/ and results/ JSONs against schema
    for folder in (results_dir, configs_dir):
        if not folder.exists():
            continue
        for path in sorted(folder.glob("*.json")):
            doc = json.loads(path.read_text())
            try:
                validate_config_schema(doc)
            except Exception as exc:
                errors.append(f"Schema failure in {path.relative_to(root)}: {exc}")

    # 2. Check known provenance annotations on legacy hand-edited hybrid/leaderboard JSONs
    lynxgraph_path = results_dir / "fusion05_sift_thl085_lynxgraph.json"
    if lynxgraph_path.exists():
        lg = json.loads(lynxgraph_path.read_text())
        if "metadata_audit_note" not in lg:
            errors.append("results/fusion05_sift_thl085_lynxgraph.json missing metadata_audit_note for stale metrics")

    for name in ("fusion05_sift_thl085.json", "fusion05_sift_thl085_no_local.json",
                 "fusion05_sift_thl825.json", "fusion05_sift_thl875.json",
                 "fusion05_sift_thl085_lynxgraph.json"):
        p = results_dir / name
        if p.exists():
            thl_note = str(json.loads(p.read_text())["species"]["TexasHornedLizards"].get("note", ""))
            if "leaderboard" not in thl_note.lower():
                errors.append(f"{p.relative_to(root)} THL note does not disclose leaderboard comparison")

    # 3. Verify README & paper/main.tex numbers match recomputed 3-seed JSON summaries
    summary = compute_v1_summary(results_dir)
    readme_text = (root / "README.md").read_text()
    tex_text = (root / "paper" / "main.tex").read_text()

    for row in summary:
        expected_md = (
            f"| {row['method']} "
            f"| {row['species']['LynxID2025'][0]:.3f} "
            f"| {row['species']['SalamanderID2025'][0]:.3f} "
            f"| {row['species']['SeaTurtleID2022'][0]:.3f} "
            f"| {row['macro'][0]:.3f} "
            f"| {row['pooled'][0]:.3f} |"
        )
        if expected_md not in readme_text:
            errors.append(f"README.md missing exact verified row: {expected_md}")

        def fmt(pair):
            m, s = pair
            return f"${m:.3f}\\pm{s:.3f}$".replace("0.", ".")

        tex_name = TEX_LABELS[row["method"]]
        expected_tex = (
            f"{tex_name} & {fmt(row['species']['LynxID2025'])} & {fmt(row['species']['SalamanderID2025'])} "
            f"& {fmt(row['species']['SeaTurtleID2022'])} & {fmt(row['macro'])} & {fmt(row['pooled'])} \\\\"
        )
        if expected_tex not in tex_text:
            errors.append(f"paper/main.tex missing exact verified row: {expected_tex}")

    # 4. Verify submissions.csv matches paper Table 2 leaderboard values
    with (results_dir / "submissions.csv").open(newline="") as fh:
        sub_rows = list(csv.DictReader(fh))
    for sub in sub_rows:
        cfg_file = results_dir / sub["config"]
        if not cfg_file.exists():
            errors.append(f"submissions.csv references missing config: {sub['config']}")
        for col in ("public_ari", "private_ari"):
            short = sub[col].replace("0.", ".")
            if short not in tex_text:
                errors.append(f"paper/main.tex missing submission {col}={short} ({sub['config']})")

    # 5. Check notebook JSON integrity if present
    nb_path = root / "colab" / "verify_v2_upgrades.ipynb"
    if nb_path.exists():
        nb = json.loads(nb_path.read_text())
        if nb.get("nbformat") != 4 or not isinstance(nb.get("cells"), list) or len(nb["cells"]) < 5:
            errors.append("colab/verify_v2_upgrades.ipynb is not a valid nbformat v4 notebook")
        # Ensure no accidental secrets or hardcoded host paths
        nb_str = nb_path.read_text()
        if re.search(r"/Users/[A-Za-z0-9_.-]+/", nb_str):
            errors.append("colab/verify_v2_upgrades.ipynb contains hardcoded local /Users/ path")

    return errors, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--emit-tables", action="store_true", help="Print recomputed Markdown and LaTeX tables")
    args = parser.parse_args()
    errors, summary = verify_repository(args.root)
    if args.emit_tables:
        print("=== MARKDOWN TABLE ===")
        print(format_markdown_table(summary))
        print("\n=== LATEX TABLE ===")
        print(format_latex_table(summary))
    if errors:
        print("REPOSITORY VERIFICATION FAILED:", file=sys.stderr)
        for item in errors:
            print(f"  - {item}", file=sys.stderr)
        sys.exit(1)
    print(f"Repository verification passed ({len(summary)} method groups checked).")


if __name__ == "__main__":
    main()
