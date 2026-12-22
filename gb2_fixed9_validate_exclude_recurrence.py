#!/usr/bin/env python3
"""Validate frozen C3 nine-map PC1 in GB2 after visit-specific recurrence exclusions."""

from __future__ import annotations

import argparse
from hashlib import sha256
from importlib import import_module
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

from gb2_recurrence import AUDIT_FIELDS, add_recurrence_args, attach_recurrence_audit, load_recurrence, prepare_visits

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = Path("/data02/linzhenzong/GB2/Pan-neuro")
FEATURES = {
    "5ht1a_way_hc36_savli",
    "5ht1b_p943_hc65_gallezot",
    "5ht2a_cimbi_hc29_beliveau",
    "5ht4_sb20_hc59_beliveau",
    "5ht6_gsk_hc30_radhakrishnan",
    "5htt_dasb_hc100_beliveau",
    "a4b2_flubatine_hc30_hillmer",
    "gabaa-bz_flumazenil_hc16_norgaard",
    "mglur5_abp_hc22_rosaneto",
}
WEIGHT = "unit_pc1_fisher_z_weight"
INTERCEPT = "unit_pc1_intercept"
MEAN = "fisher_z_mean"
SCALE = "fisher_z_scale_ddof0"
CENTER = "pca_center_z"
LOADING = "oriented_pc1_weight"
RAW_MEAN = "raw_pc1_mean"
RAW_SD = "raw_pc1_sd_ddof1"
SAMPLE_AUDIT_FIELDS = [
    "timepoint", "n_original_analysis_roster", *AUDIT_FIELDS, "n_valid_mrs", "n_complete_case",
    "n_eligible_estimable", "n_excluded_exactly_separated_hospital",
    "separated_hospital_codes", "n_mrs_levels", "n_hospitals", "n_treatment_groups",
    "group_status", "effective_covariates", "status", "reason",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source-run", type=Path, help="C3 run containing full_pca/frozen9_formula.csv.")
    source.add_argument("--formula", type=Path, help="Explicit C3 full_pca/frozen9_formula.csv.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--fixed8-code", type=Path, help="Directory of the existing GB2 validation code.")
    parser.add_argument("--model-code", type=Path, help="Override the distributed legacy/core model directory.")
    parser.add_argument("--gb-root", type=Path, help="Default: PROJECT_ROOT/GB2.")
    for field in ("fisher-z", "roi-counts", "c3-pet", "gb-pet", "clinical", "mean-fdc", "mean-sdc", "roster"):
        parser.add_argument(f"--{field}", type=Path)
    parser.add_argument("--clinical-sheet", default="Sheet1")
    parser.add_argument("--clinical-id-col", default="ID")
    add_recurrence_args(parser)
    parser.add_argument("--hospital-col", help="Explicit Cxxx column if center aliases are ambiguous.")
    parser.add_argument("--min-roi", type=int, default=125, help="Minimum paired ROIs per map (default: 125).")
    parser.add_argument("--check-only", action="store_true", help="Write input and sample audits to OUT/preflight.")
    args = parser.parse_args()
    if args.source_run:
        args.formula = args.source_run / "full_pca" / "frozen9_formula.csv"
    return args


def load_backend(path, project_root):
    candidates = (path,) if path is not None else (
        project_root / "C3_CV" / "supplement_TH" / "C3_7582_fixed8",
        HERE.parent / "C3_7582_fixed8",
    )
    for candidate in candidates:
        directory = candidate.expanduser().resolve()
        if all((directory / name).is_file() for name in ("gb2_validate.py", "gb2_inputs.py")):
            sys.path.insert(0, str(directory))
            return import_module("gb2_validate"), import_module("gb2_inputs")
    searched = ", ".join(str(item) for item in candidates)
    raise FileNotFoundError(f"Set --fixed8-code to the directory with gb2_validate.py and gb2_inputs.py. Checked: {searched}")


def load_frozen9_formula(path):
    table = pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")
    numeric_columns = (MEAN, SCALE, CENTER, LOADING, RAW_MEAN, RAW_SD, WEIGHT, INTERCEPT)
    required = {"formula_id", "mode", "formula_scope", "feature_order", "feature", *numeric_columns}
    if not required.issubset(table):
        raise ValueError(f"C3 fixed-nine formula lacks columns {sorted(required - set(table))}")
    if (len(table) != 9 or set(table["feature"]) != FEATURES or
            not table["formula_id"].eq("ABS_pooled_fixed9").all() or
            not table["mode"].eq("ABS").all() or not table["formula_scope"].eq("pooled").all()):
        raise ValueError("Expected the nine features of the C3 full_pca ABS_pooled_fixed9 formula")
    table = table.sort_values("feature_order").set_index("feature")
    if table["feature_order"].tolist() != list(range(1, 10)):
        raise ValueError("C3 frozen feature order must be 1–9")
    table[list(numeric_columns)] = table[list(numeric_columns)].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(table[list(numeric_columns)].to_numpy()).all():
        raise ValueError("Nonfinite parameters in the frozen PC1 formula")
    if any(table[column].nunique() != 1 for column in (INTERCEPT, RAW_MEAN, RAW_SD)):
        raise ValueError("Inconsistent repeated parameters in the frozen PC1 formula")
    raw_sd = float(table[RAW_SD].iat[0])
    if table[SCALE].le(0).any() or raw_sd <= 0:
        raise ValueError("Training feature scales and C3 PC1 SD must be positive")
    expected_weight = table[LOADING] / table[SCALE] / raw_sd
    expected_intercept = (-((table[MEAN] / table[SCALE] + table[CENTER]) * table[LOADING]).sum()
                          - table[RAW_MEAN].iat[0]) / raw_sd
    if (not np.allclose(table[WEIGHT], expected_weight, atol=1e-10, rtol=1e-10)
            or not np.isclose(table[INTERCEPT].iat[0], expected_intercept, atol=1e-10, rtol=1e-10)):
        raise ValueError("The Fisher Z coefficients do not reproduce the frozen C3 PCA formula")
    return table


def execute(args):
    if not 3 <= args.min_roi <= 156:
        raise ValueError("GB2 minimum valid ROI count must lie between 3 and 156")
    backend, readers = load_backend(args.fixed8_code, args.project_root)
    paths = backend.input_paths(args)
    formula = load_frozen9_formula(paths["formula"])
    fisher_z, feature_audit = readers.load_gb_features(paths, list(formula.index), args.min_roi)
    complete_nine = int(fisher_z.notna().all(axis=1).sum())
    frame, matched_z, clinical_audit = readers.load_gb_clinical(
        paths, fisher_z, clinical_sheet=args.clinical_sheet,
        clinical_id=args.clinical_id_col, hospital_column=args.hospital_col,
    )
    score = backend.frozen_score(matched_z, formula)

    feature_audit.pop("n_complete_eight", None)
    feature_audit["n_complete_nine"] = complete_nine
    feature_audit["n_usable_by_map"] = fisher_z.notna().sum().astype(int).to_dict()
    clinical_audit.pop("n_clinical_and_complete_eight", None)
    clinical_audit["n_clinical_and_complete_nine"] = int(score.notna().sum())

    core, model, effects = backend.original_model(args.model_code)
    masks, recurrence = load_recurrence(args, paths["clinical"], readers, frame.index)
    model_frame, recurrence_audit = prepare_visits(frame, score, masks, backend, model)
    out = args.out_dir.expanduser().resolve()
    if args.check_only:
        out = out / "preflight"
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    results = backend.validate_visits(model_frame, score, model, effects, check_only=args.check_only)
    results = attach_recurrence_audit(results, recurrence_audit)
    expected = "ready" if args.check_only else "ok"
    complete = results["status"].eq(expected).all()
    core.write_csv(out / "gb2_sample_audit.csv", results[SAMPLE_AUDIT_FIELDS])
    if not args.check_only:
        core.write_csv(out / "gb2_pc1_scores.csv", score.rename_axis("id").reset_index())
        core.write_csv(out / "gb2_pc1_mrs_ordinal.csv", results)
    core.write_json(out / "gb2_validation_manifest.json", {
        "status": ("ready" if args.check_only else "complete") if complete else "incomplete",
        "analysis": "C3 fixed-nine 4S156 ABS FDC–NT external association validation",
        "inputs": {key: str(value) for key, value in paths.items()},
        "backend": str(Path(backend.__file__).resolve()),
        "c3_formula_id": "ABS_pooled_fixed9",
        "c3_formula_sha256": sha256(paths["formula"].read_bytes()).hexdigest(),
        "pca_fit_cohort": "C3",
        "score_unit": "one C3 discovery PC1 SD",
        "c3_map_order": list(formula.index),
        "nominal_covariates": backend.ADJUSTMENT,
        "hospital_handling": "Cxxx fixed effects; center-constant treatment group absorbed by those effects",
        "separation_handling": "Hospitals with only the lowest or highest mRS are excluded from both matched fits and audited by visit",
        "p_multiplicity": "Holm across three follow-ups separately for Wald and paired nested LRT",
        "features": feature_audit,
        "clinical": clinical_audit,
        "recurrence": recurrence,
        "visits": results[["timepoint", "status", "reason"]].to_dict("records"),
    })
    print(f"GB2 fixed-nine output: {out}", flush=True)
    for row in results.loc[~results["status"].eq(expected)].itertuples():
        print(f"{row.timepoint}: {row.reason}", file=sys.stderr)
    return 0 if complete else 2


def main():
    os.umask(0o077)
    try:
        return execute(parse_args())
    except (ValueError, OSError, KeyError, ImportError, ArithmeticError, np.linalg.LinAlgError) as exc:
        print(f"GB2 4S156 fixed-nine validation with recurrence exclusions: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
