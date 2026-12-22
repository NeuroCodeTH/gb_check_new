"""Apply visit-specific recurrence exclusions to the common GB2 model inputs."""

from pathlib import Path

import pandas as pd


VISITS = ("m3", "m6", "m12")
FLAGS = {"m6": ("m6_is", "m6_ich"), "m12": ("m12_is", "m12_ich")}
AUDIT_FIELDS = [
    "n_recurrence_flagged", "n_valid_mrs_before_recurrence", "n_valid_mrs_excluded_recurrence",
    "n_complete_case_before_recurrence", "n_complete_case_excluded_recurrence",
]


def add_recurrence_args(parser):
    parser.add_argument("--recurrence-file", type=Path,
                        help="Optional separate Excel/CSV/TSV with GB2 ID and the four recurrence fields.")
    parser.add_argument("--recurrence-sheet", help="Excel sheet in --recurrence-file; default: first sheet.")
    parser.add_argument("--recurrence-id-col", help="ID column in --recurrence-file; default: --clinical-id-col.")


def load_recurrence(args, clinical_path, readers, index):
    if args.recurrence_file is None and (args.recurrence_sheet is not None or args.recurrence_id_col is not None):
        raise ValueError("--recurrence-sheet and --recurrence-id-col require --recurrence-file")
    if not index.is_unique or index.hasnans:
        raise ValueError("Expected unique GB2 clinical IDs before recurrence screening")
    path = Path(args.recurrence_file or clinical_path).expanduser().resolve()
    sheet = args.clinical_sheet if args.recurrence_file is None else args.recurrence_sheet
    id_column = args.recurrence_id_col or args.clinical_id_col
    raw = readers.indexed_patients(path, sheet=sheet, id_column=id_column)
    required = [field for fields in FLAGS.values() for field in fields]
    missing = [field for field in required if field not in raw]
    if missing:
        raise ValueError(f"Missing GB2 recurrence fields in {path}: {', '.join(missing)}. "
                         "Supply the original clinical export or use --recurrence-file.")
    n_unmatched = int((~index.isin(raw.index)).sum())
    if n_unmatched == len(index):
        raise ValueError(f"GB2 clinical roster has no IDs in common with recurrence source {path}")
    if args.recurrence_file is None and n_unmatched:
        raise ValueError("GB2 clinical roster IDs were lost when re-reading its recurrence columns")

    source = raw.loc[:, required].reindex(index).astype("string")
    source = source.apply(lambda values: values.str.strip().replace("", pd.NA))
    codes = source.apply(pd.to_numeric, errors="coerce")
    yes = codes.eq(1).fillna(False)
    known = (yes | codes.eq(0)).fillna(False)
    masks = {}
    visit_counts = {}
    for visit, fields in FLAGS.items():
        is_field, ich_field = fields
        recurrent = (yes[is_field] | yes[ich_field]).astype(bool)
        masks[visit] = recurrent
        visit_counts[visit] = {
            "n_is_1": int(yes[is_field].sum()),
            "n_ich_1": int(yes[ich_field].sum()),
            "n_both_1": int((yes[is_field] & yes[ich_field]).sum()),
            "n_recurrence_flagged": int(recurrent.sum()),
            "n_without_confirmed_recurrence_with_missing_or_nonbinary_flags": int(
                (~recurrent & ~known.loc[:, list(fields)].all(axis=1)).sum()
            ),
        }
    audit = {
        "file": str(path),
        "sheet": sheet,
        "id_column": id_column,
        "policy": "Exclude only if either IS or ICH equals 1 for that outcome visit. "
                  "Do not carry flags across visits. Missing or other values do not trigger exclusion.",
        "n_clinical_roster": len(index),
        "n_missing_recurrence_source_id": n_unmatched,
        "fields": {
            field: {
                "n_missing": int(source[field].isna().sum()),
                "n_other_nonmissing_code": int((source[field].notna() & ~known[field]).sum()),
            }
            for field in required
        },
        "visits": visit_counts,
    }
    return masks, audit


def prepare_visits(frame, score, masks, backend, model):
    """Mask recurrent patients' outcome only at the matching visit before model selection."""
    masked = frame.copy()
    masks_ok = all(mask.index.equals(frame.index) for mask in masks.values())
    if not score.index.equals(frame.index) or set(masks) != set(FLAGS) or not masks_ok:
        raise ValueError("Recurrence flags, score and GB2 clinical IDs must be aligned")
    complete_predictors = frame.loc[:, list(backend.ADJUSTMENT)].notna().all(axis=1) & score.notna()
    rows = []
    for visit in VISITS:
        outcome = f"{visit}_mrs"
        valid = model.valid_mrs(frame[outcome]).notna()
        recurrent = masks[visit] if visit in FLAGS else pd.Series(False, index=frame.index)
        complete = valid & complete_predictors
        rows.append({
            "timepoint": visit,
            "n_recurrence_flagged": int(recurrent.sum()),
            "n_valid_mrs_before_recurrence": int(valid.sum()),
            "n_valid_mrs_excluded_recurrence": int((valid & recurrent).sum()),
            "n_complete_case_before_recurrence": int(complete.sum()),
            "n_complete_case_excluded_recurrence": int((complete & recurrent).sum()),
        })
        if visit in FLAGS:
            masked[outcome] = frame[outcome].mask(recurrent)
    return masked, pd.DataFrame(rows)


def attach_recurrence_audit(results, audit):
    """Join the recurrence audit and check it against the backend's complete-case sample."""
    result = results.merge(audit, on="timepoint", how="left", validate="one_to_one")
    if set(result["timepoint"]) != set(VISITS) or len(result) != len(VISITS):
        raise ValueError("GB2 backend result is missing a recurrence-audited outcome visit")
    for column in ("n_valid_mrs", "n_complete_case"):
        expected = result[f"{column}_before_recurrence"] - result[f"{column}_excluded_recurrence"]
        if not pd.to_numeric(result[column]).eq(expected).all():
            raise ValueError(f"GB2 backend and recurrence audit disagree on {column}")
    return result
