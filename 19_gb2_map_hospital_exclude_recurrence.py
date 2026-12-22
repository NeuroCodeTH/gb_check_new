#!/usr/bin/env python3
"""Validate two frozen C3 risk-map scores in GB2 after visit-specific recurrence exclusions."""
from __future__ import annotations

import argparse
import os
import re
import sys
import json
import traceback
from hashlib import sha256
from importlib import import_module
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
from statsmodels.stats.multitest import multipletests

from gb2_recurrence import AUDIT_FIELDS, add_recurrence_args, attach_recurrence_audit, load_recurrence, prepare_visits

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = Path("/data02/linzhenzong/GB2/Pan-neuro")
METHODS = ["equal", "volume"]
TARGET_FILES = ("gb2_validate.py", "gb2_inputs.py")
REFERENCE_SHA256 = "a1912e9822294ed87c7609051b2094cdf6074670453cd946d233ea84da547756"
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
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--source-run", type=Path, help="C3 run containing full_pca/frozen9_formula.csv for feature eligibility.")
    source.add_argument("--formula", type=Path, help="Explicit C3 full_pca/frozen9_formula.csv.")
    parser.add_argument("--out-dir", type=Path, help="New directory for a single run.")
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
    parser.add_argument("--check-only", action="store_true", help="Write input and sample audits without fitting.")
    parser.add_argument("--run18", type=Path, help="Completed run 18 containing the frozen GB2 risk-map scores.")
    parser.add_argument("--stage", choices=["check", "run", "show"], default="run")
    parser.add_argument("--c3-fdc-roi", type=Path, help="Optional expanded C3 signed ROI matrix")
    parser.add_argument("--require-c3-scale", action="store_true",
                        help="Stop if C3 scaling for both projections cannot be established")
    parser.add_argument("--min-map-roi", type=int, default=125, help="Minimum valid regions in the final 152-region score.")
    parser.add_argument("--c3-roster", type=Path, help="Complete C3 map training roster, one ID per row")
    args = parser.parse_args()
    args.explicit_source = args.source_run is not None or args.formula is not None
    args.check_only = args.check_only or args.stage == "check"
    args.project_root = args.project_root.expanduser().resolve()
    cv_root = args.project_root / "C3_CV"
    args.run18 = (args.run18 or cv_root / "results_18_gb2" / "run_20261219_222454_637105").expanduser().resolve()
    if args.formula is None and args.source_run is None:
        args.source_run = cv_root / "results_c3_7582" / "run_20261213_154153"
    if args.source_run:
        args.formula = args.source_run / "full_pca" / "frozen9_formula.csv"
    return args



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




def need(test, message):
    if not test:
        raise ValueError(message)


def digest(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def readj(path):
    return Path(path).read_text(encoding="utf-8-sig")


def save_json(path, obj):
    def convert(x):
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, pd.Index):
            return list(x)
        return str(x)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=convert), encoding="utf-8")


def save(path, df):
    df.to_csv(path, encoding="utf-8-sig", index=False)


def backend_dir(root, chosen, out):
    need(root.is_dir(), f"找不到项目根目录 {root}")
    hits, errors, incomplete = [], [], []
    if chosen:
        candidates = [chosen.expanduser().resolve()]
    else:
        print("仅在以下目录自动查找两份金桥代码", root, flush=True)
        candidates = []
        for where, dirs, files in os.walk(root, followlinks=False, onerror=errors.append):
            dirs[:] = sorted(d for d in dirs if d not in
                             {".git", "__pycache__", ".venv", "node_modules", ".ipynb_checkpoints"})
            found = set(files).intersection(TARGET_FILES)
            if len(found) == 2:
                candidates.append(Path(where).resolve())
            elif found:
                incomplete.append(str(Path(where) / next(iter(found))))
    for d in sorted(set(candidates), key=lambda x: (x.name != "C3_7582_fixed8",len(x.parts),str(x))):
        need(d == root or root in d.parents, f"代码目录在项目根目录外 {d}")
        for f in TARGET_FILES:
            need((d/f).is_file() and root in (d/f).resolve().parents, f"项目内缺少 {d/f}")
        hits.append(dict(directory=str(d), **{f:digest(d/f) for f in TARGET_FILES}))
    save_json(out / "backend_search.json", dict(pairs=hits, single_files=incomplete,
                                                skipped=[str(e) for e in errors]))
    for hit in hits:
        print("候选", hit["directory"], *(hit[f][:12] for f in TARGET_FILES))
    if not hits:
        print("仅找到单个文件", incomplete[:15], "不可读目录数", len(errors))
        raise FileNotFoundError(f"未找到同目录的 {TARGET_FILES}。请查看 {out/'backend_search.json'}")
    if len({tuple(hit[f] for f in TARGET_FILES) for hit in hits}) > 1:
        raise ValueError("候选代码内容不同。请核对后在命令末尾加 --fixed8-code '正确的目录'。")
    if errors:
        print("注意，存在未读目录，见 backend_search.json")
    return Path(hits[0]["directory"])


def load_backend(args, out, state):
    d = backend_dir(args.project_root, args.fixed8_code, out)
    args.fixed8_code = d
    sys.path.insert(0, str(d))
    backend, readers = import_module("gb2_validate"), import_module("gb2_inputs")
    for mod, name, symbols in (
        (backend, TARGET_FILES[0], ("input_paths","original_model","validate_visits","ADJUSTMENT")),
        (readers, TARGET_FILES[1], ("load_gb_features","load_gb_clinical","indexed_patients"))):
        need(Path(mod.__file__).resolve() == (d/name).resolve(), f"导入来源异常 {name}")
        need(all(hasattr(mod, key) for key in symbols), f"{name} 接口不符，要求 {symbols}")
    state["backend_sha256"] = {str(d/f):digest(d/f) for f in TARGET_FILES}
    state["nominal_covariates"] = backend.ADJUSTMENT
    print("使用金桥原函数", d, "\n原统计脚本的协变量", backend.ADJUSTMENT)
    return backend, readers


def ids(index, label):
    ndx = pd.Index(index)
    need(not isinstance(ndx, pd.MultiIndex) and not ndx.isna().any(), f"{label} ID 为空或多级索引")
    ndx = ndx.astype(str).str.strip().str.replace(r"^(\d+)\.0+$", r"\1", regex=True)
    need(ndx.is_unique and not ndx.isin(["", "nan", "None", "<NA>"]).any(), f"{label} ID 重复或为空")
    return ndx


def indexed(path):
    tab = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    names = [k for k in tab if k.lower().strip() in {"id","subject_id","selected_id","code_n"}]
    need(len(names) == 1, f"{path.name} 需要唯一 ID 列，找到 {names}")
    tab.index = ids(tab.pop(names[0]), path.name)
    return tab


def archived(args, state):
    run = args.run18
    meta = json.loads(readj(run/"run_manifest.json"))
    need(meta["status"] == "complete" and meta["stage"] == "run" and
         meta["map_column"] == "risk_map_3m" and meta["fdc"] == "abs-of-mean" and
         set(meta["variants"]) == set(METHODS), "18 版正式结果、图谱方向或方法与预期不符")
    scores = indexed(run/"GB2_map_scores.csv")[["n_map", *METHODS]].astype(float)
    need(len(scores) and scores.n_map.between(0,152).all() and (scores.n_map % 1 == 0).all(),
         "18 版评分有效分区数有误")
    need(not np.isinf(scores[METHODS].values).any(), "18 版含无穷评分")
    atlas = pd.read_csv(run/"map_and_volume.csv").set_index("ROI").sort_index()
    need(atlas.index.tolist() == list(range(1,157)) and np.isfinite(atlas.voxels).all()
         and (atlas.voxels > 0).all() and
         atlas.index[~np.isfinite(atlas.risk_map_3m)].tolist() == [113,114,127,128],
         "18 版的 4S156 体积或 152 区掩膜不符")
    state["run18"] = str(run)
    state["locked_files"] = {p.name:digest(p) for p in
                             [run/"run_manifest.json", run/"GB2_map_scores.csv", run/"map_and_volume.csv"]}
    state["map_dir"] = meta["map_dir"]
    print("18 版分数", run/"GB2_map_scores.csv", "\n影像人数", len(scores), "图谱有效区 152/156")
    return scores, atlas, Path(meta["map_dir"])


def project_c3(matrix, atlas, key, min_roi):
    # Same Fisher Z and abs(ROI mean) as 18, with pairwise finite support.
    y = atlas.risk_map_3m.to_numpy(float)
    w = atlas.voxels.to_numpy(float) if key == "volume" else np.ones(156)
    x = np.abs(matrix)
    ok = np.isfinite(x) & np.isfinite(y)
    ww = w * ok
    sw = ww.sum(axis=1, keepdims=True)
    need((ok.sum(axis=1) >= min_roi).all(), "C3 有患者图谱可用分区数不足")
    x = np.where(ok, x, 0.)
    y = np.where(ok, y, 0.)
    x -= (ww*x).sum(axis=1, keepdims=True)/sw
    y -= (ww*y).sum(axis=1, keepdims=True)/sw
    denom = np.sqrt((ww*x*x).sum(axis=1)*(ww*y*y).sum(axis=1))
    need((denom > 0).all(), "C3 存在常量空间向量")
    z = np.arctanh(np.clip((ww*x*y).sum(axis=1)/denom, -.999999, .999999))
    need(np.isfinite(z).all() and z.std(ddof=1) > 0, "C3 图谱标准差不可用")
    return {"mean": float(z.mean()), "sd": float(z.std(ddof=1)), "n": len(z)}


def check_map(atlas, mapdir):
    manifest = mapdir/"risk_map_3m_manifest.json"
    meta = json.loads(readj(manifest))
    need(meta["status"] == "complete" and float(meta["risk_sign"]) == -1 and
         float(meta["beta_m3"]) < 0, "冻结图谱方向或完成状态不一致")
    ref = pd.read_csv(mapdir/"risk_map_3m_all156_withNA.csv").set_index("ROI").sort_index()
    need(ref.index.equals(atlas.index) and np.allclose(ref.risk_map_3m, atlas.risk_map_3m,
         rtol=1e-9, atol=1e-10, equal_nan=True), "18 版与冻结图谱不一致")
    return meta


def c3_parameters(args, atlas, mapdir, state, meta):
    # The same 4S156 fit roster is essential. A different PCA run can have different IDs.
    default_dir = Path(meta["formula_file"]).parent
    roster = default_dir/"frozen9_scores.csv"
    roi = args.c3_fdc_roi or (args.project_root/"C3/FDC_NT_ABS_POS_NEG/4S156/FDC_SIGNED_ROI_mean_4S156.csv")
    if args.c3_roster:
        roster = args.c3_roster
    state["scale_inputs"] = {"roster":str(roster), "roi":str(roi)}
    c = indexed(roster)
    if "formula_id" in c:
        need(c["formula_id"].nunique() == 1 and set(c.formula_id) <=
             {"4S156_pooled_fixed9","ABS_pooled_fixed9"}, "C3 名册并非 4S156 固定九图谱")
    if "complete_nine" in c:
        flags = c["complete_nine"].str.strip().str.lower()
        need(flags.isin(["true","false","1","0","1.0","0.0"]).all(), "C3 complete_nine 字段不明确")
        c = c.loc[flags.isin(["true","1","1.0"])]
    elif not args.c3_roster:
        raise ValueError("无法识别 C3 完整九图谱名册，请用 --c3-roster 指定建模名单")
    need(len(c) > 1, "无有效 C3 评分名册")
    status = default_dir/"frozen9_status.csv"
    if status.is_file():
        record = pd.read_csv(status)
        if "formula_id" in record:
            record = record.loc[record.formula_id.eq(meta.get("formula_id","4S156_pooled_fixed9"))]
        if "n_pca" in record:
            need(len(record)==1 and len(c)==int(record.n_pca.iloc[0]), "名册人数与 4S156 冻结记录不符")
    mat = indexed(roi)
    missing = len(c.index.difference(mat.index))
    need(not missing, f"C3 ROI 表缺少冻结名单中 {missing}/{len(c)} 人，不使用部分患者推算 SD")
    arr = mat.loc[c.index, [f"ROI_{i:03d}" for i in range(1,157)]].to_numpy(float)
    state["scale_sha256"] = {str(p):digest(p) for p in [roster,roi]}
    return {k:project_c3(arr, atlas, k, args.min_map_roi) for k in METHODS}


def get_inputs(args, backend, readers, out, state):
    raw, atlas, folder = archived(args, state)
    meta = check_map(atlas, folder)
    try:
        scale = c3_parameters(args, atlas, folder, state, meta)
        unit = "C3_map_SD"
    except (FileNotFoundError, KeyError, ValueError) as err:
        if args.require_c3_scale or args.c3_roster or args.c3_fdc_roi:
            raise
        state["scale_warning"] = str(err)
        print("未确认 C3 图谱标准差", str(err), "\n改用每 1 Fisher Z，若原函数返回建模 SD 则另列 GB2 时点 SD。")
        scale = {k:{"mean":0., "sd":1., "n":0} for k in METHODS}
        unit = "raw_Fisher_Z"
    state.update(score_unit=unit, scales=scale)
    print("输入单位", unit, scale)
    use_atlas = not args.formula.is_file() and not args.explicit_source
    if use_atlas:
        args.formula = Path(meta["formula_file"])
        args.source_run = None
    need(args.formula.is_file(), f"缺少九图谱公式 {args.formula}，可用 --formula 指定原 full_pca/frozen9_formula.csv")
    paths = backend.input_paths(args)
    state["inputs"] = {k:str(v) for k,v in paths.items()}
    for k,v in paths.items():
        print("原函数输入",k,v)
    # Same nine-map availability criterion. The formula never generates the predictors.
    fname = Path(paths["formula"])
    if not use_atlas:
        features = list(load_frozen9_formula(fname).index)
    else:
        atlas_formula = pd.read_csv(fname)
        names = pd.read_csv(folder/"risk_map_3m_weights.csv")["feature_source"].tolist()
        need(len(names)==len(atlas_formula)==9 and set(names)==FEATURES and
             atlas_formula.formula_id.eq("4S156_pooled_fixed9").all() and
             set(atlas_formula.feature)==FEATURES, "冻结九图谱名单不一致")
        features = names
        state["feature_list_source"] = str(folder/"risk_map_3m_weights.csv")
        print("未找到 full_pca 公式，按 4S156 公式、冻结图谱权重表和附件的九个名称核对入组条件。")
    state["roster_formula_sha256"] = digest(fname)
    z, fa = readers.load_gb_features(paths, features, args.min_roi)
    need(z.shape[1] == 9 and set(z.columns) == FEATURES, "原函数未返回指定九项特征")
    ids(z.index,"九图谱表")
    frame, matched, ca = readers.load_gb_clinical(
        paths, z, clinical_sheet=args.clinical_sheet,
        clinical_id=args.clinical_id_col, hospital_column=args.hospital_col)
    need(frame.index.is_unique and matched.index.is_unique and
         not isinstance(frame.index, pd.RangeIndex), "金桥函数返回索引不是唯一患者 ID")
    need(set(matched.columns) == FEATURES and not len(frame.index.difference(matched.index)),
         "临床表与 matched_z 患者或列名不相符")
    matched = matched.reindex(frame.index)
    idx = ids(frame.index,"金桥临床表")
    a = raw.reindex(idx)
    a.index = frame.index
    nine = np.isfinite(matched.astype(float)).all(axis=1)
    both = (a.n_map >= args.min_map_roi) & np.isfinite(a[METHODS]).all(axis=1)
    eligible = nine & both
    count = {"n_backend":len(frame), "n_matched_18":int(a.n_map.notna().sum()),
             "n_complete_nine":int(nine.sum()), "n_both_map":int(both.sum()),
             "n_missing_18_given_nine":int((nine & a.n_map.isna()).sum()),
             "n_map_loss_given_nine":int((nine & ~both).sum()), "n_common":int(eligible.sum())}
    print("按 ID 交集核查", count)
    fa.pop("n_complete_eight",None)
    ca.pop("n_clinical_and_complete_eight",None)
    fa["n_complete_nine"] = int(np.isfinite(z.astype(float)).all(axis=1).sum())
    fa["n_usable_by_map"] = z.notna().sum().astype(int).to_dict()
    ca["n_clinical_and_complete_nine"] = int(nine.sum())
    state.update(features=fa, clinical=ca, matching=count)
    need(count["n_common"] > 0, "18 版评分与原入组患者无有效交集，请核对 ID")
    scores = pd.DataFrame(index=frame.index)
    for key in METHODS:
        s = scale[key]
        scores[key] = ((a[key]-s["mean"])/s["sd"]).where(eligible)
        need(scores[key].notna().equals(eligible) and scores[key].std() > 0, f"{key} 评分无效")
    if not args.check_only:
        export = a.assign(nine_complete=nine, common_score=eligible,
                          input_equal=scores.equal, input_volume=scores.volume)
        save(out/"gb2_map_scores.csv",export.rename_axis("id").reset_index())
    return frame, scores, paths["clinical"]


def run_visits(backend, frame, scores, recurrence_audit, model, effects, check, path):
    path.mkdir(parents=True,exist_ok=True)
    rows, audits = [], []
    for key in METHODS:
        print("预检" if check else "拟合",key,flush=True)
        # 'pc1' is the original routine's internal slot name. The values are MapScore only.
        score = scores[key].copy().rename("pc1")
        res = backend.validate_visits(frame.copy(), score, model, effects, check_only=check).copy()
        need(isinstance(res,pd.DataFrame), "原统计函数未返回结果表")
        res = attach_recurrence_audit(res, recurrence_audit)
        save(path/f"backend_{key}.csv", res)
        missing = set(SAMPLE_AUDIT_FIELDS) - set(res)
        need(not missing, f"后端审计字段缺少 {sorted(missing)}。当前字段 {res.columns.tolist()}")
        need(len(res)==3 and res.timepoint.nunique()==3, f"{key} 需要三个不同随访时点")
        visits = res.timepoint.astype(str).str.lower().str.replace(r"^(?:month|m)_?", "",regex=True)
        need(set(visits)=={"3","6","12"}, f"随访标签无法识别 {res.timepoint.tolist()}")
        res = res.iloc[np.argsort(visits.astype(int).to_numpy())].reset_index(drop=True)
        snap = res[SAMPLE_AUDIT_FIELDS].copy()
        snap.insert(0, "weighting", key)
        audits.append(snap)
        save(path/"gb2_sample_audit.csv", pd.concat(audits, ignore_index=True))
        bad = ~res.status.eq("ready" if check else "ok")
        need(not bad.any(), f"{key} 原函数返回异常\n{res.loc[bad,['timepoint','status','reason']].to_string(index=False)}")
        need((pd.to_numeric(res.n_eligible_estimable)>0).all(), "存在无可估计病例的时点")
        for cov in res.effective_covariates.astype(str).str.lower():
            need("hospital" in cov or "center" in cov or "centre" in cov or
                 "医院" in cov or "中心" in cov or re.search(r"\bc\d{3}\b", cov),
                 "无法从 effective_covariates 确认医院效应，请核对 "+str(path))
            need("mean_sdc" in cov and "mean_fdc" in cov,
                 "有效协变量中无法确认 mean_sdc 与 mean_fdc，请核对 "+str(path))
        if "n_model" in res and not check:
            need((pd.to_numeric(res.n_model)==pd.to_numeric(res.n_eligible_estimable)).all(),
                 "模型人数与可估计人数不一致")
        res["weighting"] = key
        rows.append(res)
    compare = [k for k in SAMPLE_AUDIT_FIELDS if k not in ("status","reason")]
    for field in compare:
        need(audits[0][field].astype(str).equals(audits[1][field].astype(str)),
             f"两种评分的病例或模型规格不一致 {field}")
    return pd.concat(rows, ignore_index=True), audits[0][compare].astype(str)



def numeric(row, *options):
    for k in options:
        if k in row and pd.notna(row[k]):
            return float(row[k])
    return np.nan


def report_results(res, unit):
    output = []
    for _, r in res.iterrows():
        sd = numeric(r, "score_sd_model", "pc1_sd_model")
        beta = numeric(r, "beta_per_input_unit")
        se = numeric(r, "se_per_input_unit")
        odds = numeric(r, "or_per_input_unit")
        lo = numeric(r, "or_per_input_unit_wald_low", "or_per_input_unit_ci_low")
        hi = numeric(r, "or_per_input_unit_wald_high", "or_per_input_unit_ci_high")
        if not np.isfinite(beta) and sd > 0 and not np.isfinite(odds):
            beta = numeric(r, "beta_per_model_sd") / sd
            se = numeric(r, "se_per_model_sd") / sd
        if not np.isfinite(beta) and odds>0:
            beta = np.log(odds)
        if np.isfinite(beta) and se>0:
            if np.isfinite(odds):
                need(np.isclose(odds,np.exp(beta),rtol=1e-5), "同一单位的 OR 与 beta 不一致")
            odds,lo,hi = np.exp(beta+np.array([0,-1,1])*norm.ppf(.975)*se)
        need(0<lo<=odds<=hi and np.isfinite(hi),
             f"未识别输入单位的 OR/CI，请核查 backend_*.csv，字段 {list(r.index)}")
        wald = numeric(r, "p_wald","wald_p","p_wald_raw")
        if not np.isfinite(wald) and se>0:
            wald = 2*norm.sf(abs(beta/se))
        delta = numeric(r,"delta_aic","aic_delta")
        if not np.isfinite(delta):
            delta = numeric(r,"aic_extended")-numeric(r,"aic_base")
        lrt = numeric(r,"p_lrt","lrt_p","p_lrt_raw")
        stat = numeric(r,"lrt_chi2","lrt")
        if not np.isfinite(lrt) and np.isfinite(stat):
            lrt = chi2.sf(max(0,stat),1)
        need(0<=wald<=1 and 0<=lrt<=1 and np.isfinite(delta), "未识别 P 或 ΔAIC，请检查后端原表")
        if "aic_extended" in r and "aic_base" in r:
            need(np.isclose(delta,r.aic_extended-r.aic_base,atol=1e-5), "ΔAIC 与原表不符")
        if np.isfinite(stat):
            need(np.isclose(delta,2-stat,atol=1e-3), "ΔAIC 与嵌套模型 LRT 不匹配，请检查原表")
        gb = (np.exp(np.log([odds,lo,hi])*sd)
              if np.isfinite(sd) and sd>0 else np.full(3,np.nan))
        output.append(dict(timepoint=r.timepoint,method=r.weighting,n=int(r.n_eligible_estimable),
                           unit=unit,OR=odds,ci_low=lo,ci_high=hi,p_wald=wald,
                           delta_aic=delta,p_lrt=lrt,OR_GB2_SD=gb[0],GB2_low=gb[1],GB2_high=gb[2]))
    d = pd.DataFrame(output)
    for k in ["p_wald","p_lrt"]:
        col = k+"_holm_3"
        d[col] = d.groupby("method",sort=False)[k].transform(
            lambda x:multipletests(x.to_numpy(),method="holm")[1])
        if col in res:
            need(np.allclose(d[col], res[col].astype(float),atol=1e-7), f"{col} 后端与复算不一致")
    d["month_order"] = d.groupby("method").cumcount()
    return d.sort_values(["month_order","method"]).drop(columns="month_order")


def display(out, audit, state, d=None):
    text = ["GB2 19 | 固定 C3 三个月图谱 | 分区等权 equal、体积加权 volume",
            "同一随访时点两种加权采用共同病例。只在 6、12 月按对应时点指标排除复发。",
            audit[["timepoint","n_recurrence_flagged","n_complete_case_before_recurrence",
                   "n_complete_case_excluded_recurrence"]].to_string(index=False),
            audit[["timepoint","n_valid_mrs","n_complete_case","n_excluded_exactly_separated_hospital",
                   "n_eligible_estimable","n_hospitals","group_status"]].to_string(index=False)]
    for _, row in audit.iterrows():
        text.append(f"{row.timepoint} 有效协变量 {row.effective_covariates}")
    text.append("排除医院代码及样本明细见 gb2_sample_audit.csv")
    if "scale_warning" in state:
        text.append("C3 图谱 SD 不可用，原因 "+state["scale_warning"])
    if d is not None:
        name = "该方法的 1 个 C3 图谱评分 SD" if state["score_unit"]=="C3_map_SD" else "1 个原始 Fisher Z 单位"
        text.extend(["\n[1] 较高 mRS 的 OR，按"+name+"。P 为原始值，ΔAIC = 加图谱模型 − 基础模型。"])
        def table(cols):
            return d[["timepoint","method","n"]+cols].to_string(index=False,float_format=lambda x:f"{x:.7g}")
        text.append(table(["OR","ci_low","ci_high","p_wald","delta_aic","p_lrt"]))
        if d.OR_GB2_SD.notna().all():
            text.extend(["\n[2] 同一模型改按该时点 GB2 建模样本的 1 个图谱评分 SD 表示",
                         table(["OR_GB2_SD","GB2_low","GB2_high"])])
        text.extend(["\n[3] 各加权方案内，Wald 与 LRT 各自按三个时点进行 Holm 校正",
                     table(["p_wald_holm_3","p_lrt_holm_3"]),
                     "本版仅检验关联，未重新估计折外预测增益。"])
    text.append("结果目录 "+str(out))
    body = "\n".join(text)+"\n"
    (out/"summary.txt").write_text(body,encoding="utf-8")
    print(body,flush=True)


def execute(args, out, state):
    need(3<=args.min_roi<=156 and 3<=args.min_map_roi<=152, "分区数阈值超出范围")
    backend, readers = load_backend(args, out, state)
    frame, scores, clinical_path = get_inputs(args, backend, readers, out, state)
    core, model, effects = backend.original_model(args.model_code)
    masks, recurrence = load_recurrence(args, clinical_path, readers, frame.index)
    need(scores["equal"].notna().equals(scores["volume"].notna()), "两种评分的可用病例不同")
    model_frame, recurrence_audit = prepare_visits(frame, scores["equal"], masks, backend, model)
    state["recurrence"] = recurrence
    state["model_modules"] = [str(getattr(x,"__file__",type(x).__name__)) for x in (core,model,effects)]
    save_json(out/"run_manifest.json",state)
    pre = out if args.check_only else out/"preflight"
    _, audit = run_visits(backend, model_frame, scores, recurrence_audit, model, effects, True, pre)
    display(pre, audit, state)
    if args.check_only:
        state["status"] = "ready"
        return
    state["status"] = "fitting"
    save_json(out/"run_manifest.json",state)
    results, actual = run_visits(backend, model_frame, scores, recurrence_audit, model, effects, False, out)
    need(audit.equals(actual), "预检与正式模型的样本或协变量不同，详见两份 gb2_sample_audit.csv")
    summary = report_results(results, state["score_unit"])
    save(out/"gb2_map_mrs_ordinal.csv",summary)
    display(out, actual, state, summary)
    state["status"] = "complete"


def main():
    os.umask(0o077)
    args = parse_args()
    parent = HERE/"results_19_gb2_hospital_exclude_recurrence"
    if args.stage == "show":
        runs = [args.out_dir] if args.out_dir else sorted(parent.glob("run_*"),reverse=True)
        if not runs:
            sys.exit("未找到正式结果，请先执行 --stage run")
        folder = runs[0]
        meta = json.loads(readj(folder/"run_manifest.json"))
        if meta["status"] != "complete":
            sys.exit(f"最近一次正式运行状态 {meta['status']}，见 {folder}。{meta.get('error','')}")
        print(readj(folder/"summary.txt"))
        return 0
    stage = "check" if args.check_only else "run"
    out = args.out_dir or parent/(stage+"_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out = out.expanduser().resolve()
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    args.out_dir = out
    print("独立目录",out,flush=True)
    state = dict(status="checking", stage=stage, script_sha256=digest(__file__),
                 gb2_fixed9_entry_sha256=REFERENCE_SHA256, args=vars(args).copy(),
                 predictor="18 frozen risk_map_3m similarity, separate equal / volume",
                 eligibility="GB2 fixed9 nine complete + both valid map scores on the same IDs",
                 model="Original GB2 validate_visits, hospital FE and separation handling",
                 multiplicity="Holm 3 follow-ups within each weighting separately for each test",
                 p_primary="raw two-sided Wald and nested LRT", cv=False)
    try:
        execute(args,out,state)
    except Exception as e:
        state.update(status="incomplete",error=f"{type(e).__name__}: {e}")
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8")
        print("已停止",state["error"],"\n诊断",out/"error.txt",file=sys.stderr,flush=True)
        return 2
    finally:
        save_json(out/"run_manifest.json",state)
    print("完成",state["status"],out,flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
