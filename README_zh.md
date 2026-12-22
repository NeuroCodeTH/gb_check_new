# GB2 外部验证的按访视复发排除

本目录有两个独立入口，共用 `gb2_recurrence.py`。

| 入口 | GB2 回归中的影像变量 | 主要结果 |
| --- | --- | --- |
| `gb2_fixed9_validate_exclude_recurrence.py` | 以 C3 冻结公式计算的 GB2 患者级九项 FDC–NT PC1，单位为 1 个 C3 PC1 标准差 | `gb2_pc1_mrs_ordinal.csv` |
| `19_gb2_map_hospital_exclude_recurrence.py` | GB2 FDC 空间分布与固定 C3 三个月风险图谱的相似度，分区等权和体积加权分别拟合 | `gb2_map_mrs_ordinal.csv` |

风险图谱验证读取既有第 18 步的冻结评分和图谱。两个入口均复用上一版的 GB2 数据读取、医院固定效应和有序 Logistic 回归后端，在逐访视有效 mRS、完整病例和医院分离筛选前应用复发规则。每个时点的基础模型及扩展模型使用同一批病例。Wald 和似然比检验分别跨三个访视作 Holm 校正，图谱分析分别按两种权重计算。

## 排除规则

| mRS 随访 | 从该访视基础模型和扩展模型中排除 |
| --- | --- |
| 3 个月 | 沿用原有筛选 |
| 6 个月 | `m6_IS = 1` 或 `m6_ICH = 1` |
| 12 个月 | `m12_IS = 1` 或 `m12_ICH = 1` |

同一患者的两个指标均为 1 时只计一次。按对应访视判断，6 月阳性只有在 12 月指标也阳性时才会同时触发 12 月排除。旧 GB2 流程曾在 12 月合并使用 6 月和 12 月指标。本次按给定的四个字段分访视处理。任一字段为 1 就排除，即使另一字段缺失。两项均未录得 1 时保留病例，并在清单记录缺失或非 0/1 编码。

默认读模型所用的 GB2 临床工作簿和工作表，按 GB2 患者 ID 对齐。可用 `--recurrence-file` 指定单独的 Excel、CSV 或 TSV，表内须包含唯一 ID 和四个复发字段。Excel 默认取第一张表，可用 `--recurrence-sheet` 指定表名。若复发表 ID 列名与临床表不同，使用 `--recurrence-id-col`。缺少必需字段、重复 ID 或两表 ID 完全不匹配时，脚本停止并报错。

## 远端运行

将解压得到的 `gb2_recurrence_validation` 目录放到已保存原始运行的远端 `C3_CV` 下。以下命令沿用归档中的 GB2 输入路径、第 18 步风险图谱评分和原医院固定效应后端。若原模型代码另存，可在两条命令中用 `--model-code` 指向包含 `08_run_repeated_cv.py`、`11_fold_effects_freeze9.py` 和 `upstream` 的目录。

```bash
conda activate r2sn

root=/data02/linzhenzong/GB2/Pan-neuro
cv="$root/C3_CV"
code="$cv/gb2_recurrence_validation"
backend="$cv/supplement_TH/C3_7582_fixed8"
c3_run="$cv/results_c3_7582/run_20261213_154153"
run18="$cv/results_18_gb2/run_20261219_222454_637105"
out="$cv/results_gb2_exclude_recurrence_$(date +%Y%m%d_%H%M%S)"

python -Bu "$code/gb2_fixed9_validate_exclude_recurrence.py" \
  --project-root "$root" --source-run "$c3_run" --fixed8-code "$backend" \
  --out-dir "$out/pc1_check" --check-only &&
python -Bu "$code/19_gb2_map_hospital_exclude_recurrence.py" \
  --project-root "$root" --source-run "$c3_run" --fixed8-code "$backend" \
  --run18 "$run18" --require-c3-scale --out-dir "$out/map_check" --stage check
```

预检通过后，在同一终端运行正式模型。预检结果分别在 `$out/pc1_check/preflight/` 和 `$out/map_check/`。若使用与旧版相同的原始输入，可核对两个入口 3 月的最终样本仍为 11,045 人。3 月的 OR、区间和原始 P 值应保持一致。跨访视重新进行 Holm 校正后，3 月的校正 P 值可能随 6 月和 12 月的结果变化。

```bash
python -Bu "$code/gb2_fixed9_validate_exclude_recurrence.py" \
  --project-root "$root" --source-run "$c3_run" --fixed8-code "$backend" \
  --out-dir "$out/pc1" &&
python -Bu "$code/19_gb2_map_hospital_exclude_recurrence.py" \
  --project-root "$root" --source-run "$c3_run" --fixed8-code "$backend" \
  --run18 "$run18" --require-c3-scale --out-dir "$out/map" --stage run
```

`--require-c3-scale` 要求从原 C3 冻结名册和 ROI 文件计算两种图谱相似度的 C3 标准差，确保图谱 OR 使用每 1 个 C3 标准差的单位。

## 样本核对

两套结果均写出 `gb2_sample_audit.csv`。`n_recurrence_flagged` 是该访视在匹配临床名册内标记为复发的人数。`n_valid_mrs_excluded_recurrence` 是有有效 mRS 的复发人数。`n_complete_case_excluded_recurrence` 是真正从该访视完整病例中移除的人数，之后的医院分离排除另计。`n_eligible_estimable` 是最终模型的分析人数。

PC1 的 `gb2_validation_manifest.json` 和图谱的 `run_manifest.json` 记录每项复发字段缺失、非 0/1 编码、两项同时为 1 以及复发表 ID 匹配情况。既有 PC1 和图谱评分仍可按患者导出，排除规则用于逐访视的结局模型。
