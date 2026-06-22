# Predicting F1 Pit Stops

Kaggle Playground Series S6E5 的完整表格二分类方案。目标是预测车手是否会在下一圈进站，官方评价指标为 ROC-AUC。

## 项目流程

按时间顺序整理的完整实验路线见 [`PROJECT_TIMELINE.md`](PROJECT_TIMELINE.md)。

当前项目保留两类结果：

- 本地验证最强方案：5 seed CatBoost CV 融合，OOF ROC-AUC 为 0.951856。
- 当前提交方案：5 seed CatBoost 全量训练均值融合，输出为 `outputs/submission_catboost.csv`。

## 运行

```powershell
python solution.py --seed-ensemble --seeds 42,2024,3407,777,10086 --folds 3 --iterations 1800 --feature-set extended
```

最终提交融合可使用：

```powershell
python solution.py --full-train-ensemble --seeds 42,2024,3407,777,10086 --iterations 1800 --feature-set extended --verbose-train
```

输入数据位于 `data/`，运行后会在 `outputs/` 生成：

- EDA 统计表和可视化图
- 交叉验证结果与 OOF 预测
- CatBoost 模型及特征重要性
- 可提交到 Kaggle 的 `submission_catboost.csv`

## 调参与评估

项目支持可复现的 CatBoost 超参数搜索，会把每个候选的分层交叉验证分数写入
`outputs/tuning_results.csv` 和 `outputs/tuning_results.json`：

```powershell
python solution.py --tune --folds 3 --iterations 450 --trials 6 --tune-sample 120000 --feature-set extended
```

当前完整数据 3 折验证的最佳配置为：

```json
{
  "learning_rate": 0.06,
  "depth": 9,
  "l2_leaf_reg": 10,
  "random_strength": 0.4,
  "rsm": 0.95,
  "border_count": 254
}
```

当前完整训练结果：

- 平均 Fold ROC-AUC：0.950777
- 总体 OOF ROC-AUC：0.950774
- 1200 轮优化基线总体 OOF ROC-AUC：0.950592
- 原始基线总体 OOF ROC-AUC：0.950380

当前最终融合结果：

- 模型：5 个 CatBoost seed 简单平均
- Seeds：42、2024、3407、777、10086
- 融合总体 OOF ROC-AUC：0.951856
- 相对 1800 轮单模型提升：+0.001082
- 相对原始基线提升：+0.001476

当前全量训练提交结果：

- 模型：5 个 CatBoost seed 全量训练均值融合
- 训练数据：100% train
- 训练轮数：1800
- 总耗时：约 66.8 分钟
- 输出：`outputs/submission_catboost.csv`

相近参数融合结果：

- Top 参数候选：`learning_rate=0.05`、`depth=10`、`l2_leaf_reg=15`
- 参数融合总体 OOF ROC-AUC：0.951109
- 低于 5 seed 融合，因此未作为最终提交。

稳健性验证（600 轮，用于风险评估，不作为提交分数）：

- Race GroupKFold OOF ROC-AUC：0.916582
- Driver GroupKFold OOF ROC-AUC：0.948539
- Year holdout OOF ROC-AUC：0.885660

已验证但未采用的方向：

- `sequence` 时序特征：抽样验证低于 `extended`。
- `sequence_te` OOF 统计编码：抽样验证明显低于 `extended`。
- LightGBM 单模：抽样验证 ROC-AUC 约 0.9298，暂不适合融合。

详细中文分析见 `REPORT.md`。
