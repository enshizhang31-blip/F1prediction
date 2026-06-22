# F1 下一圈进站预测项目流程时间线

本文按项目推进顺序整理当前 F1 pit stop 预测方案，便于复现实验路线和后续继续优化。

## 1. 项目任务确认

项目来自 Kaggle Playground Series S6E5：Predicting F1 Pit Stops。目标是根据车手当前圈的比赛状态、轮胎信息、圈速变化和赛道信息，预测车手是否会在下一圈进站。

- 任务类型：有监督二分类
- 目标列：`PitNextLap`
- 评价指标：ROC-AUC
- 训练集规模：439,140 行
- 测试集规模：188,165 行
- 正例比例：约 19.90%

## 2. 数据检查与 EDA

首先检查训练集和测试集字段、缺失值、重复行和目标分布。数据没有缺失值和重复行，因此没有做删除或插补。`id` 只作为样本标识，训练时删除，生成提交文件时保留。

随后完成基础统计与可视化：

- `outputs/descriptive_statistics.csv`：字段统计信息
- `outputs/target_rate_by_compound.csv`：不同轮胎配方的进站率
- `outputs/target_rate_by_race.csv`：不同赛道的进站率
- `outputs/target_rate_by_year.csv`：不同年份的进站率
- `outputs/target_and_compound.png`：目标分布与轮胎配方进站率
- `outputs/target_rate_by_race.png`：赛道进站率
- `outputs/correlation_heatmap.png`：数值特征相关性热力图

EDA 显示，进站概率与轮胎寿命、比赛阶段、轮胎配方、赛道和 stint 有明显关系。因此后续模型重点使用这些领域信息。

## 3. CatBoost 基线建立

项目主模型选择 CatBoostClassifier。原因是数据里包含 `Driver`、`Race`、`Compound` 等类别特征，CatBoost 可以原生处理类别变量，避免高维独热编码带来的稀疏性。

初始方案使用 3 折 StratifiedKFold 交叉验证，并以 ROC-AUC 作为本地评估指标。原始基线总体 OOF ROC-AUC 为：

- 原始 CatBoost 基线：0.950380

该结果已经明显优于随机预测，说明当前特征和 CatBoost 对该任务有效。

## 4. 领域特征扩展

在原始字段基础上构造 `extended` 特征集，主要包括比赛进度、剩余圈数、轮胎老化比例、退化速度和类别交互。

代表性特征包括：

- `EstimatedRaceLaps`
- `LapsRemaining`
- `TyreAgeRatio`
- `DegradationPerTyreLap`
- `AbsPositionChange`
- `LapTimePerTyreLap`
- `Race_Year`
- `Race_Compound`
- `Driver_Compound`
- `Compound_Stint`
- `Race_Stint`
- `Race_Year_Compound`

这些特征对应真实比赛中的策略因素：比赛阶段、轮胎使用程度、赛道差异、车手差异和轮胎配方差异。

## 5. CatBoost 局部调参

在 CatBoost 基线上做局部超参数搜索，不做大范围盲目搜索。最终保留的参数为：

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

训练轮数从 1200 提高到 1800，并使用早停控制过拟合。关键结果如下：

- 原始基线总体 OOF ROC-AUC：0.950380
- 1200 轮优化方案总体 OOF ROC-AUC：0.950592
- 1800 轮单模型总体 OOF ROC-AUC：0.950774

调参和增加训练轮数带来了稳定但幅度较小的提升。

## 6. 不同方向的对照实验

后续测试了多个可能提分方向，但没有作为最终主线：

- `sequence` 时序特征：抽样验证低于 `extended`
- `sequence_te` 统计编码：抽样验证明显变差
- LightGBM 单模：抽样 ROC-AUC 约 0.9298，弱于 CatBoost
- 相近参数融合：总体 OOF ROC-AUC 为 0.951109，低于多 seed 融合
- seed + param blend：比 seed ensemble 只高约 0.000020，提升过小

因此项目没有继续投入普通 LightGBM 单模、当前版本时序特征和统计编码路线。

## 7. 多 seed CV 融合

在确定 `extended + CatBoost best params + 1800 iterations` 后，使用多个随机种子重复 3 折训练，再对 OOF 和测试集预测做平均融合。

使用的 seeds：

- 42
- 2024
- 3407
- 777
- 10086

5 seed CV 融合结果：

- 融合总体 OOF ROC-AUC：0.951856
- 相对 1800 轮单模型提升：+0.001082
- 相对原始基线提升：+0.001476

这是当前有本地 OOF 证明的最强验证方案。

## 8. 稳健性验证

为了判断随机分层验证是否过于乐观，补充了分组验证和年份留出验证。该步骤用于风险评估，不作为直接提交分数。

结果如下：

- Race GroupKFold OOF ROC-AUC：0.916582
- Driver GroupKFold OOF ROC-AUC：0.948539
- Year holdout OOF ROC-AUC：0.885660

结论是：模型对车手维度相对稳定，但对未知赛道或年份分布变化更敏感。最终报告中需要说明这种泛化风险。

## 9. 榜单差距评估

本地 leaderboard 快照中，Public 榜首约为 0.95497。当前 5 seed CV 融合 OOF 为 0.951856，仍有约 0.0031 的差距。

无法从排行榜反推榜首代码，但从表格竞赛常见做法看，高分方案通常会在确定交叉验证方案后，使用全部训练数据重新训练提交模型。当前 CV 模型每折只使用约三分之二训练数据，因此下一步优先补全量训练。

## 10. 全量训练 5 seed 提交融合

在 `solution.py` 中新增 `--full-train-ensemble` 入口。该流程不再划分交叉验证折，而是每个 seed 都使用 100% 训练集训练 CatBoost，然后对测试集预测做平均。

正式训练命令：

```powershell
python solution.py --full-train-ensemble --seeds 42,2024,3407,777,10086 --iterations 1800 --feature-set extended --verbose-train
```

输出文件：

- `outputs/ensemble/full_seed_<seed>_test_predictions.csv`
- `outputs/ensemble/full_seed_<seed>_results.json`
- `outputs/ensemble/full_train_ensemble_submission.csv`
- `outputs/ensemble/full_train_rank_average_submission.csv`
- `outputs/ensemble/full_train_ensemble_summary.json`
- `outputs/submission_catboost.csv`

训练结果摘要：

- 使用 seeds：42、2024、3407、777、10086
- iterations：1800
- feature set：`extended`
- 总耗时：4006.33 秒，约 66.8 分钟
- 测试集预测均值：0.198345
- 预测最小值：0.000076
- 预测最大值：0.994557

全量训练没有 OOF 分数，因此不能直接用本地 OOF 证明一定优于 0.951856。它的意义是更充分利用训练数据，生成更适合 Kaggle 提交的最终预测。

## 11. 当前最终方案

当前项目保留两类结果：

- 本地验证最强方案：5 seed CatBoost CV 融合，OOF ROC-AUC 为 0.951856
- 当前提交方案：5 seed CatBoost 全量训练均值融合，输出为 `outputs/submission_catboost.csv`

后续如果继续提分，优先考虑：

- 提交并比较全量训练均值融合与 rank average 融合
- 基于错误样本分析构造更稳健的赛道和比赛阶段特征
- 继续验证模型在 Race 和 Year 分布变化下的泛化能力
