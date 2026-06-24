# F1 Pit Stop Aggressive Improvement Plan

## Baseline

- Competition: Kaggle Playground Series S6E5
- Metric: ROC-AUC
- Current proven local baseline: `extended + CatBoost tuned params + 5 seed blend`
- Baseline OOF AUC: `0.951856`
- Promotion threshold: `0.952156`
- Latest GPU `leaderboard_v2` weighted OOF AUC: `0.9502186077`
- Latest GPU `aggressive_v4` greedy OOF AUC: `0.952504164`
- `aggressive_v5` promotion threshold: `0.952704164`
- Latest GPU issue: CatBoost GPU cannot use `rsm`, and the previous LGBM/XGB branches showed weak OOF plus unstable prediction distributions.

## Aggressive Methods

- Run GPU-safe CatBoost parameter search without `rsm`.
- Compare `extended`, `extended_stats`, and `stint_history_v3` feature families.
- Add target-free adversarial sample weighting to emphasize train rows that look more like test rows.
- Gate LGBM/XGB strictly: they must be close to CatBoost OOF and pass prediction-distribution checks before blending.
- Save member OOF/test matrices and produce weighted, equal, rank, greedy, and CV logistic stacker candidates.
- Allow high-confidence pseudo-label training, but keep pseudo outputs separate from automatic default-submission promotion.

## aggressive_v5 Plan

- Keep `aggressive_v4` greedy as the rollback anchor and require non-pseudo OOF >= `0.952704164` before replacing `outputs/submission_catboost.csv`.
- Search around the proven `extended_catboost_05` neighborhood with GPU-safe CatBoost params only: no `rsm`, depth `7/8/9`, learning rate `0.055/0.065/0.075/0.085`, L2 `5/7/9/11`, bagging temperature `0.15/0.25/0.4`.
- Add `extended_v5_compact`: compact row-level ratios, stint lap approximations, Race-Year-Compound lap time/position z-scores, and compound degradation residuals.
- Preserve LGBM/XGB as diversity models: allow slightly lower single-model OOF when prediction sanity passes, then let blend gain decide their usefulness.
- Add same-candidate correlation pruning and `logit_coordinate` blend beside weighted/equal/rank/greedy/stack outputs.
- Run pseudo-label candidates separately from promotion using the current v4 greedy submission as the source.

## Run Log

| Time | Run | Mode | Models | Feature Sets | Best Blend | Best OOF | Promoted | Output |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-06-24T01:50:03 | `aggressive_v4` | standard | catboost,lgbm,xgb | extended,extended_stats,stint_history_v3 | greedy | 0.952504164 | yes | `outputs/aggressive_v4/aggressive_v4_greedy_submission.csv` |
| 2026-06-23T19:29:10 | `aggressive_v4` | standard | catboost,lgbm,xgb | extended,extended_stats,stint_history_v3 | weighted | 0.950525241 | no | `outputs/aggressive_v4/aggressive_v4_submission.csv` |
| 2026-06-23T17:40:03 | `aggressive_v4` | standard | catboost | extended,extended_stats | weighted | 0.935636769 | no | `outputs/aggressive_v4/aggressive_v4_submission.csv` |

## Candidate Submissions

| Time | File | Local OOF | Public LB | Notes |
| --- | --- | --- | --- | --- |
| 2026-06-24T01:50:03 | `outputs/aggressive_v4/aggressive_v4_submission.csv` | 0.952424865 |  | weighted blend |
| 2026-06-24T01:50:03 | `outputs/aggressive_v4/aggressive_v4_equal_submission.csv` | 0.952272460 |  | equal blend |
| 2026-06-24T01:50:03 | `outputs/aggressive_v4/aggressive_v4_rank_submission.csv` | 0.952239966 |  | rank blend |
| 2026-06-24T01:50:03 | `outputs/aggressive_v4/aggressive_v4_greedy_submission.csv` | 0.952504164 |  | greedy blend |
| 2026-06-24T01:50:03 | `outputs/aggressive_v4/aggressive_v4_stack_submission.csv` | 0.952397839 |  | stack blend |
| 2026-06-23T19:29:10 | `outputs/aggressive_v4/aggressive_v4_submission.csv` | 0.950525241 |  | weighted blend |
| 2026-06-23T19:29:10 | `outputs/aggressive_v4/aggressive_v4_equal_submission.csv` | 0.950525241 |  | equal blend |
| 2026-06-23T19:29:10 | `outputs/aggressive_v4/aggressive_v4_rank_submission.csv` | 0.950525241 |  | rank blend |
| 2026-06-23T19:29:10 | `outputs/aggressive_v4/aggressive_v4_greedy_submission.csv` | 0.950525241 |  | greedy blend |
| 2026-06-23T17:40:03 | `outputs/aggressive_v4/aggressive_v4_submission.csv` | 0.935636769 |  | weighted blend |
| 2026-06-23T17:40:03 | `outputs/aggressive_v4/aggressive_v4_equal_submission.csv` | 0.935636769 |  | equal blend |
| 2026-06-23T17:40:03 | `outputs/aggressive_v4/aggressive_v4_rank_submission.csv` | 0.935636769 |  | rank blend |
| 2026-06-23T17:40:03 | `outputs/aggressive_v4/aggressive_v4_greedy_submission.csv` | 0.935636769 |  | greedy blend |

## Public LB Log

| Submission Time | File | Public Score | Private Score | Decision |
| --- | --- | --- | --- | --- |

## Risk Notes

- Pseudo-label outputs are intentionally excluded from automatic default-submission promotion.
- Public leaderboard feedback can overfit; local OOF and fold variance remain the primary gate.
- Adversarial weighting is target-free but transductive because it uses test feature distribution.
- LGBM/XGB members are excluded unless their OOF and prediction distribution pass sanity checks.

### Latest Run Details

```json
{
  "command": "solution.py --experiment-plan aggressive_v4 --models catboost --feature-sets extended,extended_stats --folds 2 --screen-trials 3 --screen-sample 5000 --iterations 20 --top-configs 1 --seeds 42 --blend-samples 50 --require-gpu --gpu-devices 0 --use-trackio --write-progress-md AGGRESSIVE_IMPROVEMENT_PLAN.md",
  "data": {
    "train_rows": 439140,
    "test_rows": 188165,
    "target_rate": 0.19898210137996994
  },
  "gpu": {
    "status": "ok",
    "require_gpu": true,
    "gpu_devices": "0",
    "nvidia_smi": {
      "ok": true,
      "returncode": 0,
      "stdout": "Tue Jun 23 17:39:46 2026       \n+-----------------------------------------------------------------------------------------+\n| NVIDIA-SMI 580.159.03             Driver Version: 580.159.03     CUDA Version: 13.0     |\n+-----------------------------------------+------------------------+----------------------+\n| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |\n| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |\n|                                         |                        |               MIG M. |\n|=========================================+========================+======================|\n|   0  NVIDIA GeForce RTX 4090        Off |   00000000:01:00.0  On |                  Off |\n| 30%   36C    P8             38W /  450W |    1188MiB /  24564MiB |     33%      Default |\n|                                         |                        |                  N/A |\n+-----------------------------------------+------------------------+----------------------+\n\n+-----------------------------------------------------------------------------------------+\n| Processes:                                                   ... [truncated]",
      "stderr": ""
    },
    "library_checks": {
      "catboost": {
        "ok": true,
        "error": ""
      }
    }
  },
  "pseudo": null,
  "screening_results_path": "outputs/aggressive_v4/screening_results.csv",
  "selected_candidates": [
    {
      "candidate_name": "extended_catboost_01",
      "model_type": "catboost",
      "feature_set": "extended",
      "weighting": "none",
      "screen_oof_auc": 0.917259455830965,
      "model_params": {
        "learning_rate": 0.06,
        "depth": 9,
        "l2_leaf_reg": 10,
        "random_strength": 0.4,
        "border_count": 254,
        "task_type": "GPU",
        "devices": "0"
      }
    }
  ],
  "excluded_members": [],
  "best_blend_name": "weighted",
  "best_blend_oof_auc": 0.9356367686752864,
  "promoted_to_default": false
}
```


### Latest Run Details

```json
{
  "command": "solution.py --experiment-plan aggressive_v4 --models catboost,lgbm,xgb --feature-sets extended,extended_stats,stint_history_v3 --folds 3 --screen-trials 96 --screen-sample 300000 --iterations 1000 --top-configs 8 --require-gpu --gpu-devices 0 --use-trackio --write-progress-md AGGRESSIVE_IMPROVEMENT_PLAN.md",
  "data": {
    "train_rows": 439140,
    "test_rows": 188165,
    "target_rate": 0.19898210137996994
  },
  "gpu": {
    "status": "ok",
    "require_gpu": true,
    "gpu_devices": "0",
    "nvidia_smi": {
      "ok": true,
      "returncode": 0,
      "stdout": "Tue Jun 23 17:40:41 2026       \n+-----------------------------------------------------------------------------------------+\n| NVIDIA-SMI 580.159.03             Driver Version: 580.159.03     CUDA Version: 13.0     |\n+-----------------------------------------+------------------------+----------------------+\n| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |\n| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |\n|                                         |                        |               MIG M. |\n|=========================================+========================+======================|\n|   0  NVIDIA GeForce RTX 4090        Off |   00000000:01:00.0  On |                  Off |\n| 30%   37C    P8             38W /  450W |    1193MiB /  24564MiB |     34%      Default |\n|                                         |                        |                  N/A |\n+-----------------------------------------+------------------------+----------------------+\n\n+-----------------------------------------------------------------------------------------+\n| Processes:                                                   ... [truncated]",
      "stderr": ""
    },
    "library_checks": {
      "catboost": {
        "ok": true,
        "error": ""
      },
      "lgbm": {
        "ok": true,
        "error": ""
      },
      "xgb": {
        "ok": true,
        "error": ""
      }
    }
  },
  "pseudo": null,
  "screening_results_path": "outputs/aggressive_v4/screening_results.csv",
  "selected_candidates": [
    {
      "candidate_name": "extended_catboost_05",
      "model_type": "catboost",
      "feature_set": "extended",
      "weighting": "none",
      "screen_oof_auc": 0.9491962110391376,
      "model_params": {
        "learning_rate": 0.08,
        "depth": 8,
        "l2_leaf_reg": 7,
        "random_strength": 0.4,
        "border_count": 254,
        "bootstrap_type": "Bayesian",
        "bagging_temperature": 0.25,
        "task_type": "GPU",
        "devices": "0"
      }
    }
  ],
  "excluded_members": [
    {
      "run_name": "fullcv_extended_catboost_05_seed_42",
      "model_type": "catboost",
      "candidate_name": "extended_catboost_05",
      "overall_oof_auc": 0.9503783806106026,
      "reasons": [
        "low_auc:0.950378"
      ]
    },
    {
      "run_name": "fullcv_extended_catboost_05_seed_2024",
      "model_type": "catboost",
      "candidate_name": "extended_catboost_05",
      "overall_oof_auc": 0.9504018031877708,
      "reasons": [
        "low_auc:0.950402"
      ]
    },
    {
      "run_name": "fullcv_extended_catboost_05_seed_777",
      "model_type": "catboost",
      "candidate_name": "extended_catboost_05",
      "overall_oof_auc": 0.9504387921272563,
      "reasons": [
        "low_auc:0.950439"
      ]
    },
    {
      "run_name": "fullcv_extended_catboost_05_seed_10086",
      "model_type": "catboost",
      "candidate_name": "extended_catboost_05",
      "overall_oof_auc": 0.9503111494096166,
      "reasons": [
        "low_auc:0.950311"
      ]
    }
  ],
  "best_blend_name": "weighted",
  "best_blend_oof_auc": 0.9505252405575765,
  "promoted_to_default": false
}
```


### Latest Run Details

```json
{
  "command": "solution.py --experiment-plan aggressive_v4 --models catboost,lgbm,xgb --feature-sets extended,extended_stats,stint_history_v3 --folds 5 --iterations 2400 --top-configs 6 --seeds 42,2024,3407,777,10086,17,29,73 --blend-samples 15000 --require-gpu --gpu-devices 0 --verbose-train --use-trackio --write-progress-md AGGRESSIVE_IMPROVEMENT_PLAN.md",
  "data": {
    "train_rows": 439140,
    "test_rows": 188165,
    "target_rate": 0.19898210137996994
  },
  "gpu": {
    "status": "ok",
    "require_gpu": true,
    "gpu_devices": "0",
    "nvidia_smi": {
      "ok": true,
      "returncode": 0,
      "stdout": "Tue Jun 23 19:30:21 2026       \n+-----------------------------------------------------------------------------------------+\n| NVIDIA-SMI 580.159.03             Driver Version: 580.159.03     CUDA Version: 13.0     |\n+-----------------------------------------+------------------------+----------------------+\n| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |\n| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |\n|                                         |                        |               MIG M. |\n|=========================================+========================+======================|\n|   0  NVIDIA GeForce RTX 4090        Off |   00000000:01:00.0  On |                  Off |\n| 30%   43C    P8             39W /  450W |    1181MiB /  24564MiB |     32%      Default |\n|                                         |                        |                  N/A |\n+-----------------------------------------+------------------------+----------------------+\n\n+-----------------------------------------------------------------------------------------+\n| Processes:                                                   ... [truncated]",
      "stderr": ""
    },
    "library_checks": {
      "catboost": {
        "ok": true,
        "error": ""
      },
      "lgbm": {
        "ok": true,
        "error": ""
      },
      "xgb": {
        "ok": true,
        "error": ""
      }
    }
  },
  "pseudo": null,
  "screening_results_path": "outputs/aggressive_v4/screening_results.csv",
  "selected_candidates": [
    {
      "candidate_name": "extended_catboost_05",
      "model_type": "catboost",
      "feature_set": "extended",
      "weighting": "none",
      "screen_oof_auc": 0.9512374931561751,
      "model_params": {
        "learning_rate": 0.08,
        "depth": 8,
        "l2_leaf_reg": 7,
        "random_strength": 0.4,
        "border_count": 254,
        "bootstrap_type": "Bayesian",
        "bagging_temperature": 0.25,
        "task_type": "GPU",
        "devices": "0"
      }
    },
    {
      "candidate_name": "extended_catboost_04",
      "model_type": "catboost",
      "feature_set": "extended",
      "weighting": "none",
      "screen_oof_auc": 0.9509883977092103,
      "model_params": {
        "learning_rate": 0.065,
        "depth": 8,
        "l2_leaf_reg": 7,
        "random_strength": 0.4,
        "border_count": 254,
        "task_type": "GPU",
        "devices": "0"
      }
    },
    {
      "candidate_name": "extended_catboost_01_adv",
      "model_type": "catboost",
      "feature_set": "extended",
      "weighting": "adversarial",
      "screen_oof_auc": 0.9509545600152081,
      "model_params": {
        "learning_rate": 0.06,
        "depth": 9,
        "l2_leaf_reg": 10,
        "random_strength": 0.4,
        "border_count": 254,
        "task_type": "GPU",
        "devices": "0"
      }
    },
    {
      "candidate_name": "extended_lgbm_02",
      "model_type": "lgbm",
      "feature_set": "extended",
      "weighting": "none",
      "screen_oof_auc": 0.9509028007268099,
      "model_params": {
        "learning_rate": 0.025,
        "num_leaves": 128,
        "max_depth": -1,
        "min_child_samples": 120,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.3,
        "reg_lambda": 12.0,
        "device_type": "gpu"
      }
    },
    {
      "candidate_name": "extended_catboost_03",
      "model_type": "catboost",
      "feature_set": "extended",
      "weighting": "none",
      "screen_oof_auc": 0.9508681666649891,
      "model_params": {
        "learning_rate": 0.055,
        "depth": 9,
        "l2_leaf_reg": 12,
        "random_strength": 0.4,
        "border_count": 254,
        "task_type": "GPU",
        "devices": "0"
      }
    },
    {
      "candidate_name": "extended_xgb_02",
      "model_type": "xgb",
      "feature_set": "extended",
      "weighting": "none",
      "screen_oof_auc": 0.9508651139813289,
      "model_params": {
        "learning_rate": 0.025,
        "max_depth": 7,
        "min_child_weight": 12,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.1,
        "reg_lambda": 10.0,
        "tree_method": "hist",
        "device": "cuda"
      }
    }
  ],
  "excluded_members": [
    {
      "run_name": "fullcv_extended_catboost_01_adv_seed_10086",
      "model_type": "catboost",
      "candidate_name": "extended_catboost_01_adv",
      "overall_oof_auc": 0.9508273372467395,
      "reasons": [
        "low_auc:0.950827"
      ]
    },
    {
      "run_name": "fullcv_extended_lgbm_02_seed_777",
      "model_type": "lgbm",
      "candidate_name": "extended_lgbm_02",
      "overall_oof_auc": 0.9507849813646574,
      "reasons": [
        "low_auc:0.950785"
      ]
    },
    {
      "run_name": "fullcv_extended_lgbm_02_seed_10086",
      "model_type": "lgbm",
      "candidate_name": "extended_lgbm_02",
      "overall_oof_auc": 0.9507172919544888,
      "reasons": [
        "low_auc:0.950717"
      ]
    },
    {
      "run_name": "fullcv_extended_lgbm_02_seed_17",
      "model_type": "lgbm",
      "candidate_name": "extended_lgbm_02",
      "overall_oof_auc": 0.9507422477951005,
      "reasons": [
        "low_auc:0.950742"
      ]
    },
    {
      "run_name": "fullcv_extended_lgbm_02_seed_29",
      "model_type": "lgbm",
      "candidate_name": "extended_lgbm_02",
      "overall_oof_auc": 0.9508306718865114,
      "reasons": [
        "low_auc:0.950831"
      ]
    },
    {
      "run_name": "fullcv_extended_xgb_02_seed_2024",
      "model_type": "xgb",
      "candidate_name": "extended_xgb_02",
      "overall_oof_auc": 0.9507823787892077,
      "reasons": [
        "low_auc:0.950782"
      ]
    },
    {
      "run_name": "fullcv_extended_xgb_02_seed_3407",
      "model_type": "xgb",
      "candidate_name": "extended_xgb_02",
      "overall_oof_auc": 0.9508165296069158,
      "reasons": [
        "low_auc:0.950817"
      ]
    },
    {
      "run_name": "fullcv_extended_xgb_02_seed_777",
      "model_type": "xgb",
      "candidate_name": "extended_xgb_02",
      "overall_oof_auc": 0.9507033216822738,
      "reasons": [
        "low_auc:0.950703"
      ]
    },
    {
      "run_name": "fullcv_extended_xgb_02_seed_10086",
      "model_type": "xgb",
      "candidate_name": "extended_xgb_02",
      "overall_oof_auc": 0.9506374661661902,
      "reasons": [
        "low_auc:0.950637"
      ]
    },
    {
      "run_name": "fullcv_extended_xgb_02_seed_17",
      "model_type": "xgb",
      "candidate_name": "extended_xgb_02",
      "overall_oof_auc": 0.9507074631495532,
      "reasons": [
        "low_auc:0.950707"
      ]
    },
    {
      "run_name": "fullcv_extended_xgb_02_seed_29",
      "model_type": "xgb",
      "candidate_name": "extended_xgb_02",
      "overall_oof_auc": 0.9508293792609701,
      "reasons": [
        "low_auc:0.950829"
      ]
    },
    {
      "run_name": "fullcv_extended_xgb_02_seed_73",
      "model_type": "xgb",
      "candidate_name": "extended_xgb_02",
      "overall_oof_auc": 0.9507867186001593,
      "reasons": [
        "low_auc:0.950787"
      ]
    }
  ],
  "best_blend_name": "greedy",
  "best_blend_oof_auc": 0.9525041640622397,
  "promoted_to_default": true
}
```
