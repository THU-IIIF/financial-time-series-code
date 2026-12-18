# 《金融市场时序数据分析与处理》配套代码

作者：郦金梁、刘彦超

本仓库为《金融市场时序数据分析与处理》一书的配套代码，按章节整理（目录 `chapN` 对应第 N 章）。书中数值实验所用数据均为模拟生成（DGP），不含真实市场数据；各模拟脚本文件头注明了数据生成设定、随机种子与预期复现结果，便于对照正文复现。

## 目录结构

每章目录下分两类文件：

- `snippets/`：正文代码清单，以及与之配套的模拟数据生成代码（文件名以 `_dgp.py` 结尾）。正文片段多为讲解用的局部示例，部分依赖上文变量或数据，单独运行前可能需补充数据读取；`*_dgp.py` 为完整的模拟数据生成与复现脚本，可直接运行，文件头给出了设定、种子和预期结果。
- `experiments/`（第 7—8 章）：正文数值与插图对应的完整实验脚本，模拟数据，可直接运行复现。

其他说明：

- 第 1 章仅 1 个代码清单（波动聚集 ACF 可视化）；
- 第 4 章 `snippets/vecm_case_data.csv` 为 VECM 案例的模拟数据，由同目录 `vecm_case_study_dgp.py` 生成；
- 第 6 章多个 `*_dgp.py` 之间有数据依赖（如先运行 `chap6_case_data_dgp.py` 生成案例数据），依赖关系见各文件头说明；
- 第 9 章 `ch9_research_loop.yaml` 为实验定义示意（YAML），其余均为 Python。

## 安装与运行

依赖见 `requirements.txt`（Python >= 3.9）：

```bash
pip install -r requirements.txt
```

其中第 6 章深度学习代码需要 PyTorch（如需 GPU 版本，请按 PyTorch 官网说明选择对应 CUDA 版本安装）；第 5、7 章部分片段需要 xgboost / lightgbm；第 3—4 章 GARCH 与 DCC 相关代码需要 arch 包。

运行单个脚本：

```bash
python chap4/snippets/var_bivariate_dgp.py
```

注意部分实验脚本运行时间较长（多随机种子、滚动重训等），各文件头如有说明请先阅读。个别结果对库版本敏感（如 scikit-learn 1.7.x 与 1.9.x 的 HistGradientBoosting 实现差异），文件头已注明验证环境与预期数值。

## 文件清单

## 第1章（chap1/）

| 文件 | 类型 | 行数 |
|---|---|---|
| snippets/volatility_clustering_acf.py | 正文代码清单 | 16 |

## 第2章（chap2/）

| 文件 | 类型 | 行数 |
|---|---|---|
| snippets/feature_selection.py | 正文代码清单 | 16 |
| snippets/fuquan_1.py | 正文代码清单 | 18 |
| snippets/fuquan_2.py | 正文代码清单 | 12 |
| snippets/outlier_detection_1.py | 正文代码清单 | 21 |
| snippets/outlier_detection_2.py | 正文代码清单 | 10 |
| snippets/return_features.py | 正文代码清单 | 17 |
| snippets/sample_selection_bias_1.py | 正文代码清单 | 17 |
| snippets/sample_selection_bias_2.py | 正文代码清单 | 16 |
| snippets/statistical_features.py | 正文代码清单 | 30 |
| snippets/time_alignment.py | 正文代码清单 | 15 |

## 第3章（chap3/）

| 文件 | 类型 | 行数 |
|---|---|---|
| snippets/acf_pacf.py | 正文代码清单 | 8 |
| snippets/ar_model_1.py | 正文代码清单 | 7 |
| snippets/ar_model_2.py | 正文代码清单 | 8 |
| snippets/arima_model.py | 正文代码清单 | 8 |
| snippets/arma_model_1.py | 正文代码清单 | 6 |
| snippets/arma_model_2.py | 正文代码清单 | 6 |
| snippets/cointegration_basics.py | 正文代码清单 | 16 |
| snippets/cointegration_empirical.py | 正文代码清单 | 18 |
| snippets/cointegration_tests.py | 正文代码清单 | 8 |
| snippets/correlation_structure.py | 正文代码清单 | 8 |
| snippets/garch_diagnostics.py | 正文代码清单 | 11 |
| snippets/garch_empirical_1.py | 正文代码清单 | 16 |
| snippets/garch_empirical_2.py | 正文代码清单 | 13 |
| snippets/garch_estimation.py | 正文代码清单 | 10 |
| snippets/garch_framework.py | 正文代码清单 | 8 |
| snippets/granger_causality.py | 正文代码清单 | 10 |
| snippets/ma_model.py | 正文代码清单 | 11 |
| snippets/order_diagnostics.py | 正文代码清单 | 15 |
| snippets/stationarity_tests.py | 正文代码清单 | 9 |

## 第4章（chap4/）

| 文件 | 类型 | 行数 |
|---|---|---|
| snippets/dcc_crisis_dgp.py | 模拟数据生成 | 93 |
| snippets/dcc_model.py | 正文代码清单 | 21 |
| snippets/dynamic_correlation.py | 正文代码清单 | 6 |
| snippets/leakage_demo_dgp.py | 模拟数据生成 | 34 |
| snippets/model_comparison.py | 正文代码清单 | 5 |
| snippets/model_estimation_evaluation.py | 正文代码清单 | 12 |
| snippets/model_specification.py | 正文代码清单 | 11 |
| snippets/multimarket_case_dgp.py | 模拟数据生成 | 96 |
| snippets/multimarket_case_study.py | 正文代码清单 | 5 |
| snippets/risk_transmission.py | 正文代码清单 | 10 |
| snippets/spillover_3market_dgp.py | 模拟数据生成 | 61 |
| snippets/spillover_network.py | 正文代码清单 | 13 |
| snippets/svar_basics.py | 正文代码清单 | 8 |
| snippets/svar_case_study_1.py | 正文代码清单 | 8 |
| snippets/svar_case_study_2.py | 正文代码清单 | 8 |
| snippets/svar_cholesky.py | 正文代码清单 | 10 |
| snippets/svar_estimation.py | 正文代码清单 | 6 |
| snippets/svar_identification.py | 正文代码清单 | 10 |
| snippets/svar_shortlong.py | 正文代码清单 | 4 |
| snippets/var2_lagselect_dgp.py | 模拟数据生成 | 32 |
| snippets/var_basics.py | 正文代码清单 | 8 |
| snippets/var_bivariate_dgp.py | 模拟数据生成 | 63 |
| snippets/var_diagnostics_1.py | 正文代码清单 | 4 |
| snippets/var_diagnostics_2.py | 正文代码清单 | 3 |
| snippets/var_estimation.py | 正文代码清单 | 7 |
| snippets/var_irf_fevd.py | 正文代码清单 | 5 |
| snippets/var_lag_selection.py | 正文代码清单 | 8 |
| snippets/vecm_basics.py | 正文代码清单 | 7 |
| snippets/vecm_case_data.csv | 模拟数据 | 1201 |
| snippets/vecm_case_study_1.py | 正文代码清单 | 6 |
| snippets/vecm_case_study_2.py | 正文代码清单 | 8 |
| snippets/vecm_case_study_dgp.py | 模拟数据生成 | 48 |
| snippets/vecm_dynamics.py | 正文代码清单 | 5 |
| snippets/vecm_form.py | 正文代码清单 | 8 |
| snippets/vecm_rank.py | 正文代码清单 | 5 |
| snippets/vecm_weak_exogeneity_dgp.py | 模拟数据生成 | 52 |
| snippets/vol_spillover_dgp.py | 模拟数据生成 | 54 |

## 第5章（chap5/）

| 文件 | 类型 | 行数 |
|---|---|---|
| snippets/cv_random_vs_timeseries_dgp.py | 模拟数据生成 | 48 |
| snippets/ic_rankic_outlier_dgp.py | 模拟数据生成 | 36 |
| snippets/labels_four_tasks_dgp.py | 模拟数据生成 | 29 |
| snippets/ml_benchmark.py | 正文代码清单 | 5 |
| snippets/ml_boosting.py | 正文代码清单 | 7 |
| snippets/ml_case_benchmark.py | 正文代码清单 | 8 |
| snippets/ml_case_data.py | 正文代码清单 | 11 |
| snippets/ml_case_investment.py | 正文代码清单 | 6 |
| snippets/ml_case_rolling.py | 正文代码清单 | 3 |
| snippets/ml_case_trees_boosting_1.py | 正文代码清单 | 10 |
| snippets/ml_case_trees_boosting_2.py | 正文代码清单 | 3 |
| snippets/ml_evaluation_metrics.py | 正文代码清单 | 3 |
| snippets/ml_feature_label_timing.py | 正文代码清单 | 5 |
| snippets/ml_feature_selection.py | 正文代码清单 | 4 |
| snippets/ml_hyperparameter.py | 正文代码清单 | 7 |
| snippets/ml_labels_investment.py | 正文代码清单 | 6 |
| snippets/ml_linear_regularization.py | 正文代码清单 | 6 |
| snippets/ml_model_comparison.py | 正文代码清单 | 8 |
| snippets/ml_multistep.py | 正文代码清单 | 12 |
| snippets/ml_multistep_dgp.py | 模拟数据生成 | 102 |
| snippets/ml_multistep_dgp_corrected.py | 模拟数据生成 | 96 |
| snippets/ml_nonlinearity.py | 正文代码清单 | 4 |
| snippets/ml_overfitting.py | 正文代码清单 | 5 |
| snippets/ml_prediction_tasks.py | 正文代码清单 | 8 |
| snippets/ml_sliding_window.py | 正文代码清单 | 7 |
| snippets/ml_standardization_1.py | 正文代码清单 | 3 |
| snippets/ml_standardization_2.py | 正文代码清单 | 7 |
| snippets/ml_svm.py | 正文代码清单 | 3 |
| snippets/ml_timeseries_cv.py | 正文代码清单 | 8 |
| snippets/ml_training_set.py | 正文代码清单 | 6 |
| snippets/ml_trees_forest.py | 正文代码清单 | 6 |
| snippets/ml_univariate_multivariate.py | 正文代码清单 | 8 |
| snippets/multicollinearity_ridge_dgp.py | 模拟数据生成 | 44 |
| snippets/regime_switch_windows_dgp.py | 模拟数据生成 | 52 |
| snippets/ridge_vs_histmean_dgp.py | 模拟数据生成 | 45 |
| snippets/sliding_window_dgp.py | 模拟数据生成 | 33 |
| snippets/threshold_linear_vs_tree_dgp.py | 模拟数据生成 | 57 |
| snippets/tree_vs_rf_variance_dgp.py | 模拟数据生成 | 43 |

## 第6章（chap6/）

| 文件 | 类型 | 行数 |
|---|---|---|
| snippets/chap6_case_data_dgp.py | 模拟数据生成 | 175 |
| snippets/chap6_ensemble_dgp.py | 模拟数据生成 | 125 |
| snippets/chap6_gated_fusion_dgp.py | 模拟数据生成 | 66 |
| snippets/chap6_leakage_dgp.py | 模拟数据生成 | 61 |
| snippets/chap6_lstm_gru_dgp.py | 模拟数据生成 | 140 |
| snippets/chap6_multimodal_dgp.py | 模拟数据生成 | 213 |
| snippets/chap6_ridge_baseline_dgp.py | 模拟数据生成 | 62 |
| snippets/chap6_transformer_dgp.py | 模拟数据生成 | 102 |
| snippets/chap6_tree_models_dgp.py | 模拟数据生成 | 74 |
| snippets/dl_autoformer_1.py | 正文代码清单 | 5 |
| snippets/dl_autoformer_2.py | 正文代码清单 | 4 |
| snippets/dl_deeplob_structure.py | 正文代码清单 | 10 |
| snippets/dl_ensemble_methods.py | 正文代码清单 | 4 |
| snippets/dl_fi2010.py | 正文代码清单 | 3 |
| snippets/dl_financial_attention.py | 正文代码清单 | 6 |
| snippets/dl_gru.py | 正文代码清单 | 6 |
| snippets/dl_informer.py | 正文代码清单 | 6 |
| snippets/dl_lob_direction.py | 正文代码清单 | 6 |
| snippets/dl_lob_intro.py | 正文代码清单 | 4 |
| snippets/dl_lob_results.py | 正文代码清单 | 5 |
| snippets/dl_lstm.py | 正文代码清单 | 7 |
| snippets/dl_lstm_gru_case.py | 正文代码清单 | 16 |
| snippets/dl_multimodal_alignment.py | 正文代码清单 | 6 |
| snippets/dl_multimodal_case.py | 正文代码清单 | 8 |
| snippets/dl_multimodal_fusion.py | 正文代码清单 | 10 |
| snippets/dl_rnn_bptt.py | 正文代码清单 | 6 |
| snippets/dl_selfattention.py | 正文代码清单 | 11 |
| snippets/dl_transformer_case.py | 正文代码清单 | 12 |
| snippets/dl_transformer_encoder.py | 正文代码清单 | 12 |

## 第7章（chap7/）

| 文件 | 类型 | 行数 |
|---|---|---|
| experiments/ch7_amm_experiment.py | 完整实验脚本 | 89 |
| experiments/ch7_crypto_forecast_experiment.py | 完整实验脚本 | 235 |
| experiments/ch7_defi_case_experiment.py | 完整实验脚本 | 387 |
| experiments/ch7_futures_basis_experiment.py | 完整实验脚本 | 84 |
| experiments/ch7_futures_case_experiment.py | 完整实验脚本 | 220 |
| experiments/ch7_fx_case_experiment.py | 完整实验脚本 | 336 |
| experiments/ch7_hf_acd_experiment.py | 完整实验脚本 | 96 |
| experiments/ch7_hf_activity_experiment.py | 完整实验脚本 | 124 |
| experiments/ch7_hf_cost_experiment.py | 完整实验脚本 | 109 |
| experiments/ch7_hf_intraday_experiment.py | 完整实验脚本 | 147 |
| experiments/ch7_onchain_experiment.py | 完整实验脚本 | 94 |
| experiments/ch7_onchain_features_experiment.py | 完整实验脚本 | 113 |
| snippets/ch7_crypto_amm.py | 正文代码清单 | 7 |
| snippets/ch7_crypto_defi_case.py | 正文代码清单 | 15 |
| snippets/ch7_crypto_features.py | 正文代码清单 | 5 |
| snippets/ch7_crypto_onchain.py | 正文代码清单 | 5 |
| snippets/ch7_futures_basis_trend.py | 正文代码清单 | 5 |
| snippets/ch7_futures_case.py | 正文代码清单 | 6 |
| snippets/ch7_futures_term_structure.py | 正文代码清单 | 6 |
| snippets/ch7_futures_trend_ml.py | 正文代码清单 | 6 |
| snippets/ch7_fx_case_1.py | 正文代码清单 | 15 |
| snippets/ch7_fx_case_2.py | 正文代码清单 | 8 |
| snippets/ch7_hf_acd.py | 正文代码清单 | 12 |
| snippets/ch7_hf_activity.py | 正文代码清单 | 8 |
| snippets/ch7_hf_cost.py | 正文代码清单 | 11 |
| snippets/ch7_hf_intraday.py | 正文代码清单 | 4 |
| snippets/ch7_stock_case.py | 正文代码清单 | 7 |
| snippets/ch7_stock_crosssection.py | 正文代码清单 | 8 |
| snippets/ch7_stock_nonlinear.py | 正文代码清单 | 7 |
| snippets/ch7_stock_portfolio.py | 正文代码清单 | 4 |
| snippets/chap7_acd_dgp.py | 模拟数据生成 | 120 |
| snippets/chap7_amm_dgp.py | 模拟数据生成 | 109 |
| snippets/chap7_basis_trend_dgp.py | 模拟数据生成 | 118 |
| snippets/chap7_crypto_forecast_dgp.py | 模拟数据生成 | 275 |
| snippets/chap7_defi_case_dgp.py | 模拟数据生成 | 442 |
| snippets/chap7_factor_toy_dgp.py | 模拟数据生成 | 42 |
| snippets/chap7_futures_case_dgp.py | 模拟数据生成 | 264 |
| snippets/chap7_fx_case_dgp.py | 模拟数据生成 | 382 |
| snippets/chap7_hf_activity_dgp.py | 模拟数据生成 | 149 |
| snippets/chap7_hf_cost_dgp.py | 模拟数据生成 | 138 |
| snippets/chap7_intraday_dgp.py | 模拟数据生成 | 170 |
| snippets/chap7_onchain_dgp.py | 模拟数据生成 | 115 |
| snippets/chap7_onchain_features_dgp.py | 模拟数据生成 | 130 |
| snippets/chap7_stock_case_dgp.py | 模拟数据生成 | 192 |
| snippets/chap7_term_structure_dgp.py | 模拟数据生成 | 55 |
| snippets/chap7_trend_robustness_dgp.py | 模拟数据生成 | 67 |

## 第8章（chap8/）

| 文件 | 类型 | 行数 |
|---|---|---|
| experiments/ch8_capacity_experiment.py | 完整实验脚本 | 123 |
| experiments/ch8_decision_chain_experiment.py | 完整实验脚本 | 147 |
| experiments/ch8_economic_eval_experiment.py | 完整实验脚本 | 115 |
| experiments/ch8_es_experiment.py | 完整实验脚本 | 116 |
| experiments/ch8_evt_experiment.py | 完整实验脚本 | 147 |
| experiments/ch8_mean_reversion_experiment.py | 完整实验脚本 | 126 |
| experiments/ch8_model_decay_experiment.py | 完整实验脚本 | 222 |
| experiments/ch8_oos_eval_experiment.py | 完整实验脚本 | 141 |
| experiments/ch8_pairs_case_experiment.py | 完整实验脚本 | 307 |
| experiments/ch8_pairs_robustness_experiment.py | 完整实验脚本 | 114 |
| experiments/ch8_pairs_strategy_experiment.py | 完整实验脚本 | 186 |
| experiments/ch8_pitfalls_experiment.py | 完整实验脚本 | 77 |
| experiments/ch8_purging_experiment.py | 完整实验脚本 | 145 |
| experiments/ch8_risk_backtest_experiment.py | 完整实验脚本 | 195 |
| experiments/ch8_spread_signal_experiment.py | 完整实验脚本 | 134 |
| experiments/ch8_stress_test_experiment.py | 完整实验脚本 | 173 |
| experiments/ch8_system_case_experiment.py | 完整实验脚本 | 442 |
| experiments/ch8_var_experiment.py | 完整实验脚本 | 158 |
| experiments/ch8_walkforward_experiment.py | 完整实验脚本 | 162 |
| snippets/ch8_backtest_pitfalls.py | 正文代码清单 | 5 |
| snippets/ch8_capacity.py | 正文代码清单 | 6 |
| snippets/ch8_decision_chain.py | 正文代码清单 | 9 |
| snippets/ch8_economic_evaluation.py | 正文代码清单 | 6 |
| snippets/ch8_es.py | 正文代码清单 | 5 |
| snippets/ch8_evt.py | 正文代码清单 | 10 |
| snippets/ch8_model_decay.py | 正文代码清单 | 10 |
| snippets/ch8_oos_evaluation.py | 正文代码清单 | 11 |
| snippets/ch8_pairs_case_1.py | 正文代码清单 | 12 |
| snippets/ch8_pairs_case_2.py | 正文代码清单 | 15 |
| snippets/ch8_pairs_strategy.py | 正文代码清单 | 8 |
| snippets/ch8_purging_embargo.py | 正文代码清单 | 8 |
| snippets/ch8_risk_backtest.py | 正文代码清单 | 22 |
| snippets/ch8_statarb_signal.py | 正文代码清单 | 9 |
| snippets/ch8_stress_test.py | 正文代码清单 | 12 |
| snippets/ch8_system_case_1.py | 正文代码清单 | 9 |
| snippets/ch8_system_case_2.py | 正文代码清单 | 11 |
| snippets/ch8_vecm_mean_reversion.py | 正文代码清单 | 7 |
| snippets/ch8_walkforward.py | 正文代码清单 | 9 |

## 第9章（chap9/）

| 文件 | 类型 | 行数 |
|---|---|---|
| snippets/ch9_governance.py | 正文代码清单 | 9 |
| snippets/ch9_multimodal.py | 正文代码清单 | 11 |
| snippets/ch9_research_loop.yaml | 实验定义示意 | 11 |

## 许可证

本仓库代码以 MIT 许可证开源，详见 [LICENSE](LICENSE)。
