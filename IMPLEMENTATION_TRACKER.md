# Fraud Detection Project Implementation Tracker

Last reviewed: 2026-12-01 (setup and literature artifacts reconciled)

## Week 18: final evaluation and writing

| Task | Status | Evidence / notes |
|---|---|---|
| Score frozen models once for Week 18 | Complete | Eleven artifacts; [receipt](reports/final/receipt.json) and [manifest](reports/final/frozen_manifest.json). No fitting or threshold changes. |
| Use a previously untouched 15% chronological test set | Not satisfied | Existing partition appears in earlier test-bearing reports and replay code. New independent later data is required for this claim. |
| Compile all five final metrics | Complete | [Tables](reports/final/FINAL_TABLES.md), [CSV](reports/final/metrics.csv), [JSON](reports/final/metrics.json). No artifact reaches 85% test recall. |
| Write Chapter 5 | Draft complete | [Empirical Results](docs/CHAPTER_5_EMPIRICAL_RESULTS.md) |
| Write Chapter 6 | Draft complete | [Discussion and Limitations](docs/CHAPTER_6_DISCUSSION_LIMITATIONS.md) |

See the [Week 18 record](docs/WEEK18_FINAL_EVALUATION.md). Earlier tracker entries describe implementation history and do not establish that the test partition remained untouched.

## Initial project setup

| Task | Status | Evidence / notes |
|---|---|---|
| Initialize Git repository | Complete | Git repository metadata exists in the project root. |
| Create `data/raw` | Complete | Directory exists. |
| Create `src/features` | Complete | Directory exists with a tracked `.gitkeep`; active feature code remains under `src/fraud_detection/`. |
| Create `src/models` | Complete | Directory exists with a tracked `.gitkeep`; generated model artifacts remain under `models/`. |
| Create `api` | Complete | Directory exists with a tracked `.gitkeep`; active API code is under `app/` and `backend/`. |
| Create `tests` | Complete | Directory exists. |

## Dependencies

| Task | Status | Evidence / notes |
|---|---|---|
| Configure Python 3.12 | Complete | `pyproject.toml`, `Dockerfile`, `README.md`, and the frozen evaluation manifest use Python 3.12. |
| Add XGBoost | Complete | `xgboost` is listed in `requirements.txt`. |
| Add scikit-learn | Complete | `scikit-learn` is listed in `requirements.txt`. |
| Add imbalanced-learn | Complete | `imbalanced-learn` is listed in `requirements.txt`. |
| Add FastAPI | Complete | `fastapi` is listed in `requirements.txt`. |
| Add SHAP | Complete | `shap` is listed in `requirements.txt` and used by `src/explainability.py`. |
| Add LightGBM | Complete | `lightgbm` is listed in `requirements.txt` and installed in the Python 3.12 environment. |
| Add PyGAD | Complete | `pygad` is listed in `requirements.txt` and used by the genetic-search workflow. |

## Reproducible local execution

| Task | Status | Evidence / notes |
|---|---|---|
| Create Dockerfile | Complete | `Dockerfile` uses the project-standard Python 3.12 image. |
| Create docker-compose.yml | Complete | `docker-compose.yml` exists and defines the local API and MySQL services. |

## Reproducibility

| Task | Status | Evidence / notes |
|---|---|---|
| Define `SEED = 42` | Complete | Defined in `src/fraud_detection/config.py`. |
| Seed Python and NumPy | Complete | `seed_everything()` seeds both Python's `random` module and NumPy. |
| Use the central seed in baseline comparison | Complete | `scripts/compare_feature_baselines.py` imports `SEED` and calls `seed_everything()` before fitting. |

## Next actions

- The project standard is Python 3.12, declared in `pyproject.toml` and aligned with Docker and the frozen evaluation environment.
- Use the new stateful rolling-history context for chronological replay; one-off stateless inference remains an explicit reference-history mode.
- Keep the requested submission directories present; active implementation remains in `src/fraud_detection/` and `app/` until a package move is justified.

## Research and thesis writing

| Task | Status | Evidence / notes |
|---|---|---|
| Review Dal Pozzolo et al. on credit-card fraud | Complete | Discussed in [Chapter 2](docs/CHAPTER_2_LITERATURE_REVIEW.md), references [1] and [5]. |
| Review Lundberg et al. TreeSHAP | Complete | TreeSHAP methodology and limitations discussed in [Chapter 2](docs/CHAPTER_2_LITERATURE_REVIEW.md), references [3] and [4]. |
| Synthesize PR-AUC vs ROC-AUC literature | Complete | Metric choice and rare-event interpretation documented in [Chapter 2](docs/CHAPTER_2_LITERATURE_REVIEW.md), references [6] and [7]. |
| Synthesize SMOTE vs class-weighting literature | Complete | Training-only comparison and limitations documented in [Chapter 2](docs/CHAPTER_2_LITERATURE_REVIEW.md), references [2] and [5]. |
| Draft Chapter 1: Introduction | Draft complete | [Chapter 1](docs/CHAPTER_1_INTRODUCTION.md) |
| Draft Chapter 2: Literature Review | Draft complete | [Chapter 2](docs/CHAPTER_2_LITERATURE_REVIEW.md) and [Bibliography](docs/BIBLIOGRAPHY.md) |
| Focus the chapters on card-not-present fraud and PCA features | Complete with limitation | Chapters 1–2 explain CNP as motivation but explicitly state that the dataset has no payment-channel field; `V1`–`V28` are treated as anonymized PCA components. | |

## Task 4: literature synthesis and research gaps

| Task | Status | Evidence / limitations |
|---|---|---|
| Review RF, LightGBM, XGBoost and GA tuning | Draft complete | [Chapter 2, section 2.6](docs/CHAPTER_2_LITERATURE_REVIEW.md#26-ensembles-and-genetic-search); exploratory LightGBM and GA results exist but do not establish an equal-budget advantage. |
| Synthesize isotonic calibration, operational thresholds and TreeSHAP | Draft complete | [Sections 2.5 and 2.7](docs/CHAPTER_2_LITERATURE_REVIEW.md#25-treeshap-explainability); isotonic is a literature proposal, and the k=50 comparison changes explainer mode as well as background. |
| Review real-time service architecture and latency objective | Draft complete | [Section 2.8](docs/CHAPTER_2_LITERATURE_REVIEW.md#28-real-time-scoring-and-monitoring); P95 < 100 ms is a proposed project SLO, not a verified banking standard or achieved target. |
| Complete literature synthesis and research-gap mapping | Draft complete; review process open | [Section 2.9](docs/CHAPTER_2_LITERATURE_REVIEW.md#29-synthesis-and-research-gap-mapping) maps evidence, gaps and project boundaries. A full month of searches, screening counts and outstanding full-text extraction are not documented. |

## Credit-card dataset and EDA

Audit performed against `data/raw/creditcard.csv` on 2026-11-21; the generated EDA artifacts summarize the full raw dataset.

| Task | Status | Verified result / evidence |
|---|---|---|
| Download Kaggle `creditcard.csv` into `data/raw/` | Complete | File exists at `data/raw/creditcard.csv`; size is 150,828,752 bytes. |
| Verify transaction count | Complete | 284,807 transactions. |
| Verify fraud count and rate | Complete | 492 fraud cases; fraud rate is 0.1727%. |
| Record SHA-256 hash | Complete | Verified on 2026-11-21; hash and source metadata are recorded in [`reports/eda/creditcard_provenance.json`](reports/eda/creditcard_provenance.json). Current SHA-256: `76274B691B16A6C49D3F159C883398E03CCD6D1EE12D9D8EE38F4B4B98551A89`. |
| Inspect `Time` span | Complete | `Time` ranges from 0 to 172,792 seconds, or approximately 48 hours. |
| Inspect `Amount` skewness | Complete | Amount skewness is 16.977724, confirming strong right skew. |
| Inspect `V1`–`V28` distributions | Complete | Saved in `reports/eda/creditcard_pca_distributions.png`; the full-dataset summary is recorded in `reports/eda/creditcard_eda_summary.json`. |
| Check missing values | Complete | 0 missing cells. |
| Check duplicate rows | Complete | 1,081 duplicate rows were found. The dataset therefore does not satisfy a zero-duplicate expectation until duplicates are handled. |

## Chronological preprocessing and leakage control

Audit performed against the generated files in `data/processed/` on 2026-11-15.

| Task | Status | Verified result / evidence |
|---|---|---|
| Sort `creditcard.csv` by `Time` | Complete | `prepare_creditcard.py` uses stable ascending `Time` order before deduplication and splitting. |
| Create 70/15/15 chronological partitions | Complete | After removing 1,081 duplicate rows: train 198,609 rows, validation 42,560 rows, test 42,557 rows. Time ranges do not overlap. |
| Fit `RobustScaler` on train only | Complete | `Amount` and `Time` scalers are fitted on the train partition; validation and test are transformed only. |
| Perform leakage audit | Complete | `creditcard_leakage_audit.json` reports all split-order and no-future-to-past checks as `true`. |
| Save processed Parquet files | Complete | `creditcard_train.parquet`, `creditcard_validation.parquet`, and `creditcard_test.parquet` exist in `data/processed/`. |

## Credit-card feature engineering

Audit performed against the generated feature files and metadata on 2026-11-15.

| Task | Status | Verified result / evidence |
|---|---|---|
| Build baseline F0 features | Complete | F0 contains `scaled_time`, `scaled_amount`, and `V1`–`V28`; train, validation, and test feature Parquet files exist. |
| Build engineered F1 features | Complete | F1 contains cyclical `hour_sin`/`hour_cos` and `amount_log1p`. |
| Compute chronological amount statistics | Complete | Global z-score/percentile and rolling z-score/percentile features are generated. Global statistics are fit from train; rolling calculations use prior rows in chronological order. |
| Create PCA interaction features | Complete | Six pairwise interactions are generated among `V14`, `V17`, `V12`, and `V10`. |
| Validate feature implementation | Complete | `tests/test_creditcard_features.py`: 2 tests passed. |

Update on 2026-11-17:

| Task | Status | Evidence / notes |
|---|---|---|
| Validate chronological split boundaries | Complete | [Diagram-aligned preprocessing](src/fraud_detection/diagram_preprocessing.py) rejects empty splits and splits whose time boundaries overlap or touch. |
| Document feature and scaling differences | Complete in code | Newly generated feature metadata will state that only input `Time` and `Amount` were robust-scaled and flag the rolling-feature mismatch. Existing generated metadata has not been regenerated. |
| Verify updated feature tests | Complete | [Feature tests](tests/test_creditcard_features.py): 5 passed, including an overlapping-boundary regression test. |
| Align rolling features in training and inference | Open | Offline features use evolving transaction history; inference uses a fixed training-derived reference. Choose the live-history design, align implementations, regenerate features and retrain and reevaluate affected models. Existing artifacts and results have not been changed. |
| Update preprocessing diagram | To do | Show the six interactions and additional amount statistics, the actual scaling order and artifact names, and the recorded deduplicated split counts. Do not describe the previously exposed test partition as untouched. |

Diagram-aligned alternative: [diagram_preprocessing.py](src/fraud_detection/diagram_preprocessing.py) generates a separate dataset in `data/diagram_aligned/` with feature engineering before train-fitted robust scaling, the illustrated four engineered columns, and a reusable preprocessor. It reuses the deduplicated splits and records that the test partition was previously exposed. Existing experimental models and the separate rolling-feature mismatch are unchanged. Six focused tests passed, including feature values, train-only fitting and serialization.

Restoration update: the original research feature-engineering script and its three feature Parquet datasets were restored at the user's request. The regenerated test feature file matches the SHA-256 hash in the frozen evaluation manifest. Existing research models and reports remain separate from the diagram-aligned workflow; using the latter requires updated training scripts and newly trained models. Original feature metadata remains unchanged.

## Production preprocessing and inference validation

Audit performed on 2026-11-15.

| Task | Status | Evidence / notes |
|---|---|---|
| Wrap F0/F1 in a scikit-learn `Pipeline` / `ColumnTransformer` | Complete | `preprocessing_pipeline.py` provides a train-fitted scikit-learn `Pipeline` that emits legacy API columns plus F0/F1 and interaction features. |
| Test batch features against single-row API inference | Partial | `test_batch_and_single_row_pipeline_outputs_match` verifies consistency within inference only; it does not establish parity with offline rolling features. |
| Benchmark transformation latency below 2 ms per transaction | Complete | 1,000-transaction benchmark: 0.189739 ms per transaction. |
| Serialize fitted preprocessing pipeline with joblib | Complete | `models/creditcard_preprocessing.joblib` is generated and reloads as a scikit-learn `Pipeline`. |
| Validate preprocessing implementation | Complete | `tests/test_creditcard_features.py`: 4 tests passed. |

## Baseline model comparison and validation curves

Completed on 2026-11-15 with `scripts/compare_creditcard_models.py`.

| Task | Status | Verified result / evidence |
|---|---|---|
| Train Logistic Regression baseline | Complete | L2 Logistic Regression with `class_weight="balanced"`, fitted for F0 and F1. |
| Train Random Forest baseline | Complete | Random Forest with `n_estimators=200`, `max_depth=12`, and `class_weight="balanced"`, fitted for F0 and F1. |
| Compare F0 vs F1 with 5-fold `TimeSeriesSplit` | Complete | Five chronological folds were run for both models and both feature sets on the training partition. |
| Plot validation Precision-Recall curve | Complete | Saved to `reports/models/creditcard_validation_precision_recall.png`. |
| Plot validation ROC curve | Complete | Saved to `reports/models/creditcard_validation_roc.png`. |
| Save comparison metrics and model bundles | Complete | Metrics saved to `reports/models/creditcard_f0_f1_comparison.json`; four model bundles saved under `models/creditcard/`. |

Validation highlights:

- Best validation average precision: Random Forest F0, `0.8604`.
- Best validation ROC-AUC: Logistic Regression F1, `0.9849`.

## Class imbalance handling

| Task | Status | Evidence / notes |
|---|---|---|
| Cost-sensitive weighting | Implemented | `scripts/compare_imbalance_strategies.py` uses `class_weight="balanced"` for Logistic Regression and Random Forest, and computes XGBoost `scale_pos_weight` from the chronological training partition. |
| SMOTE on training data only | Implemented | The same script applies `SMOTE(sampling_strategy=0.1, random_state=42)` only to the 70% training partition; validation and held-out test data remain untouched. |
| Borderline-SMOTE on training data only | Implemented | The same script supports `BorderlineSMOTE(sampling_strategy=0.1, random_state=42)` and never resamples validation or test data. |
| Compare weighting, SMOTE, and Borderline-SMOTE | Complete for Logistic Regression | F1 benchmark saved in `reports/models/creditcard_imbalance_f1.json`; the script also supports Random Forest and XGBoost. |
| Benchmark time, memory, validation PR-AUC, and FPR | Complete for Logistic Regression | The benchmark records resampling time, model-fit time, peak traced memory, validation/test average precision, and FPR at threshold 0.5. |

## Week 10: threshold calibration

| Task | Status | Evidence / notes |
|---|---|---|
| Sweep thresholds from 0.01 to 0.99 | Implemented | `scripts/tune_creditcard_thresholds.py` evaluates the validation probabilities at 99 thresholds. |
| Select threshold for Recall >= 85% with minimal false alarms | Implemented | Threshold is selected from validation data by minimizing validation FPR among thresholds meeting the recall target. |
| Quantify false alarms per 1,000 transactions | Implemented | Reports `false_alarms_per_1000` for validation and held-out test predictions. |
| Compare calibrated threshold with 0.50 | Implemented | JSON and CSV reports contain default 0.50 and calibrated metrics for both validation and test splits. |

## Week 11: TreeSHAP explainability

| Task | Status | Evidence / notes |
|---|---|---|
| Initialize TreeSHAP for final Random Forest and XGBoost | Implemented | `scripts/explain_tree_models.py` loads the final F1 class-weighted tree artifacts and initializes `shap.TreeExplainer`. |
| Compute global SHAP values on validation transactions | Implemented | SHAP values are computed across the full chronological validation partition. |
| Generate beeswarm and mean absolute SHAP plots | Implemented | Per-model plots and ranked CSVs are saved under `reports/explainability/`. |
| Inspect local true-positive and false-positive explanations | Implemented | Representative validation TP and FP waterfall plots are generated at each model's calibrated threshold. |

## Week 12: TreeSHAP optimization and deployment artifacts

| Task | Status | Evidence / notes |
|---|---|---|
| Benchmark raw TreeSHAP inference latency per transaction | Implemented | `scripts/benchmark_treeshap.py` records mean, median, and p95 milliseconds per validation transaction. |
| Compress background data with K-Means medoids, k=50 | Implemented | K-Means is fit on chronological training features and the nearest actual training row for each centroid is saved as the medoid background. |
| Verify top-3 SHAP ranking fidelity | Implemented | The report compares exact raw TreeSHAP and k=50-medoid TreeSHAP rankings using top-3 overlap. |
| Serialize final XGBoost/RF model and TreeSHAP explainers | Implemented | Raw and k=50-medoid bundles are serialized under `models/creditcard/`. |

## Week 13: FastAPI inference service

| Task | Status | Evidence / notes |
|---|---|---|
| Build FastAPI backend under `/app/api`, `/app/schemas`, and `/app/services` | Implemented | Application entry point and versioned routes are in the new `app/` package. |
| Define Pydantic schema for 30 credit-card fields | Implemented | `CreditCardTransaction` validates `Time`, `Amount`, and `V1`-`V28` with extra fields forbidden. |
| Implement `POST /api/v1/predict` and `POST /api/v1/explain` | Implemented | Both endpoints support the calibrated XGBoost and Random Forest models. |
| Add API integration tests | Implemented | `tests/test_api.py` covers prediction, SHAP explanation, and invalid payload validation. |

## Week 14: chronological replay and streaming

| Task | Status | Evidence / notes |
|---|---|---|
| Replay the 15% held-out set in Time order | Implemented | `scripts/replay_creditcard.py` and `CreditCardReplayService` read `creditcard_test.parquet`, sort by `Time`, and score each raw transaction. |
| Configure replay speed at 10, 50, 100, or 250 transactions/second | Implemented | CLI and API validation restrict speed to the four requested values. |
| Push scored events through SSE and WebSocket | Implemented | `GET /api/v1/replay/stream` provides SSE and `WS /api/v1/replay/ws` provides acknowledged event delivery. |
| Verify zero dropped messages during burst replay | Implemented | WebSocket events carry sequence IDs and require matching acknowledgements; integration test confirms 5/5 delivered and `dropped: 0`. |

## Week 15: live React dashboard

| Task | Status | Evidence / notes |
|---|---|---|
| Finalize React + TypeScript Vite + Tailwind dashboard | Implemented | `frontend/src/LiveDashboard.tsx` is the Vite entry view and Tailwind/PostCSS configuration is included. |
| Connect WebSocket client to live transaction feed | Implemented | The dashboard connects to `/api/v1/replay/ws`, sends replay configuration, and acknowledges every event. |
| Display Tx/sec, P95 latency, review queue, and high-risk alerts | Implemented | KPI cards calculate values from live scored events and backend model latency. |
| Add click-to-inspect flagged transaction drawer | Implemented | Flagged rows open a responsive drawer showing score, threshold, latency, amount, model, and V14/V17/V12/V10 inputs. |
| Add login page and role-based user management | Implemented | The live dashboard reuses `AuthScreen` and `UserManagement`; `admin` and `super_admin` roles can manage users, while standard users remain on the monitor view. |

