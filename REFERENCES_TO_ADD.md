# Recommended References to Add

> Curated list of papers to find, download, and place in `/references/`.
> Confidence level indicates how certain I am of the exact title/authors/details.
> **Verify each before citing.**
>
> Grouped by the part of the ROADMAP they primarily support.

---

## GROUP 1 — Foundational methodology (very high confidence)

These are landmark papers that will be cited in methods sections and will withstand reviewer scrutiny.

### 1.1 Focal Loss
- **Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017)**
  *Focal Loss for Dense Object Detection.*
  ICCV 2017. arXiv:1708.02002.
  → **Why:** We use focal loss; cite the original. Also motivates why it handles class imbalance
  better than standard cross-entropy.

### 1.2 Deep Ensembles for UQ
- **Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017)**
  *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles.*
  NeurIPS 2017. arXiv:1612.01474.
  → **Why:** Foundation for our ensemble UQ approach (Part X). Shows deep ensembles outperform
  Bayesian NNs on calibration benchmarks.

### 1.3 Temperature Scaling / Calibration
- **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017)**
  *On Calibration of Modern Neural Networks.*
  ICML 2017. arXiv:1706.04599.
  → **Why:** Foundation for temperature scaling post-hoc calibration. Shows modern NNs are
  systematically overconfident; temperature scaling is the simplest fix.

### 1.4 ConvLSTM (the original paper)
- **Shi, X., Chen, Z., Wang, H., Yeung, D.-Y., Wong, W.-K., & Woo, W.-C. (2015)**
  *Convolutional LSTM Network: A Machine Learning Approach for Precipitation Nowcasting.*
  NeurIPS 2015. arXiv:1506.04214.
  → **Why:** The ConvLSTM model we are implementing traces back to this paper. Cite it.

### 1.5 Integrated Gradients (for LSTM saliency)
- **Sundararajan, M., Taly, A., & Yan, Q. (2017)**
  *Axiomatic Attribution for Deep Networks.*
  ICML 2017. arXiv:1703.01365.
  → **Why:** We use integrated gradients for LSTM interpretability (Part XI).

### 1.6 SHAP
- **Lundberg, S. M., & Lee, S.-I. (2017)**
  *A Unified Approach to Interpreting Model Predictions.*
  NeurIPS 2017. arXiv:1705.07874.
  → **Why:** Foundation for SHAP-based feature importance (Part XI).

---

## GROUP 2 — Probabilistic / proper scoring (high confidence)

### 2.1 Proper Scoring Rules / CRPS
- **Gneiting, T., & Raftery, A. E. (2007)**
  *Strictly Proper Scoring Rules, Prediction, and Estimation.*
  Journal of the American Statistical Association, 102(477), 359–378.
  → **Why:** Foundation for CRPS and CRPSS metrics (Part V). Any probabilistic forecasting
  paper in a climate journal must cite this.

### 2.2 Forecast Verification (textbook reference)
- **Wilks, D. S. (2011)**
  *Statistical Methods in the Atmospheric Sciences.* 3rd edition. Academic Press.
  → **Why:** Standard reference for HSS, ETS, PSS, Brier score definitions. Reviewers in
  hydrology/climate journals expect these metrics and this citation.

---

## GROUP 3 — Spatiotemporal DL for Earth system (high confidence)

### 3.1 EarthFormer (Transformer for Earth science)
- **Gao, Z., et al. (2022)**
  *EarthFormer: Exploring Space-Time Transformers for Earth System Forecasting.*
  NeurIPS 2022. arXiv:2207.05833.
  → **Why:** Directly relevant — shows Transformers excel at short-term (<6m) while ConvLSTM
  is better for long-term. Informs our model selection and interpretation.

### 3.2 PatchTST (temporal patching for time series)
- **Nie, Y., Nguyen, N. H., Seyfi, P., & Anumasa, S. (2023)**
  *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers.*
  ICLR 2023. arXiv:2211.14730.
  → **Why:** Motivates temporal patching strategy (Part IV). The patch-as-token approach
  reduces attention complexity from O(T²) to O(P²).

---

## GROUP 4 — Drought DL (high confidence, verify details)

### 4.1 Long-term drought forecasting with geospatial DL
- **Minoli, S., et al. or the arXiv:2309.06212 paper**
  *Long-term Drought Prediction Using Deep Neural Networks Based on Geospatial Weather Data.*
  Environmental Modelling & Software (2024). arXiv:2309.06212.
  → **Why:** Direct comparison benchmark — evaluates ConvLSTM vs EarthFormer for drought
  forecasting; shows ConvLSTM wins at 12-month horizon (directly relevant to our seq_len study).
  Also reports ROC AUC at 1m and 12m lead — comparable metric.

### 4.2 Skillful subseasonal soil moisture drought forecasts
- **[Authors TBC]**
  *Skillful Subseasonal Soil Moisture Drought Forecasts with Deep Learning–Dynamic Models.*
  Nature Communications, 2025. DOI: 10.1038/s41467-025-62761-3.
  → **Why:** Soil moisture drought forecasting with DL + physical model hybrid. Directly in
  our domain (SMP). Shows hybrid DL+dynamical model generates 1000 ensemble members in <60s.
  Important for framing our UQ approach.

### 4.3 India national-scale interpretable drought forecasting
- **[Authors TBC]**
  *Interpretable Transformer Model for National Scale Drought Forecasting: Attention-Driven
  Insights Across India.*
  Environmental Modelling & Software, 2025. DOI: 10.1016/j.envsoft.2025.XXX.
  → **Why:** The most directly comparable India study. Uses TFT for SPEI-3 at 30/60/90-day
  leads. Found IOD has highest attention weight. We should compare against their approach and
  results. This is a key competitor paper.

### 4.4 Loss functions for imbalanced precipitation classification
- **Yang, Y., et al. (2023)**
  *A Study on Loss Function Against Data Imbalance in Deep Learning Correction of Precipitation
  Forecasts.*
  Atmospheric Research, 281, 106500.
  → **Why:** Shows ordinal + Dice loss combination gives best ETS for rare events. Directly
  motivates our ordinal loss ablation (ABL-06, H3).

---

## GROUP 5 — Indian drought & teleconnections (moderate-high confidence)

### 5.1 ENSO and Indian monsoon (landmark paper)
- **Krishna Kumar, K., Rajagopalan, B., Hoerling, M., Bates, G., & Cane, M. (2006)**
  *Unraveling the Mystery of Indian Monsoon Failure During El Niño.*
  Science, 314(5796), 115–119.
  → **Why:** Establishes the physical mechanism for ENSO → Indian drought link. Cite in
  physical validation section (Part XI) when we validate model's ENSO sensitivity.

### 5.2 IOD and Indian drought
- **Ashok, K., Guan, Z., & Yamagata, T. (2001)**
  *Impact of the Indian Ocean Dipole on the Relationship Between the Indian Ocean Monsoon
  Rainfall and ENSO.*
  Geophysical Research Letters, 28(23), 4499–4502.
  → **Why:** Establishes IOD → Indian monsoon/drought link. Physical backing for why IOD
  is in our predictor set.

### 5.3 India drought climatology / review
- **Mishra, A. K., & Singh, V. P. (2010)**
  *A Review of Drought Concepts.*
  Journal of Hydrology, 391(1–2), 202–216.
  → **Why:** Standard review paper defining drought types (meteorological, agricultural,
  hydrological). Cite in problem formulation to distinguish our agricultural drought target
  from meteorological SPI/SPEI papers.

### 5.4 GLEAM soil moisture dataset
- **Martens, B., et al. (2017)**
  *GLEAM v3: Satellite-Based Land Evaporation and Root-Zone Soil Moisture.*
  Geoscientific Model Development, 10(5), 1903–1925.
  → **Why:** Our target variable (SMP) comes from GLEAM v3. Must cite the dataset paper.

---

## GROUP 6 — Experiment Methodology & Leakage Prevention (high confidence)

### 6.0.1 Leakage & Reproducibility Crisis
- **Kapoor, S., & Narayanan, A. (2023)**
  *Leakage and the Reproducibility Crisis in Machine-Learning-Based Science.*
  Patterns, 4(9), 100804. DOI: 10.1016/j.patter.2023.100804.
  → **Why:** Defines the 8-type leakage taxonomy (L1.1–L3.3) we audit against in Section 6.7
  of our ROADMAP. Shows Class II leakage (selection bias) inflates results by d_z = 0.93.
  Must-cite for our experiment protocol justification.

### 6.0.2 Grammar of ML Workflows
- **Roth, A. (2026)**
  *A Grammar of Machine Learning Workflows.*
  arXiv:2503.17479.
  → **Why:** Formalizes ML workflows into 8 kernel primitives with hard constraints
  (assess-once, prepare-after-split). We follow this grammar in our experiment protocol.
  Distinguishes formative evaluate (val, repeatable) from summative assess (test, terminal).

### 6.0.3 Statistical Comparisons of Classifiers
- **Demšar, J. (2006)**
  *Statistical Comparisons of Classifiers over Multiple Data Sets.*
  Journal of Machine Learning Research, 7, 1–30.
  → **Why:** Defines Friedman test + post-hoc Nemenyi for multi-model comparison, and
  Wilcoxon signed-rank for paired comparison. Foundation for our statistical comparison
  protocol (ROADMAP Section 14.3).

### 6.0.4 Cross-Validation for Time Series
- **Roberts, D. R., et al. (2017)**
  *Cross-Validation Strategies for Data with Temporal, Spatial, or Hierarchical Structure.*
  Ecography, 40(8), 913–929.
  → **Why:** Shows standard k-fold CV leaks temporal/spatial information. Motivates our
  blocked temporal split and spatial awareness in evaluation.

### 6.0.5 Unreproducible Variance in Neural Networks
- **Bouthillier, X., et al. (2021)**
  *Accounting for Variance in Machine Learning Benchmarks.*
  MLSys 2021.
  → **Why:** Quantifies seed inflation (d_z = 0.88, 92% prevalence). Justifies our
  5-seed multiseed_train.py protocol with mean ± std reporting.

### 6.0.6 Fair Baseline Comparison
- **Zeng, A., Chen, M., Zhang, L., & Xu, Q. (2023)**
  *Are Transformers Effective for Time Series Forecasting?*
  AAAI 2023. arXiv:2205.13504.
  → **Why:** Demonstrates simple baselines beat complex models when baselines aren't tuned.
  Motivates our equal-tuning-budget requirement for all models (Bug 5 in baseline audit).

---

## GROUP 7 — Explainability / XAI for climate DL (recent, verify)

### 7.1 XAI for drought drivers
- **[Authors TBC]**
  *Understanding the Drivers of Drought Onset and Intensification in the Canadian Prairies:
  Insights from Explainable Artificial Intelligence (XAI).*
  Journal of Hydrometeorology, 24(11), 2023.
  → **Why:** Shows how SHAP explains teleconnection-driven drought onset — methodology
  transferable to Indian drought analysis (Part XI).

### 7.2 STAT-LSTM for spatiotemporal SPEI
- **[Authors TBC]**
  *STAT-LSTM: A Multivariate Spatiotemporal Feature Aggregation Model for SPEI-Based
  Drought Prediction.*
  Earth Science Informatics, 2025.
  → **Why:** Directly comparable spatiotemporal SPEI prediction model. Useful to contrast
  our approach against.

---

## Priority order for downloading

```
Priority 1 (cite in methods section — get these first):
  - Lin et al. 2017 (Focal Loss)
  - Lakshminarayanan et al. 2017 (Deep Ensembles)
  - Guo et al. 2017 (Temperature Scaling)
  - Shi et al. 2015 (ConvLSTM)
  - Gneiting & Raftery 2007 (CRPS)
  - Martens et al. 2017 (GLEAM)
  - Mishra & Singh 2010 (Drought review)
  - Kapoor & Narayanan 2023 (Leakage taxonomy — cite in experiment protocol)
  - Demšar 2006 (Statistical comparison — cite in results section)

Priority 2 (cite in related work — get before writing):
  - arXiv:2309.06212 (Long-term drought DL, ConvLSTM vs EarthFormer)
  - Nature Comms 2025 (Subseasonal SMP drought forecasts)
  - EnvModSoft 2025 (India TFT drought paper — KEY competitor)
  - Krishna Kumar et al. 2006 (ENSO-India Science paper)
  - Gao et al. 2022 (EarthFormer, NeurIPS)

Priority 3 (cite in interpretability / ablation / protocol):
  - Lundberg & Lee 2017 (SHAP)
  - Sundararajan et al. 2017 (Integrated Gradients)
  - Nie et al. 2023 (PatchTST)
  - Yang et al. 2023 (Ordinal + Dice loss)
  - Ashok et al. 2001 (IOD)
  - Roth 2026 (Grammar of ML Workflows — cite in methodology)
  - Roberts et al. 2017 (CV for time series — cite in data split justification)
  - Bouthillier et al. 2021 (Seed variance — cite in multiseed protocol)
  - Zeng et al. 2023 (Fair baselines — cite in baseline comparison)
```
