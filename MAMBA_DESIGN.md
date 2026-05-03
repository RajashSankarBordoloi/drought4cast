# Mamba for Drought4cast — Architecture Design & Reasoning

> This document is the authoritative design reference for the Mamba-based model(s)
> in drought4cast. Every design choice is grounded in the properties of **our specific
> problem**, not borrowed uncritically from traffic/weather papers.
>
> Read alongside ROADMAP.md Part III and the two reference papers in /references/.

---

## 1. Why Mamba — and Why It Is Non-Trivial for Our Problem

Standard Mamba (Gu & Dao 2023) is a **1D selective state space model**. Its core
advantage over Transformers is linear O(L) complexity in sequence length, while
retaining input-dependent (selective) state transitions that make it more expressive
than fixed-parameter SSMs like S4.

The challenge: **our data is not a 1D sequence**. We have:

```
X_spatial:  (T=12, C_s=13, N_pix≈5000)   — gridded spatiotemporal
X_telecon:  (T=12, C_tc=8)               — global context (same for all pixels)
y:          (N_pix,)                      — 3-class label per pixel
```

Any Mamba adaptation must answer three questions:
1. **What is the sequence?** — time steps, pixels, or both?
2. **How is space handled?** — implicitly (via serialization) or explicitly (via graph/conv)?
3. **Where do teleconnections enter?** — neither reference paper has a global context signal

Getting these wrong produces a model that is Mamba in name only.

---

## 2. What the Reference Papers Actually Do — and Why They Don't Directly Apply

### ST-Mamba (Shao et al., Information Fusion 2026)

**Their approach:** Flatten (T × N) into one 1D sequence of length T1 = T × N,
then run standard Mamba on it. Called "ST-Mixer".

**What this means for us:**
- T=12, N_pix=5000 → T1 = **60,000 tokens per training sample**
- Each "token" is a (timestep, pixel) pair; the SSM must implicitly discover spatial
  relationships from positional order alone
- No explicit graph; no explicit spatial inductive bias
- Theoretically elegant, practically very heavy at our scale

**Traffic vs. drought mismatch:**
In traffic (N=207–883 sensors, T=12 steps), T1 = 2,500–10,600 — manageable.
At T1 = 60,000 even Mamba's parallel scan becomes slow and memory-intensive.
More critically: the SSM processes pixels **in a fixed linear order** — it must
rediscover spatial locality from positional proximity, which is not guaranteed for
an arbitrary raster scan of an irregular masked grid.

**Verdict:** Theoretically appealing but computationally infeasible at our scale
without aggressive subsampling or patching. The implicit spatial learning assumption
is also questionable for our irregular masked domain.

### STG-Mamba (Li et al., arXiv 2024)

**Their approach:** Use a GNN (DynamicFilter-GNN) for spatial relationships; inject
the dynamic adjacency into Mamba's Δ parameter to modulate temporal state transitions.
Three-stream temporal input (recent/periodic/trend) fused via Kalman precision-weighting.

**What this means for us:**
- The SSM runs over time (L=12 steps) per node — sequence length is 12, not 60,000 ✓
- Spatial relationships come from a graph — we need to define one over 5000 pixels
- Three-stream design (recent/periodic/trend) is well-motivated for drought's
  multi-scale temporal structure ✓
- Kalman fusion is principled and directly transferable ✓
- "Global context" (teleconnections) is not handled — a gap we must fill

**Graph construction problem for India:**
A graph over 5000 pixels needs edges. Options in order of physical motivation:
1. **8-connectivity grid graph** — simple but assumes only local spatial dependencies
2. **Correlation-based graph** — connect pixels whose training-period SMP is correlated
   above threshold; captures regional coherence but is static
3. **Climate-zone block graph** — fully connected within agro-climatic zones,
   sparse between zones
4. **Teleconnection graph** — add long-range edges from known ENSO/IOD influence
   regions (Arabian Sea SST → Gujarat, Bay of Bengal → NE India)

**Verdict:** Strongest conceptual match for our problem. Three-stream temporal design
is directly motivated by drought physics. Key gap: no global context signal.
Graph construction is a design decision that needs domain knowledge.

---

## 3. Our Problem's Specific Requirements — What Any Architecture Must Satisfy

Before proposing a design, state what the architecture must handle:

| Requirement | Physical motivation |
|------------|-------------------|
| **R1: Long temporal memory** | SMP has 6–12 month autocorrelation; soil moisture memory is the dominant predictability source at monthly timescale |
| **R2: Strong seasonality** | Drought dynamics in June are fundamentally different from December; the model must know what month it is forecasting |
| **R3: Global context injection** | ENSO/IOD/MJO affect all pixels simultaneously but differently; this is a global conditioning signal with spatial modulation |
| **R4: Spatial coherence** | Drought propagates regionally; adjacent pixels are not independent; output maps should be spatially smooth |
| **R5: Ordinal class structure** | SEV < MOD < ND; a missed SEV is worse than a missed MOD; architecture should not treat classes symmetrically |
| **R6: Irregular domain** | ~5000 valid land pixels from a 129×135 grid; ~72% is ocean/invalid; full-grid operations waste compute |
| **R7: Feasible training** | Monthly data: 348 training samples; cannot afford huge parameter counts or massive sequences |
| **R8: Interpretable spatial patterns** | Reviewers and practitioners will want to know "which region, which predictor, which season" |

No single published Mamba paper satisfies all 8. Our design must address them explicitly.

---

## 4. Proposed Architecture: DroughtMamba

### 4.1 Core Design Philosophy

**Factorize the two sequence dimensions** — process time and space with separate (but coupled)
Mamba modules rather than flattening them. This keeps both sequence lengths manageable:
- Temporal Mamba: sequences of length T = 12 (months) ✓
- Spatial Mamba: sequences of length N_pix = 4949 ✓
- Flat fusion (ST-Mixer style): sequences of length 60,000 ✗

**Inject teleconnections at the temporal stage** — TC indices are time-series like the
spatial predictors; inject them at the point where temporal dynamics are modeled.

**Use bidirectional spatial scan** — drought propagates in both directions spatially;
unidirectional scan imposes an artificial causal constraint with no physical basis.

**Use a two-stream temporal design** — recent anomaly (last 3 months) and long-term
accumulated deficit (last 12 months). These two timescales capture drought's key
memory structure without requiring non-contiguous indexing or lookbacks exceeding
seq_len=12. The cyclic forecast-month encoding in x_telecon already provides explicit
seasonality context, making a separate seasonal stream redundant with 348 training samples.

### 4.2 Architecture Diagram

```
INPUT
  X_spatial:  (B, T, C_s, N)     — 13 channels, T months, N=4949 valid pixels
  X_telecon:  (B, T, C_tc)       — 8 channels (6 TC + sin/cos month), T months

══════════════════════════════════════════════════
STAGE 1: INPUT EMBEDDING
══════════════════════════════════════════════════

  Per-pixel feature projection:
    X_proj = FC(X_spatial)         (B, T, D, N)    — project C_s → D

  Teleconnection broadcast:
    X_tc_bc = broadcast(X_telecon) (B, T, C_tc, N) — same TC for all pixels

  Concatenate per pixel per timestep:
    X_in = concat([X_proj, X_tc_bc]) along channel dim
           shape: (B, T, D+C_tc, N)

  Pixel identity embedding (learnable):
    E_pix ∈ R^{N × D_e}           — each pixel gets a unique learned embedding
    X_in = X_in + E_pix            — added across T dimension

══════════════════════════════════════════════════
STAGE 2: TWO-STREAM TEMPORAL MAMBA
  (STG-Mamba Kalman fusion, drought-adapted)
══════════════════════════════════════════════════

  Why two streams, not three:
    A seasonal stream (same months, prior year) requires data at t-15 to t-12 —
    i.e. ≥15 months of lookback. This lies outside our seq_len ≤ 12 sweep range
    and cannot be derived from a contiguous window without special indexing logic.
    Crucially, the cyclic forecast-month encoding in x_telecon (channel 6-7) already
    provides explicit seasonality conditioning, making a separate seasonal stream
    largely redundant for our 348-sample training set where added complexity risks
    overfitting.

  Decompose the seq_len lookback window into two streams:
    Recent stream    S_r: last 3 months  → X_in[t-2 : t+1]    (L_r = 3)
    Long-term stream S_l: full seq_len   → X_in[t-T+1 : t+1]  (L_l = T, T=12)

    S_r captures the current soil moisture state and recent rainfall deficit —
    the dominant predictor at lead=1.
    S_l captures the accumulated annual deficit and slow multi-month memory —
    the dominant predictor at lead=2,3.

  For each stream, run Mamba over time dimension:
    H_r = TemporalMamba_r(S_r)   (B, D_h, N)   — Mamba over L_r=3  steps
    H_l = TemporalMamba_l(S_l)   (B, D_h, N)   — Mamba over L_l=12 steps

    Each TemporalMamba: standard 1D Mamba over time axis,
    applied independently to each pixel (shared weights across pixels).
    Teleconnections + forecast month encoding are part of the input (Stage 1).

  Kalman precision-weighted fusion (from STG-Mamba):
    σ_r² = σ_l² = 1.0   (fixed frozen buffers — uninformative equal prior)
    H_fused = (H_r + ε · H_l) / (1 + ε)
    ε = learnable scalar initialised to 1.0 (learns asymmetric stream weighting from data)
    Output: (B, D_h, N)

    Rationale for fixed σ² = 1.0:
      Estimating σ² from a random-weight forward pass is unsound — random hidden
      states carry no information about stream reliability. Since ε is a free learned
      parameter, initialising σ_r² = σ_l² = 1.0 (equal precision prior) is the
      principled uninformative choice. ε then learns the correct balance from data.
      The formula simplifies to a precision-weighted average with one learned weight,
      which is expressive, robust at 348 training samples, and honest about priors.

  Physical interpretation of Kalman weights:
    High σ_r² (recent stream highly variable across training) → lower weight on recent
    at that pixel; model relies more on long-term memory. This is physically correct:
    pixels in highly variable rainfall zones (e.g. coastal Andhra) should weight
    long-term more than pixels in arid zones (Rajasthan) where SMP is more persistent.

══════════════════════════════════════════════════
STAGE 3: SPATIAL MAMBA
  (Bidirectional, Hilbert-curve-ordered)
══════════════════════════════════════════════════

  Reorder N pixels along Hilbert curve:
    Hilbert curve ordering maps 2D grid position → 1D index
    preserving spatial locality. Pre-computed; fixed.
    H_ordered: (B, N, D_h)

  Bidirectional Spatial Mamba:
    H_fwd = Mamba_forward(H_ordered)   (B, N, D_h)  — forward scan
    H_bwd = Mamba_backward(H_ordered)  (B, N, D_h)  — reverse scan
    H_spatial = H_fwd + H_bwd          (B, N, D_h)  — or concat + project

  Unorder: restore original pixel ordering
    H_out: (B, N, D_h)

══════════════════════════════════════════════════
STAGE 4: CLASSIFICATION HEAD
══════════════════════════════════════════════════

  H_out → FC → (B, N, 3)
  Loss: focal loss + class weights + month-wise weighting
  Inference: argmax or softmax probabilities

══════════════════════════════════════════════════
SKIP CONNECTION
══════════════════════════════════════════════════
  Optionally: residual from pixel embedding E_pix
  into classification head (helps gradient flow)
```

### 4.3 Design Decisions Justified

| Decision | Justification |
|----------|--------------|
| Factorized temporal + spatial Mamba | Avoids 60,000-token sequences; each Mamba sees at most max(T=12, N=5000) tokens |
| Two-stream (recent 3m + long-term 12m) | Covers both the current state (dominant at lead=1) and annual accumulated deficit (dominant at lead=2–3); avoids ≥15m lookback needed for a seasonal stream; cyclic forecast-month encoding already handles seasonality; R1, R2 |
| Kalman fusion (not attention) | Principled precision-weighted fusion; stream variances estimated from training statistics, not learned; more robust with only 348 training samples; directly from STG-Mamba |
| Teleconnection + forecast-month encoding injected at Stage 1 | TC indices and forecast-month sin/cos are temporal; they belong with temporal modeling; forecast-month encoding replaces the need for a seasonal stream; satisfies R2, R3 |
| Pixel identity embedding | Each pixel has unique geomorphic context (elevation, soil type, land cover) not in the predictors; satisfies R8 |
| Bidirectional spatial Mamba | Drought has no preferred propagation direction in the scan ordering; R4 |
| Hilbert curve pixel ordering | Maximally preserves 2D spatial locality in 1D ordering; better than raster for irregular masked domain; R4, R6 |
| Shared TemporalMamba weights across pixels | Reduces parameters; enforces same temporal dynamics; pixel-specific weights would overfit with N_pix=5000 and only 348 training samples |
| Pixel identity embedding (not pixel-specific weights) | Allows pixel-specific context with far fewer parameters than pixel-specific model weights |

### 4.4 Optional Graph Enhancement (STG-Mamba-style)

If the basic DroughtMamba architecture (above) underperforms, enhance the Spatial Mamba
with graph modulation:

```
Graph construction (pre-computed):
  A_base: 8-connectivity grid adjacency over N_pix pixels
  A_corr: correlation-based edges (training-period SMP correlation > threshold)
  A = A_base + α * A_corr   (weighted combination)

DynamicFilter-GNN (between temporal and spatial stages):
  A_dyn = A + Linear(F)    — input-adapted adjacency
  H_gnn = GNN(H_fused, A_dyn)   (B, N, D_h)

Graph-modulated Spatial Mamba:
  Inject A_dyn into Δ parameter of spatial Mamba:
  Δ' = matmul(Δ, A_dyn_padded)
  (Following STG-Mamba's graph-selective scan algorithm)
```

This is a modular addition — the base DroughtMamba works without it.
Run as an ablation (ABL-M5 in the Mamba ablation table below).

### 4.5 Alternative: Patch-Based DroughtMamba

If N_pix=5000 is too large for the spatial Mamba, tile the India grid into
non-overlapping k×k patches and apply spatial Mamba over patches (not pixels).

```
Grid: 129 × 135
Patch size: 9 × 9 = 81 pixels/patch
Patches: ceil(129/9) × ceil(135/9) = 15 × 15 = 225 total patches
After masking (~28% land): ~60–65 patches with ≥50% valid pixels

Spatial Mamba runs over ~60 patches (L≈60) — very feasible.
Within each patch, apply a small ConvLSTM or MLP for local spatial mixing.
```

This reduces spatial sequence length from ~5000 → ~60 at the cost of losing
sub-patch spatial resolution in the Mamba component.

---

## 5. Mamba-Specific Ablation Study

Run these in order; each builds on the previous.

| ID | Configuration | Tests |
|----|--------------|-------|
| ABL-M0 | Single-stream temporal Mamba (full seq_len, no stream split, no spatial) | Baseline Mamba — is multi-scale temporal design worth it? |
| ABL-M1 | + Two-stream (recent 3m + long-term 12m) with Kalman fusion | Value of multi-scale temporal structure |
| ABL-M2 | + Spatial Mamba (unidirectional raster scan) | Value of spatial Mamba |
| ABL-M3 | Spatial Mamba: bidirectional vs. unidirectional | Value of bidirectionality |
| ABL-M4 | Spatial ordering: raster scan vs. Hilbert curve | Value of spatially-coherent ordering |
| ABL-M5 | + Graph-modulated spatial Mamba (correlation-based adjacency) | Value of explicit graph structure |
| ABL-M6 | Pixel identity embedding: with vs. without | Value of pixel identity |
| ABL-M7 | Kalman fusion vs. learned attention fusion over streams | Is Kalman superior with small training set? |
| ABL-M8 | Forecast-month encoding: present vs. absent | Value of explicit seasonal conditioning (links to H4) |
| ABL-M9 | Patch-based vs. pixel-level spatial Mamba | Efficiency vs. resolution trade-off |

---

## 6. Known Limitations of DroughtMamba (Be Honest in the Paper)

| Limitation | Root cause | What we will say in the paper |
|-----------|-----------|------------------------------|
| Temporal Mamba assumes pixels share the same temporal dynamics | Shared weights across pixels | "Pixel-specific temporal dynamics are captured through identity embeddings, not separate parameters — a trade-off between expressivity and overfitting risk given our 348-sample training set" |
| Spatial Mamba imposes a scan order with no physical basis | 1D Mamba is inherently ordered | "We mitigate this with Hilbert-curve ordering (preserves locality) and bidirectional scanning (removes directional bias); residual sensitivity to ordering is measured in ABL-M4" |
| No explicit teleconnection → pixel routing | TC injected uniformly; all pixels see same TC signal | "Spatial modulation of teleconnection impact is expected to emerge through the spatial Mamba; explicit routing via cross-attention is left for future work" |
| Calibration of rare SEV class is hard with 348 samples | Very few SEV events in training | "CMIP6 pre-training (future work) could improve SEV calibration; current study uses ensemble + temperature scaling" |
| Mamba's parallel scan breaks for very long sequences on some hardware | CUDA memory | "Patch-based variant (ABL-M9) provides a compute-efficient alternative with minor accuracy trade-off" |

---

## 7. Physics-Hybrid Option

From v3 code review: a soft physics loss is defensible. For DroughtMamba,
add an optional physics regularisation term to the training loss:

```
L_phys = Huber(δSM_pred, α · (P̄ − PET̄), δ=0.5)
```
Where:
- δSM_pred = predicted change in SMP between t and t+lead (derived from class logits)
- P̄ = spatial mean of log1p(rainfall) anomaly in the look-back window
- PET̄ = spatial mean of PET anomaly
- α = learnable scalar (regularised with L1 penalty: λ_α |α|)

Physical motivation: basin-scale soil moisture change is constrained by
precipitation − evapotranspiration (water balance). This is a soft constraint —
the model can violate it when the assumption breaks down (e.g., irrigation,
groundwater recharge). Learnable α captures the effective efficiency factor.

**When to include:** As an optional ablation. Include in the final model
only if it improves val HSS. Document the learned α value as a physically
interpretable model parameter.

---

## 8. Summary: What DroughtMamba Contributes

If implemented and ablated properly, DroughtMamba's contributions are:

1. **First Mamba-based model for agricultural drought classification** (SMP-based)
   at national scale (India, 0.25°)

2. **Factorized temporal-spatial Mamba** that avoids the 60,000-token sequence
   problem of direct ST-Mixer application at our data scale

3. **Two-stream temporal design** (recent 3m + long-term 12m) with Kalman precision-weighted
   fusion — motivated by drought's two dominant memory timescales (current state vs. annual
   accumulated deficit); avoids the ≥15m lookback required by a seasonal stream while the
   cyclic forecast-month encoding handles seasonality explicitly

4. **Hilbert-curve bidirectional spatial scan** for irregular masked geographic domains —
   novel over existing ST Mamba papers which assume regular grids or explicit graphs

5. **Global teleconnection conditioning** within the Mamba framework — not addressed
   in either reference paper

6. **Optional physics-hybrid loss** integrating water balance constraint — connects
   to the physical science literature reviewers in hydrology will appreciate
