Here is a complete, step-by-step **engineering and experimental workflow pipeline** designed directly around your 12-slide proposal. It translates your mathematical formulation and Q1–Q8 methodology into an actionable execution plan.

---

### End-to-End Capstone Workflow Pipeline

```text
[Phase 1: Data & Splits] 
        │  (Unlabeled Pretraining Pool + Stratified 5/10/20/50/100% Labeled Splits + OOD/Corrupted Test Sets)
        ▼
[Phase 2: Unified Pretraining Harness] 
        │  (Encoders: ResNet/DenseNet, ViT, Swin  |  Heads: Contrastive + Masked Reconstruction)
        ▼
[Phase 3: Baseline Training & Signal Profiling] 
        │  (Single Objectives + Fixed Mixes  ──►  Log s(t): cos(g1,g2), ||g||, loss trends, feature diversity)
        ▼
[Phase 4: Adaptive Controller Integration] 
        │  (Label-free Controller λ(t) = π_φ(s(t))  ──►  Update λ_c(t), λ_r(t) s.t. Σλ_k(t)=1, λ_k(t)≥0)
        ▼
[Phase 5: Controlled Downstream Evaluation] 
        │  (Transferability, Robustness, Label Efficiency across multiple seeds: AUROC, AUPRC, Calibration, CIs)
        ▼
[Phase 6: Ablations & Failure Analysis]
           (Signal ablations, fixed vs. adaptive, identifying when adaptation helps or fails)
```

---

### Phase 1: Dataset Preparation & Strict Split Control (Slide 8 & 9)
To ensure **zero label leakage** into self-supervised pretraining and a **controlled comparison** across all encoders:
1. **Select Datasets:**
   * **Primary Pretraining + In-Domain Downstream:** A large medical classification dataset with rich unlabeled volume (e.g., *CheXpert*, *NIH ChestX-ray14*, or *MIMIC-CXR* for chest X-rays; or *ISIC* / *HAM10000* for dermatology; or 2D *BraTS* slices).
   * **Transferability (Out-of-Distribution / Different Acquisition Setting):** A second dataset of the same modality from a different hospital/scanner (e.g., pretrain on *NIH ChestX-ray14*, transfer to *CheXpert* or *RSNA Pneumonia*).
2. **Create Locked Data Splits (Save indices to disk):**
   * **Pretraining Pool ($\mathcal{D}_U$):** Training images *with all labels stripped*.
   * **Label-Efficiency Subsets ($\mathcal{D}_L$):** Sample **5%, 10%, 20%, 50%, and 100%** of the labeled training set using stratified sampling.
   * **Multi-Seed Reproducibility:** Generate these exact splits across **3–5 fixed random seeds** so every encoder and baseline sees the exact same samples.
3. **Create Separate Synthetic Robustness Test Suites:**
   * Keep clean clinical test sets separate from synthetic stress tests. Generate corrupted versions of the test set with: (a) Gaussian/speckle noise, (b) contrast/brightness shifts, and (c) downsampled/lower resolution.

---

### Phase 2: Unified Multi-Objective SSL Architecture (Slide 3, 4 & 5)
Build a modular PyTorch codebase where the **encoder is swappable**, while preprocessing, augmentations, and training budget stay identical:
1. **Three Encoder Families (Inductive Bias Comparison):**
   * **CNN:** ResNet-50 or DenseNet-121 (local translation-equivariant convolutions).
   * **Pure Transformer:** ViT-Small or ViT-Base (global patch self-attention).
   * **Hierarchical Transformer:** Swin-Tiny or Swin-Small (shifted-window local-to-global attention).
2. **Dual SSL Heads (Attached to Encoder $f_\theta$):**
   * **Contrastive Branch ($\mathcal{L}_{\text{contrastive}}$):** A projection MLP head (e.g., SimCLR/MoCo-style InfoNCE loss) operating on two augmented views of the image.
   * **Reconstruction Branch ($\mathcal{L}_{\text{reconstruction}}$):** A lightweight decoder reconstructing masked image patches (for ViT/Swin, standard patch masking; for CNNs, sparse/block masking like SparK or SimMIM-style pixel/feature regression).
3. **Combined Objective:**
   $$\mathcal{L}(\theta, t) = \lambda_c(t)\,\mathcal{L}_{\text{contrastive}}(\theta) + \lambda_r(t)\,\mathcal{L}_{\text{reconstruction}}(\theta)$$

---

### Phase 3: Baselines & Representation Signal Profiling (Slide 6 & 8)
Before building the adaptive controller, run baselines for each of the 3 encoders and record how their internal signals behave:
1. **Run 3–4 Baselines per Encoder:**
   * Contrastive-only ($\lambda_c = 1, \lambda_r = 0$)
   * Reconstruction-only ($\lambda_c = 0, \lambda_r = 1$)
   * Fixed-weight mixes (e.g., $\lambda_c = 0.5, \lambda_r = 0.5$, and optionally $0.8/0.2$ or $0.2/0.8$)
2. **Log Label-Free Training Signals $s(t)$ at Every $N$ Steps/Epochs:**
   * **Gradient Alignment (Slide 6):** Compute gradients on a shared encoder subset (e.g., last block/projection interface) for both losses:
     $$g_c = \nabla_\theta \mathcal{L}_{\text{contrastive}}, \quad g_r = \nabla_\theta \mathcal{L}_{\text{reconstruction}}, \quad \cos(g_c, g_r) = \frac{g_c^\top g_r}{\|g_c\|\|g_r\|}$$
   * **Gradient Magnitude Ratio:** $\|g_c\| / (\|g_c\| + \|g_r\|)$ to detect if one objective dominates updates.
   * **Normalized Loss Trends:** Moving average of $\mathcal{L}_k(t) / \mathcal{L}_k(0)$ or loss reduction rate $\Delta \mathcal{L}_k(t)$.
   * **Feature Diversity / Collapse Indicators:** Effective rank (singular value entropy of batch embeddings) or feature variance/covariance off-diagonal energy (to catch representation collapse early).
3. **Analyze Q1/Q4 Hypothesis:** Plot $\cos(g_c, g_r)$ and feature diversity across epochs for ResNet vs. ViT vs. Swin. Check *where* gradient conflict ($\cos < 0$) or collapse occurs—this directly informs how your controller should behave.

---

### Phase 4: Adaptive Controller Design & Pretraining (Slide 7)
Implement the label-free controller $\lambda(t) = \pi_\phi(s(t))$ subject to $\lambda_k(t) \ge 0$ and $\sum_k \lambda_k(t) = 1$:
1. **Keep the Controller Simple, Stable, and Reproducible:**
   * Use an **Exponential Moving Average (EMA)** over $s(t)$ and a **temperature-scaled softmax** update so weights don't oscillate wildly step-to-step:
     $$\lambda(t) = \text{Softmax}\big(z(t) / \tau\big)$$
   * **Two Concrete Controller Designs to Compare:**
     * *Optimization-aware rule:* Adjust weights based on gradient conflict $\cos(g_c, g_r)$, gradient norm balance, and relative loss progress (e.g., boosting an objective if its relative progress stalls, or damping conflict when $\cos(g_c, g_r) < 0$ and one gradient norm dominates).
     * *Representation-aware rule:* Include feature diversity/rank in $s(t)$—if feature diversity drops (risk of collapse), up-weight $\mathcal{L}_{\text{contrastive}}$ (or variance-preserving term); if local detail/reconstruction stagnates, up-weight $\mathcal{L}_{\text{reconstruction}}$.
2. **Verify Zero Label Leakage:** Audit the controller code to confirm $\pi_\phi(s(t))$ never touches validation labels or downstream metrics during pretraining.

---

### Phase 5: Downstream Evaluation Protocol (Slide 8 & 9)
Freeze or fine-tune each pretrained encoder on the locked downstream splits:
1. **Evaluation Modes:**
   * **Linear Probing** (frozen encoder) to directly measure raw representation quality.
   * **End-to-End Fine-Tuning** across **5%, 10%, 20%, 50%, 100%** label fractions across all seeds.
2. **Measure All Three Pillars (Slide 9):**
   * **Label Efficiency:** Plot performance vs. label percentage (5% $\rightarrow$ 100%) for Adaptive SSL vs. Fixed-Mix vs. Single-Objective.
   * **Transferability:** Evaluate on the second (external/different-acquisition) medical dataset.
   * **Robustness:** Evaluate the fine-tuned models on the noise, contrast, and low-resolution test sets.
3. **Metrics & Uncertainty:**
   * Report **AUROC, AUPRC, Sensitivity, Specificity**, and **Calibration** (e.g., Expected Calibration Error / Brier Score).
   * Compute **mean $\pm$ 95% confidence intervals** (or standard deviation) across the random seeds.

---

### Phase 6: Ablations & Failure-Mode Analysis (Slide 8 & 10)
To prove *why* adaptation works (or identify *when* it fails, as noted in Slide 10):
1. **Controller Signal Ablations:** Remove one signal at a time from $s(t)$ (e.g., without $\cos(g_c, g_r)$, without feature diversity, without loss normalization) to see which signal drives the gain.
2. **Schedule Comparison:** Compare your adaptive $\lambda(t)$ against a simple *deterministic cosine/linear schedule* (e.g., shifting from reconstruction $\rightarrow$ contrastive over epochs) to prove that **dynamic feedback** actually outperforms a hand-crafted schedule.
3. **Failure Analysis:** Document cases where adaptation *does not* help (e.g., if a specific encoder like ResNet already aligns well with a fixed mix, or at 100% labels where fine-tuning washes out pretraining differences). Visualizing the learned $\lambda_c(t), \lambda_r(t)$ trajectories alongside $\cos(g_c, g_r)$ will make a compelling centerpiece figure for your thesis.

---

### Suggested Timeline (12-Week / 1-Semester Execution)
| Weeks | Milestone | Deliverable |
| :--- | :--- | :--- |
| **1–2** | Literature check (Slide 10 note) & Data setup | Locked train/val/test splits (5–100%), corrupted test sets |
| **3–4** | Modular SSL codebase | ResNet, ViT, Swin encoders + Contrastive & Masked Recon heads |
| **5–6** | Baselines & Signal Profiling | Single-objective & fixed-mix runs + plots of $\cos(g_1,g_2)$ and diversity |
| **7–8** | Adaptive Controller $\pi_\phi(s(t))$ | Label-free adaptive pretraining runs for all 3 encoders |
| **9–10** | Downstream Evaluation | Label efficiency (5–100%), transferability, robustness, calibration |
| **11–12** | Ablations, CIs & Writing | Signal ablations, $\lambda(t)$ trajectory plots, final thesis/presentation |

If you'd like, tell me **which medical dataset/modality** you plan to use and **what GPU resources** you have—I can help you pick the exact encoder sizes, masking strategy for CNNs vs. Transformers, and the exact mathematical update rule for $\pi_\phi(s(t))$.