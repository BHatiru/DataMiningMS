# LaTeX Report Handoff

This file is a continuation note for the next Copilot session that will finish `project_latex.tex` with the user's guidance.

## Why this file exists

The current LaTeX report is **out of date** relative to the project's current direction.

`project_latex.tex` still describes an older plan centered on:
- CrabNet / transformer-based modeling
- composition-only inputs
- no structural features
- single-GPU Colab/Kaggle constraints

But the project has since shifted toward **structure-aware graph models** and **transfer learning** after professor feedback.

The next session should use this file plus `PLAN.md` to update the LaTeX document accurately.

---

## Current project state

### Core task
Predict perovskite formation energy using machine learning on the Matbench benchmark, with emphasis on improving over the existing baseline.

### Main dataset
- `matbench_perovskites`
- 18,928 crystal structures
- target: formation energy (`e_form`, eV/atom)

### Required second dataset
Professor requested use of **two datasets**.

Selected pretraining dataset:
- `matbench_mp_e_form`
- 132,752 structures
- same target family: formation energy

This dataset is intended for transfer learning / pretraining before fine-tuning on perovskites.

### Current direction
The plan is now focused on:
1. improved GCN baseline
2. ALIGNN
3. transfer learning with ALIGNN (`matbench_mp_e_form` -> `matbench_perovskites`)
4. DeeperGATGNN

### User preferences / environment
- package manager: **uv**
- hardware available on lab PC: **RTX 5090, 32GB VRAM, 128GB RAM**
- notebooks should be self-contained
- data should be downloaded through the Matbench API, not carried manually

---

## Important: what is outdated in `project_latex.tex`

The current LaTeX file contains several statements that no longer match the agreed project direction.

### 1. Hypothesis is outdated
Current text says:
- transformer-based models pretrained on large datasets
- focus on CrabNet-style direction

This should be revised to reflect **graph neural networks and structure-aware learning**, with transfer learning as an additional strategy.

A better framing is:
- structure-aware graph models should outperform classical feature-based methods because crystal formation energy depends strongly on local bonding geometry and angular interactions
- transfer learning from larger formation-energy datasets may further improve generalization on perovskites

### 2. Methodology section is outdated
Current text says:
- baseline: Random Forest on matminer descriptors
- target: CrabNet transformer pretrained on `mp_e_form`
- no structural features

This should be replaced with something like:
- baseline: Random Forest on engineered descriptors
- intermediate baseline: existing message-passing GCN / MPNN
- target models: ALIGNN and DeeperGATGNN
- transfer learning: pretrain on `matbench_mp_e_form`, fine-tune on `matbench_perovskites`
- inputs are **crystal structures**, not only composition

### 3. Data section is misleading
Current text says:
- preprocessing: composition parsing, normalization
- no structural features

That is no longer correct for the graph-model path.

It should say:
- structures are loaded from Matbench as `pymatgen.Structure`
- graphs are constructed from atomic neighborhoods with cutoff-based edges
- edge features and possibly angular/line-graph information are used depending on the model
- Matbench 5-fold CV protocol is used for evaluation on perovskites

### 4. Resources section is outdated
Current text mentions:
- single GPU (Colab/Kaggle)
- CrabNet needs ~22GB VRAM

This should be updated to the actual environment:
- lab PC with RTX 5090 (32GB VRAM)
- 128GB system RAM
- modern PyTorch/CUDA environment managed with `uv`

### 5. Evaluation target may need revision
Current text says target MAE <= 0.045 eV/atom.

That target was reasonable for earlier baselines, but the new plan is more ambitious because leaderboard models are much better.

Known leaderboard references from `PLAN.md`:
- coGN: 0.0269 MAE
- ALIGNN: 0.0288 MAE
- DeeperGATGNN: 0.0288 MAE

The report should be careful here:
- if the team has **not yet reproduced** these numbers, present them as **leaderboard references / motivation**, not as achieved results
- if experiments are later run successfully, then update the target and final result claims based on actual outputs

---

## What has already been done

### Planning and research are complete
A detailed implementation plan already exists in:
- `PLAN.md`

That file includes:
- selected SOTA models
- architecture notes
- installation instructions using `uv`
- notebook-by-notebook implementation plan
- transfer learning strategy
- expected MAE ranges
- artifact saving plan
- data loading patterns

### Git repo is already set up
The project has already been initialized and pushed to:
- `https://github.com/BHatiru/DataMiningMS.git`

### Data handling decision is already made
The user asked whether datasets must be manually carried.
Answer: **no**.
Data can be downloaded automatically via the Matbench API and cached locally.

Useful note for the next agent:
- this means the report can say datasets are obtained programmatically from Matbench
- reproducibility is improved because data loading is scripted

---

## Existing experimental assets in the repo

### `Experiments/RF_2_featurizers.ipynb`
Purpose:
- EDA
- classical baseline with feature engineering
- random forest experiments

Session summary indicates this notebook includes:
- data loading via Matbench API
- histogram of formation energy
- crystal visualizations
- Magpie + SCM featurization
- Random Forest with 500 trees and 5-fold CV

Caution:
- not all cells were necessarily executed
- do not invent final RF metrics unless the notebook output is checked in the next session

### `Experiments/gcn_one (2).ipynb`
Purpose:
- simple graph baseline / MPNN baseline

Session summary indicates:
- graph construction from structure
- Gaussian RBF edge features (128 bins)
- 4 MPNN layers, hidden size 128
- mean pooling readout
- 5-fold CV setup
- rough performance remembered as about **6% MAPE**

Important caution:
- notebook output includes epoch-level MAE/RMSE logs
- unless the final aggregated results are explicitly extracted in the next session, avoid quoting an exact final MAE beyond what has already been discussed by the user

### `Experiments/ModNet.py`
Purpose:
- example / illustrative MODNet-related code
- not the main direction for the final project write-up

### `Experiments/autimatminer.ipynb`
Purpose:
- AutoML / Automatminer exploration
- likely useful as background baseline context, not the final headline method

### `Experiments/ML_models.ipynb`
Present in repo, but not yet deeply inspected in this session.
If the final report needs a complete baseline comparison section, this file may need to be checked.

---

## Professor feedback that changed the project direction

This context is important and should influence the report narrative.

Known feedback from earlier session:
- interim work received about **8.5/10**
- writing was too bullet-based
- results needed to improve
- project should clearly reflect a **data mining technical goal**
- professor asked to use **two datasets**

Implication for the final report:
- the final write-up should read more like a coherent technical story and less like slides
- the report should clearly explain the data mining angle, not just model benchmarking
- the report should explain why transfer learning and graph architectures were selected as principled next steps

---

## Recommended narrative for the revised LaTeX report

The next agent should not blindly preserve the old one-page wording.
A better storyline is:

1. **Problem**
   - DFT evaluation of perovskite stability / formation energy is expensive
   - screening candidate materials is slow without surrogate models

2. **Data mining angle**
   - the project is not only predicting a target
   - it also seeks to identify which structural patterns and graph-based interactions are most informative for formation energy prediction
   - transfer learning investigates whether patterns learned from a broader inorganic materials dataset transfer to the perovskite domain

3. **Data**
   - fine-tuning / benchmark dataset: `matbench_perovskites`
   - pretraining dataset: `matbench_mp_e_form`
   - both accessed through Matbench API
   - evaluation uses Matbench 5-fold CV for perovskites

4. **Methods**
   - baseline: Random Forest on engineered descriptors
   - simple graph baseline: existing MPNN / GCN notebook
   - advanced models: ALIGNN and DeeperGATGNN
   - transfer learning: pretrain ALIGNN on `mp_e_form`, fine-tune on perovskites

5. **Why these methods**
   - ALIGNN explicitly models 2-body + 3-body interactions through a line graph
   - DeeperGATGNN uses attention and deep residual message passing
   - both are closer to leaderboard-quality methods than the old composition-only plan

6. **Evaluation**
   - MAE primary metric
   - also RMSE, MAPE, and $R^2$ if available
   - compare baseline -> improved graph models -> transfer learning

7. **Expected contribution**
   - show whether structure-aware graph models improve over classical descriptors
   - show whether pretraining on a larger formation-energy dataset improves perovskite performance

---

## Very important reporting rule

The next session should separate three kinds of statements:

### Safe to state now
- chosen datasets
- intended methodology
- current hardware/resources
- professor constraints
- leaderboard reference values from literature / Matbench
- existence of baseline notebooks and experiments

### Only state if verified in notebook outputs or saved artifacts
- exact RF performance numbers
- exact final GCN aggregate results
- exact MAE/RMSE/R^2 for any new graph model
- claims that transfer learning improved performance

### Do not claim unless actually completed
- successful ALIGNN training
- successful DeeperGATGNN training
- reproduced leaderboard-level results
- final comparison table with concrete values

In short: **do not let the report promise finished experiments that have not been run yet**.

---

## Concrete LaTeX edits the next agent will likely need to make

The next agent should update `project_latex.tex` roughly as follows:

### Replace / rewrite these sections
- `Problem & Impact`
- `Related Work`
- `Data`
- `Methodology`
- `Evaluation`
- `Resources & Reproducibility`
- `Risks & Ethics`
- `Timeline` (only if still needed)

### Specific content changes
- remove or demote CrabNet as the target model unless the user explicitly wants it retained as related work
- replace “no structural features” with graph / crystal structure processing
- mention `matbench_mp_e_form` as the second dataset for pretraining
- mention `ALIGNN` and `DeeperGATGNN` explicitly
- reflect the actual compute environment
- shift tone from slide bullets toward concise academic prose if possible

### Likely figure updates
The current file references:
- `method.png`

The next agent should ask the user whether:
- that figure exists and is still appropriate
- it should be replaced with a pipeline figure more aligned with the graph-model workflow
- it should be removed if no final figure is ready

---

## Suggested questions for the user in the next session

The next agent should probably ask a small set of focused questions before finalizing the LaTeX text:

1. Is the final report still intended to be a compact one-page / two-column summary, or can the structure be expanded?
2. Should CrabNet remain in related work only, or be removed entirely from the narrative?
3. Which experimental results are already safe to report as final numbers?
4. Does the user want the report to emphasize:
   - best predictive performance,
   - transfer learning,
   - graph attention interpretability,
   - or the broader data mining story?
5. Is `method.png` available and correct for the new workflow?

---

## Files the next agent should read first

1. `LATEX_REPORT_HANDOFF.md`  
   for continuation context

2. `PLAN.md`  
   for the agreed model roadmap and transfer-learning plan

3. `project_latex.tex`  
   for the current report text that needs revision

4. if exact numbers are needed, inspect:
   - `Experiments/RF_2_featurizers.ipynb`
   - `Experiments/gcn_one (2).ipynb`
   - possibly `Experiments/ML_models.ipynb`

---

## Bottom line for the next session

The LaTeX report should be rewritten from the old **CrabNet/composition-only** story into the new **structure-aware graph learning + transfer learning** story, while staying honest about what has already been completed versus what is still planned.

If there are no newly verified experiment outputs yet, the safest version of the report is:
- strong on motivation,
- clear on datasets and methods,
- explicit about transfer learning design,
- careful not to overclaim results.
