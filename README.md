# GraphGuard

**Can a model spot illicit Bitcoin transactions in later snapshots?** GraphGuard compares a two-layer graph convolutional network (GCN), a residual GCN and a Random Forest on Elliptic, then uses a separate rule to find circular transfers in synthetic bank data.

**[Open the live demo](https://vanshikar19.github.io/GraphGuard/)** · [Run in Google Colab](https://colab.research.google.com/github/vanshikar19/GraphGuard/blob/main/GraphGuard.ipynb) · [Download the offline explorer](https://raw.githubusercontent.com/vanshikar19/GraphGuard/main/index.html) · [View the results](results/metrics.csv)

## Scan your own transfer file

[Open the local CSV scanner](https://vanshikar19.github.io/GraphGuard/#scan) and choose **Try sample** for a four-account example, or download [sample.csv](sample.csv). Files are read in the browser. GraphGuard sends no file contents to a server and does not persist the scan. Use anonymized IDs. A downloaded JSON report includes account identifiers and should be handled accordingly.

1. Choose or drop a UTF-8 file with a header, up to 5 MB, 100 columns and 10,000 data rows. Commas, tabs and semicolons are supported.
2. Map sender, receiver, timestamp and positive amount. Use unique account IDs across banks. Use YYYY-MM-DD HH:mm or ISO 8601 with a time. Times with no offset are treated as UTC. Map currency for mixed-currency files. An optional amount cutoff applies independently to each currency.
3. Choose **Run GNN + rules**. Review every transfer in descending score order, or filter to **GNN alert**. Inspect the arrows for a candidate ring and select each leg to see its source record. Filter by reason and export JSON for further review. Clear the file to reset.

The [scanner](scanner.js) checks strictly ordered, same-currency cycles of 3–6 accounts within 72 hours, 90–100% forwarding to a third account within 24 hours, five distinct senders or recipients within an hour, self-transfers and an optional amount threshold. Fan counts include all currencies. Repeated records count as separate transfers. The scanner displays one loop per account set and currency. If 500 groups or 1.5 million search steps are reached, the interface labels results as partial. Invalid records are skipped with reasons. Counts refer to this file only.

These are screening rules. A match cannot establish fraud, and no matches cannot rule it out. The Elliptic models require 165 specific features absent from ordinary bank transfers. Their benchmark metrics do not apply to uploads. Run `node scanner.test.js` to check the scanner, and rebuild the offline page with `python render.py` after changing the scripts.

## Two trained models for uploads

Both modes run [inference](inference.js) inside a browser worker with bundled parameters. Scores are uncalibrated. Model alerts and separately computed ring candidates are review cues, not fraud determinations. There is no automatic substitution of rule scores for model outputs.

**Account transfers** use [TransferNet v2](train_upload.py), a PyTorch graph classifier trained locally on IBM HI-Small. The original CSV fields still work. Optionally map a payment format column. If all values match ACH, Wire, Cheque, Cash, Bitcoin, Credit Card or Reinvestment, the model can distinguish ACH from other transfers. Unrecognized or missing values switch the entire file to standard mode. Do not infer or invent payment formats.

For each UTC day, the model computes 37 transfer features, including counterparty counts, repeated and reverse links, timing, amount variation and optional payment context. GraphSAGE-style mean aggregation pools these features across incoming and outgoing edges at both endpoints. The 185-value concatenation feeds two ReLU layers (64 and 32 units) and a single logit. Pooling is independent of trainable weights, so it is cached during training. IDs only define connections. Amounts are nominal, with no currency conversion. Each score can use activity later in the same day.

**Training and evaluation.** All splits use positive payment amounts sorted by timestamp, partitioned within dates into graphs of at most 10,000 transfers. September 1–5, 2022 provided 2,766,832 training edges. Graph construction used all of them. Supervised training used all 1,999 positives and a seeded 13% sample of negatives, for 361,160 loss examples. Training used AdamW, weighted binary cross-entropy, 36 epochs, a learning rate schedule and random payment-format masking. The 964,840 validation edges from September 6–7 determined checkpoint selection by summed F1 and average precision across both modes. Thresholds maximize validation F1 with a 30% validation precision floor in standard mode when feasible.

| IBM HI-Small test, September 8–18 | Precision | Recall | F1 | True alerts | False alerts |
|---|---:|---:|---:|---:|---:|
| [Original TransferNet](results/transfer_v1_metrics.json) | 24.73% | 14.93% | 0.1862 | 321 | 977 |
| [v2 standard](results/transfer_metrics.json) | 53.38% | 31.26% | 0.3943 | 672 | 587 |
| v2 with payment format | 66.25% | 51.30% | 0.5782 | 1,103 | 562 |

The original and standard modes use the same input columns. The last row uses additional information. The test set contains 1,346,673 transfers and 2,150 laundering labels. All results use the full class imbalance. This is a retrospective synthetic benchmark. No metrics have been established for real uploads.

**Sensitivity checks.** Regrouping the same held-out transfers into graphs of up to 1,000 rows without recalibration reduced precision/recall to 32.67%/31.12% in standard mode and 49.04%/51.35% with payment format. The last eight dates are unusually sparse and contain 655 tagged transfers among 1,108 payments. See the [separate September 8–10 comparison](results/transfer_sept8_10.json) for the effect of excluding those dates.
 Excluding those dates, the original model achieved 22.28% precision and 18.73% recall, v2 standard reached 33.77% and 19.06%, and v2 with format reached 57.17% and 38.66%.

**Bitcoin features** use the [residual GCN](results/residual.pt). Choose raw, headerless Elliptic features (transaction ID, integer step, 165 numeric columns in original order) and a CSV with the header `txId1,txId2`. Supply a complete snapshot, up to 10,000 nodes / 50 MB and 300,000 edge rows / 12 MB. The scanner scales using the training-only scaler, symmetrizes and deduplicates links, adds self-loops, and combines clipped standardized features with their normalized one-hop aggregate. Dropping nodes changes neighborhoods. External links are counted and ignored. Only the account-transfer mode searches for account rings.

The offline page already includes the two models. To reproduce the upload pipeline with the extracted datasets, Python environment below and Node.js, run from the project directory:

```sh
python train_upload.py HI-Small_Trans.csv
python export_elliptic.py
python check_inference.py elliptic_bitcoin_dataset
node scanner.test.js
python render.py
```

[Parity checks](check_inference.py) compare the sample against the PyTorch checkpoint and all of step 49 against the published residual GCN predictions. The published runs agreed within 0.000001. Training the additional model is independent of the original notebook.

## Try the explorer

Download [index.html](index.html) using **Download raw file** and open it in a browser. All data needed for the demo is embedded. No server, account or API key is required.

Drag the introductory particle globe to spin it, then choose **Explore the network**. The globe is decorative. The graph below uses the saved model outputs. Drag the network to orbit in three dimensions. The spherical layout and background particles are illustrative. Position and depth do not encode risk or transaction amounts. Lavender and orange spheres represent actual transactions, and moving dots indicate direction.

1. Start with step 36 and select transaction **200720749**. Compare the residual GCN and forest scores. Its label is unknown, so neither prediction can be verified.
2. Select a transaction from the GCN alert queue or use **Next alert**. **Isolate direct links** hides unrelated nodes. Compare each score against its own cutoff. The reset camera button restores the overview. Zoom centers on the selected transaction. Flow counts cover only the visible neighborhood. Orange marks residual GCN alerts and lavender marks scores below the validation cutoff.
3. Hover over the timeline to inspect all 49 steps. Select any test bar to load its graph. For each test step, the explorer starts at the highest-scoring original GCN node with 3–20 neighbors and follows up to four hops, capped at 80 nodes. These examples overrepresent alerts.
4. Choose **Account rings** and select A, B or C to follow the timestamps of the outgoing transfers. Letters are aliases local to each group.

## Investigate a prediction

[Open the score explanation](https://vanshikar19.github.io/GraphGuard/#why) after selecting a Bitcoin transaction. Use **Show a neighbor that changes the decision** to cycle through alerts in the published sample where masking one neighbor drops the GCN score below its cutoff. The two tables rank the three largest absolute score changes from each of two tests. The GCN is frozen. In the first test one standardized feature of the selected transaction is set to zero. In the second, all standardized features of one directly connected neighbor are set to zero. Zero represents the labeled training mean. Edges and normalization stay fixed. Neighbors come from the full snapshot, including those outside the visualization.

The [explanation script](explain.py) updates the residual GCN’s direct and self-loop inputs together for each feature mask. Neighbor masks remove only the corresponding normalized message. Its baseline matches the exported GCN scores within 0.000002 for this run. Feature numbers start at 1 after ID and time. Rankings show sensitivity to individual interventions. They do not establish causality, identify a person, or explain the Random Forest.

## Replay synthetic transfers

[Open the replay](https://vanshikar19.github.io/GraphGuard/#replay). Select a pattern and example, then play, pause, scrub or select an individual transfer. The display uses the payment amount and currency. Letter aliases reset per example. Playback preserves timestamp order with equal intervals. Tied timestamps cannot establish which transfer occurred first.

| Rule | Distinct matches | Unit |
|---|---:|---|
| Three-account loop in 72 hours | 2 | account sets |
| Five senders into one account in 60 minutes | 463 | receiving hubs |
| One sender to five recipients in 60 minutes | 30 | sending hubs |
| Four-account path in 24 hours, each intermediary forwards 90–100% in the same currency | 45 | account sets |

[patterns.py](patterns.py) sorts the first million HI-Small rows chronologically, excludes self-transfers, and keys accounts by bank and account identifier. Loops and paths require strictly increasing times. Fan rules count distinct counterparties and allow tied times. Matches may overlap. For each rule, the explorer shows the first five matches or all if fewer. Selection ignores laundering tags. The original notebook keeps the first loop encountered in file order, so replay may show a different rotation for the same accounts. These are review heuristics and cannot trace individual units of money.

## Google Colab benchmark

The test period contains **16,670 labeled transactions**, including **1,083 illicit**. Precision, recall and F1 refer to the illicit class. The original GCN and forest share a [Colab run](results/scores.csv). The [residual GCN](results/residual_metrics.csv) was trained locally on the same chronological split.

| Model | Cutoff | Precision | Recall | F1 | True alerts | False alerts | Missed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.3333 | 84.83% | 72.30% | **0.7807** | 783 | 140 | 300 |
| Residual GCN | 0.4499 | 63.47% | 52.63% | 0.5755 | 570 | 328 | 513 |
| GCN | 0.7762 | 53.48% | 46.08% | 0.4950 | 499 | 434 | 584 |

The residual model detected 71 additional illicit transactions in aggregate and produced 106 fewer false alerts than the original GCN. The forest still leads on all three metrics. All three models had access to Elliptic’s neighborhood features. This comparison does not isolate the effect of message passing. A useful follow-up is to repeat it using only local features.

### Residual GCN

Run `python train_residual.py path/to/elliptic_bitcoin_dataset` with the three extracted CSVs, then `python export_elliptic.py`, `python explain.py path/to/elliptic_bitcoin_dataset` and `python render.py`. The [training script](train_residual.py) saves a [checkpoint](results/residual.pt) with scaler parameters, weights and cutoff, plus [test-period scores](results/residual_scores.csv). The benchmark and Bitcoin inspector show these scores. Alert queues, feature masking and Elliptic uploads all use the residual GCN. The original model remains available for comparison.

The first layer learns separate weights for each transaction and its normalized neighborhood (XU + A_norm XW). The fixed graph product is cached before training. Standardized inputs are clipped to ±5. Two hidden layers of 128 and 64 units use ReLU and dropout. AdamW optimizes weighted binary cross-entropy. Validation average precision selects the checkpoint and validation F1 selects the cutoff. Several training choices changed together, so the gain cannot be attributed solely to the skip connection.

### Design and leakage checks

[Elliptic Bitcoin](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) contains 203,769 transaction nodes and 234,355 directed flows. After joining by transaction ID, 4,545 transactions are illicit, 42,019 are licit and 157,205 are unknown. Unknown nodes participate in graph propagation but never in supervision or scoring. Exported labels use 1 for illicit, 0 for licit and −1 for unknown.

| Period | Steps | Licit | Illicit | Purpose |
|---|---|---:|---:|---|
| Training | 1–30 | 23,951 | 2,954 | Fit scaler and classifiers |
| Validation | 31–34 | 2,481 | 508 | Choose GCN checkpoint and separate F1 cutoffs |
| Test | 35–49 | 15,587 | 1,083 | Evaluate frozen decisions |

- Exclude ID and time from the 165 input features. Verify every edge stays inside a snapshot. Only the GCN adds reverse edges for message passing.
- Train the GCN with 64 hidden channels, ReLU, 35% dropout, weighted cross-entropy and Adam. Keep the best validation average precision over up to 100 epochs with patience 15. Fit 150 balanced bootstrap trees for the baseline.
- Interpret scores as uncalibrated rankings. Completed snapshots can include downstream information unavailable at payment time. The benchmark cannot establish real-time performance or identify account owners.

### Synthetic account loops

Using [IBM AML-Data](https://github.com/IBM/AML-Data) and [Altman et al.](https://arxiv.org/abs/2306.16424), the independent screen reads the first million rows of [HI-Small](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml). Each account is keyed by bank and account ID. The rule requires three different accounts and strictly increasing transfer times along A → B → C → A within 72 hours. Self-transfers are excluded and rotations are deduplicated by account set.

[Two distinct groups](results/rings.csv) matched. All three transfers in each retained example carried a laundering tag. Tags were checked after selection. This tiny sample cannot measure detection accuracy. The rule does not verify amount continuity, ownership or criminal intent. IBM data is synthetic and separate from the Bitcoin models.

## Reproduce

**Colab** — Open the notebook above and select **Runtime → Run all**. The last cell downloads a ZIP. If Kaggle blocks anonymous requests, upload the Elliptic archive as `data.zip` and the extracted `HI-Small_Trans.csv` in Colab Files. Start from a fresh runtime. Replace the contents of `results/` with the exported files before rebuilding the explorer. The explanation and pattern scripts run locally after the Colab export. Keep the extracted Elliptic folder and IBM CSV in the repository root and run the last four commands below. Rebuild explanations whenever weights or scores change.

**Local** — Use Python 3.12 in a fresh virtual environment and run these commands from the repository root. Training replaces the checked-in run, so use a clean working copy.

```sh
python -m pip install -r requirements.txt
python train.py
python train_residual.py elliptic_bitcoin_dataset
python export_elliptic.py
python explain.py
python patterns.py
python verify.py
python render.py
```

To check the published run without retraining, run just `python verify.py` and `python render.py`. Both use only the standard library. The verifier recomputes confusion counts and metrics from the scores, checks graph nodes against predictions and validates cycle timing.

The [local CPU run](local_metrics.csv) used the versions in requirements.txt and produced F1 of 0.8120 (forest) and 0.4925 (GCN). Colab used scikit-learn 1.6.1, while local training used 1.10.0. Seed 42 is fixed. Library and runtime differences can change fitted models and thresholds. The exact cause of the gap has not been isolated.

## Artifacts

- [Notebook](GraphGuard.ipynb) and [Python script](train.py) cover preprocessing, EDA, training, evaluation and the independent cycle search.
- [Training history](results/training.csv), [label counts](results/timeline.csv) and [neighborhoods](results/cases.json) support the analysis. Open the Plotly [network](results/network.html) and [timeline](results/timeline.html) locally.
- [GCN state dictionary](results/gcn.pt) uses the architecture in the notebook. [Joblib archive](results/preprocessing_rf.joblib) holds the fitted scaler and forest as a tuple. Load only trusted files and match the training version of scikit-learn. The local requirements are for retraining.
- [Explorer template](explorer.template.html) and [renderer](render.py) build the self-contained interface. The staggered link lettering draws on [Fancy Components Letter Swap](https://www.fancycomponents.dev/docs/components/text/letter-swap), the draggable sphere on [ThreeUI Text Path Studies](https://threeui.com/text-animation/globe-study), and the spring tilt and foil highlight on [FeralUI Hologram](https://feralui.dev/). The implementation uses Canvas, SVG, CSS and JavaScript.

Original dataset archives are excluded. See the respective dataset pages for terms. IBM publishes the synthetic data under [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/).

