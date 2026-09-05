# FinGuard — GNN fraud detection

Fraud rarely looks suspicious one transaction at a time. It shows up in the
*connections*: funds gathered from many accounts, split again, cycled back
through intermediaries. FinGuard models payments as a graph and uses a Graph
Neural Network so each transaction is scored in the context of its neighbourhood,
not in isolation.

It is trained and evaluated on the public **Elliptic Bitcoin** dataset. A
Streamlit dashboard shows the resulting alert queue and, for any flagged
transaction, why the model scored it the way it did.

> Portfolio / learning project. Public data only — not a production compliance system.
> New to neural networks? Read [GUIDE.md](GUIDE.md) first — it explains every idea from scratch.

---

## The data

### Where it comes from

The [Elliptic dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)
was released with the paper *Anti-Money Laundering in Bitcoin* (Weber et al., 2019).
It is a graph of real Bitcoin transactions with a subset hand-labelled as licit or
illicit.

`data.py` downloads it automatically on the first run (via PyTorch Geometric's
`EllipticBitcoinDataset`). Three CSV files, ~700 MB unzipped, are fetched from
`https://data.pyg.org/datasets/elliptic/` and cached under `data/elliptic/`:

| file | rows | contents |
|---|---|---|
| `elliptic_txs_features.csv` | 203,769 | `txId`, `time_step` (1–49), then **165 anonymised features** per transaction |
| `elliptic_txs_edgelist.csv` | 234,355 | `txId1, txId2` — a payment flow from one transaction to another |
| `elliptic_txs_classes.csv` | 203,769 | `txId`, `class` — `1` = illicit, `2` = licit, `unknown` = unlabelled |

### What one row means

- A **node** = one Bitcoin transaction, described by 165 numbers. The dataset
  authors do not say what the numbers are; they state that 94 are "local"
  (properties of the transaction) and 72 are "aggregated" (already summarise the
  neighbouring transactions).
- An **edge** = Bitcoin flowing from transaction A into transaction B.
- A **label** exists for only ~23% of nodes:

| label | count | share |
|---|---|---|
| licit (0) | 42,019 | 20.6% |
| illicit (1) | 4,545 | 2.2% |
| unknown (−1) | 157,205 | 77.2% |

The unknown nodes are **kept in the graph** (so messages still pass through them)
but are excluded from training loss and from every reported metric.

### The time dimension

Every transaction belongs to one of **49 time steps** (~two-week windows). PyTorch
Geometric drops this column, so `data.py` reads it back from the raw CSV. It is
used to split the data (below) and to plot fraud over time in the dashboard.

---

## The pipeline

Each step reads the previous step's output. Run them in order.

### 1. Load and split — `data.py`

```
raw CSVs ─► build one graph:
             x           (203769, 165)   float   node features
             edge_index  (2, 234355)     int     the edges
             y           (203769,)       int     0 / 1 / -1
             time_step   (203769,)       int     1..49

           split by TIME, never randomly:
             train  = labelled nodes with time_step ≤ 30      (26,905 nodes)
             val    = labelled nodes with time_step 31–34     (2,989 nodes)
             test   = labelled nodes with time_step ≥ 35      (16,670 nodes)
```

**Why time and not random:** with a random split, a test transaction can be wired
to training transactions from the *future*. The GNN passes information along that
edge, the test score looks great, and the model then fails on live data. Training
on the past and testing on the future is the honest setup — and it is why the test
numbers below are lower than the validation numbers.

### 2. Add graph-shape tags — `features.py`

Five cheap rules computed straight from `edge_index`:

| tag | rule | why it matters |
|---|---|---|
| `fan_in` | in-degree in the top 1% | gathering funds from many sources |
| `fan_out` | out-degree in the top 1% | splitting funds across many destinations |
| `relay` | in-degree ≈ out-degree, both ≥ 2 | value passes straight through (a layering hop) |
| `reciprocal` | a return edge B→A exists | back-and-forth with one counterpart |
| `short_cycle` | node sits on a directed cycle of length ≤ 4 | round-tripping money |

They are appended to the features, so the model input becomes `(203769, 170)`, and
they are shown as plain-English labels on each alert in the dashboard.

### 3. Train — `train.py`

```
model    = GraphSAGE(170 → 128 → 128 → 1)     2 message-passing layers
loss     = focal loss                          handles the 90/10 imbalance
optimiser= AdamW, lr 5e-3
loop     = up to 300 epochs, full-batch (the whole graph fits in memory)
           after each epoch, score the validation set
           keep the best model (highest validation AUC-PR)
           stop if it hasn't improved for 50 epochs
threshold= the score cut-off that maximises F1 on validation (never test)
```

Outputs → `artifacts/model.pt`, `artifacts/metrics.json`, `artifacts/training_curve.png`.

### 4. Score everything — `predict.py`

Loads `model.pt`, runs it over all 203,769 transactions once, and writes two tables:

| `artifacts/scores.parquet` | one row per transaction: `node`, `tx_id`, `time_step`, `score`, `label`, `split`, `in_degree`, `out_degree`, `tags`, `alert` |
|---|---|
| `artifacts/edges.parquet` | the edge list as `src`, `dst` node indices, for the neighbourhood view |

### 5. Compare against non-graph models — `baseline.py` (optional)

Trains logistic regression and gradient boosting on the **same 170 features** with
no message passing, and prints a comparison. Writes `artifacts/baselines.json`.

### 6. Dashboard — `dashboard.py`

Reads the parquet files (and `model.pt` for the saliency calculation) and serves
the alert queue, the per-transaction neighbourhood graph, feature saliency, and
riskiest neighbours.

---

## Results

GraphSAGE, 2 layers, hidden 128, focal loss, early stopping on validation AUC-PR.

| metric | validation | test |
|---|---|---|
| AUC-PR | 0.885 | 0.558 |
| ROC-AUC | 0.965 | 0.886 |
| precision @ top 100 | 0.97 | 0.87 |
| recall @ 5% review budget | 0.28 | 0.50 |
| best F1 | 0.83 | 0.57 |

Test scores are lower than validation on purpose: the test window contains a
known dark-market-shutdown shift where every published model on this dataset
drops. Ranking quality at the top of the queue (precision@100 = 0.87) holds up,
which is what matters when analysts work a queue top-down.

![training curve](artifacts/training_curve.png)

### Does the graph help? (`python -m finguard.baseline`)

The same features, no message passing:

| model | test AUC-PR | test P@100 | test F1 |
|---|---|---|---|
| logistic regression | 0.22 | 0.07 | 0.37 |
| gradient boosting (HistGBDT) | **0.80** | **1.00** | **0.81** |
| GraphSAGE | 0.56 | 0.87 | 0.58 |

On Elliptic, gradient boosting wins — and that is the *known* result for this
dataset (Weber et al. found Random Forest beat their GCN too). The reason: 72 of
the 165 features are already hand-built one-hop neighbour aggregates, so a lot of
the graph signal is pre-baked into the table.

Where a GNN earns its place instead: graphs whose node features are weak on their
own, multi-hop patterns, and inductive / streaming scoring of transactions the
model has never seen. Elliptic is a clean benchmark to build the pipeline on, not
the case that favours graph learning most — hence the roadmap below.

---

## Design choices

**Why GraphSAGE.** It learns an aggregation over a node's neighbours rather than a
fixed embedding per node, so it works *inductively* — it can score a transaction
that was not in the training graph. That matches real fraud monitoring, where new
activity arrives constantly.

**Why focal loss.** Fraud is ~10% of labelled nodes. Plain cross-entropy lets the
easy "not fraud" cases dominate the gradient; focal loss down-weights them so the
model keeps learning from the rare positives.

**Why these metrics, not accuracy.** At 90/10 imbalance, "always predict licit" is
90% accurate and catches zero fraud. AUC-PR measures ranking quality on the rare
class; precision@100 is how clean the top of the queue is; recall@budget is how
much fraud you catch if analysts can only review the top X%.

---

## Run it

Requires Python 3.12. Uses [uv](https://docs.astral.sh/uv/) for dependencies.

```bash
uv sync

uv run python -m finguard.train      # downloads Elliptic (~700 MB) on first run, ~10 min on CPU
uv run python -m finguard.predict    # ~1 min
uv run python -m finguard.baseline   # optional
uv run streamlit run src/finguard/dashboard.py
```

The dashboard opens at **http://localhost:8501**.

**If `uv` is not found** (e.g. a terminal opened before uv was installed), the
virtual environment still works directly:

```powershell
.\.venv\Scripts\python.exe -m finguard.train
.\.venv\Scripts\python.exe -m finguard.predict
.\.venv\Scripts\streamlit.exe run src\finguard\dashboard.py
```

Tests and lint:

```bash
uv run pytest
uv run ruff check src tests
```

Docker (dashboard only — build the artifacts on the host first):

```bash
docker build -t finguard .
docker run -p 8501:8501 -v "$PWD/data:/app/data" -v "$PWD/artifacts:/app/artifacts" finguard
```

---

## Layout

```
src/finguard/
  data.py        download Elliptic, build the graph, split by time
  features.py    5 graph-shape tags
  model.py       GraphSAGE + focal loss
  metrics.py     AUC-PR, precision@k, recall@budget
  train.py       training loop + early stopping
  baseline.py    non-graph baselines (logreg, gradient boosting)
  predict.py     score every transaction -> parquet
  explain.py     per-alert explanation
  dashboard.py   Streamlit app
tests/           unit tests for metrics, features, model
artifacts/       model + score tables + metrics (created when you run)
data/            downloaded dataset (git-ignored)
```

---

## Limitations / what's next

- One graph, one snapshot. Real monitoring is a stream — a temporal GNN (TGN)
  is the natural next step.
- Node classification only. Edge-level (score a single transfer) and
  subgraph-level (flag a laundering pattern) heads would sit on the same encoder.
- The Elliptic features are anonymised, so feature explanations are indices, not
  named quantities.
- Bitcoin, not bank data. The IBM "Transactions for AML" dataset would add
  account-level structure and labelled laundering typologies.
