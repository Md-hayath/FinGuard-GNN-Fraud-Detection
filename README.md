# FinGuard — GNN fraud detection

I built FinGuard to learn how **Graph Neural Networks** work by applying one to a
real problem: spotting fraudulent transactions. Instead of scoring each
transaction on its own, I model all transactions as a network and let the model
use each transaction's **neighbourhood** to decide how suspicious it is.

The project is the full pipeline — download the data, build the graph, train the
model, score every transaction, and serve the results in a dashboard that shows
*why* each transaction was flagged. I also benchmarked it against non-graph models
so I could see honestly where the graph approach helps and where it doesn't.

<<<<<<< HEAD
Trained and evaluated on the public **Elliptic Bitcoin** dataset (203,769
transactions, 234,355 payment edges).

> Learning / portfolio project on public data — not a production compliance system.
> If you're new to neural networks, [GUIDE.md](GUIDE.md) explains every idea from scratch.
=======

>>>>>>> 4a697edac1ae9361d09c213356f3581d4a162892

---

## Screenshots

| Overview — model quality and data at a glance |
|---|
| ![overview](docs/images/dashboard-overview.png) |

| Alert queue — transactions ranked by fraud score |
|---|
| ![alert queue](docs/images/alert-queue.png) |

| Transaction detail — neighbourhood graph + explanation |
|---|
| ![transaction detail](docs/images/transaction-detail.png) |

<sub>To capture these: run the dashboard, then save each view into `docs/images/`
with the file names above. See [docs/images/README.md](docs/images/README.md).</sub>

---

## What I set out to do

Fraud and money laundering are hard to catch one transaction at a time, because
the signal is in the **movement**: money gathered from many sources, split up,
passed through middle accounts, cycled back. A model that looks at transactions in
isolation can't see that shape.

So I wanted to:

1. Represent transactions as a graph (nodes = transactions, edges = payments).
2. Use a GNN so each transaction is scored **in the context of its neighbours**.
3. Evaluate it *properly* — the way a fraud team would, not with accuracy.
4. Make the output explainable — an analyst should see why an alert fired.
5. Check whether the graph is actually pulling its weight vs. a simpler model.

---

## Architecture

```
                        ┌──────────────────────────────────────────────┐
   Elliptic dataset     │                  data.py                     │
   (3 CSV files,   ───► │  download + cache      build graph tensors   │
    auto-downloaded)    │  data/elliptic/        x, edge_index, y       │
                        │                        split BY TIME          │
                        └───────────────────────┬──────────────────────┘
                                                │ Graph(train/val/test)
                                                ▼
                        ┌──────────────────────────────────────────────┐
                        │                features.py                   │
                        │  5 graph-shape tags from the edge list       │
                        │  x: (203769,165) ─► (203769,170)             │
                        └───────────────────────┬──────────────────────┘
                                                ▼
             ┌─────────────────────────┐   ┌────────────────────────────┐
             │       model.py          │   │        train.py            │
             │  GraphSAGE              │◄──│  focal loss, AdamW          │
             │  170→128→128→1          │   │  early stop on val AUC-PR   │
             └─────────────────────────┘   └───────────┬────────────────┘
                                                       │ artifacts/model.pt
                                                       │ artifacts/metrics.json
                                                       ▼
        ┌──────────────────────┐            ┌────────────────────────────┐
        │     baseline.py      │            │        predict.py          │
        │ logreg + gradient    │            │  score all 203k nodes      │
        │ boosting (no graph)  │            │  ► scores.parquet          │
        │ ► baselines.json     │            │  ► edges.parquet           │
        └──────────────────────┘            └───────────┬────────────────┘
                                                        ▼
                                   ┌────────────────────────────────────┐
                                   │            dashboard.py            │
                                   │  Streamlit — reads the parquet     │
                                   │  files + model.pt                  │
                                   │  · overview charts                 │
                                   │  · alert queue                     │
                                   │  · per-transaction: neighbourhood  │
                                   │    graph, feature saliency,        │
                                   │    riskiest neighbours (explain.py)│
                                   └────────────────────────────────────┘
```

---

## Folder structure

```
FinGuard-GNN-Fraud-Detection/
│
├── README.md                 this file
├── GUIDE.md                  beginner explanation of every concept
├── LICENSE
├── pyproject.toml            dependencies
├── uv.lock                   exact pinned versions
├── .python-version           3.12
├── Dockerfile                runs the dashboard in a container
│
├── src/finguard/             ── all my code ──
│   ├── data.py               download Elliptic, build graph, split by time
│   ├── features.py           5 graph-shape tags (fan-in/out, relay, ...)
│   ├── model.py              GraphSAGE network + focal loss
│   ├── metrics.py            AUC-PR, precision@k, recall@budget
│   ├── train.py              training loop + early stopping
│   ├── baseline.py           non-graph models for comparison
│   ├── predict.py            score every transaction → parquet
│   ├── explain.py            per-alert explanation
│   └── dashboard.py          Streamlit app
│
├── tests/                    unit tests (metrics, features, model)
│   ├── test_metrics.py
│   ├── test_features.py
│   └── test_model.py
│
├── docs/images/             screenshots for this README
├── .github/workflows/ci.yml  runs tests on every push
│
├── artifacts/               ── created when you run ── (large files git-ignored)
│   ├── model.pt              trained weights
│   ├── metrics.json          validation + test scores
│   ├── baselines.json        baseline comparison
│   ├── training_curve.png    loss / val-AUC-PR per epoch
│   ├── scores.parquet        every transaction scored
│   └── edges.parquet         edge list for the dashboard
│
└── data/elliptic/           ── downloaded dataset ── (git-ignored, ~700 MB)
```

---

## How I built it — step by step

### 1. Getting the data (`data.py`)

The [Elliptic dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)
comes from the paper *Anti-Money Laundering in Bitcoin* (Weber et al., 2019). I
load it through PyTorch Geometric, which downloads three CSV files (~700 MB
unzipped) and caches them under `data/elliptic/`:

| file | rows | what's in it |
|---|---|---|
| `elliptic_txs_features.csv` | 203,769 | `txId`, `time_step` (1–49), then **165 anonymised features** |
| `elliptic_txs_edgelist.csv` | 234,355 | `txId1, txId2` — money flowing from one transaction to another |
| `elliptic_txs_classes.csv` | 203,769 | `txId`, `class` — 1 illicit, 2 licit, unknown |

I turn this into one graph:

```
x           (203769, 165)   node features
edge_index  (2, 234355)     the edges
y           (203769,)       1 illicit / 0 licit / -1 unknown
time_step   (203769,)       1..49   (PyG drops this, so I read it back from the CSV)
```

Only ~23% of nodes are labelled (42,019 licit, 4,545 illicit). I keep the unlabelled
ones in the graph so messages still flow through them, but exclude them from the
loss and from every metric.

### 2. Splitting the data — by time, not randomly (`data.py`)

This was a deliberate decision. I split on `time_step`:

```
train = labelled nodes, time_step ≤ 30     26,905 nodes
val   = labelled nodes, time_step 31–34     2,989 nodes
test  = labelled nodes, time_step ≥ 35     16,670 nodes
```

If I split randomly, a test transaction could be connected to *future* training
transactions, and the GNN would pass information backward along that edge. The
test score would look great and then collapse on live data. Training on the past
and testing on the future is the honest setup — it's the main reason my test
numbers are lower than my validation numbers.

### 3. Feature engineering — graph-shape tags (`features.py`)

I added five simple rules computed straight from the edge list, because they
describe the *shapes* laundering makes:

| tag | rule | meaning |
|---|---|---|
| `fan_in` | in-degree in the top 1% | gathers funds from many transactions |
| `fan_out` | out-degree in the top 1% | splits funds across many transactions |
| `relay` | in ≈ out, both ≥ 2 | value passes straight through (a layering hop) |
| `reciprocal` | a return edge exists | back-and-forth with one counterpart |
| `short_cycle` | on a directed cycle ≤ 4 | round-tripping money |

They get appended to the features (`165 → 170`) and are also shown as plain-English
labels on each alert in the dashboard.

### 4. The model (`model.py`)

```
GraphSAGE:
  SAGEConv(170 → 128)  + BatchNorm + ReLU + dropout
  SAGEConv(128 → 128)  + BatchNorm + ReLU
  Linear(128 → 1)      one fraud score per node
```

I chose **GraphSAGE** because it is *inductive* — once trained it can score a
transaction it never saw, as long as its connections are known. That matches real
fraud monitoring, where new transactions arrive all the time.

### 5. Training (`train.py`)

- **Loss:** focal loss — fraud is ~10% of labelled nodes, and focal loss stops the
  easy "not fraud" cases from dominating.
- **Loop:** up to 300 epochs, full-batch (the whole graph fits in memory).
- **Early stopping:** after each epoch I score the validation set and keep the best
  model by validation AUC-PR; I stop if it hasn't improved for 50 epochs.
- **Threshold:** the score cut-off is the one that maximises F1 **on validation**,
  never on test.

Outputs: `artifacts/model.pt`, `artifacts/metrics.json`, `artifacts/training_curve.png`.

![training curve](artifacts/training_curve.png)

### 6. Scoring + dashboard (`predict.py`, `dashboard.py`)

`predict.py` runs the model over all 203,769 transactions and writes two tables:

- `scores.parquet` — `node, tx_id, time_step, score, label, split, in_degree, out_degree, tags, alert`
- `edges.parquet` — the edge list, for the neighbourhood view

`dashboard.py` (Streamlit) reads those, plus `model.pt` for the saliency
calculation, and shows the overview, the alert queue, and a detail view per
transaction: its 2-hop neighbourhood drawn as a graph coloured by score, the input
features that pushed the score up, and its riskiest neighbours (`explain.py`).

### 7. Checking my work — baselines (`baseline.py`)

I trained a logistic regression and a gradient-boosting model on the **same 170
features** with no message passing, to see whether the graph was actually adding
anything.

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

Test is lower than validation because the test time steps contain a real event — a
darknet-market shutdown — that shifted the transaction patterns. Every published
model on this dataset drops there. The model still ranks well at the top of the
queue (precision@100 = 0.87), which is what matters when analysts work alerts from
most to least suspicious.

### Does the graph actually help?

Same features, no message passing:

| model | test AUC-PR | test P@100 | test F1 |
|---|---|---|---|
| logistic regression | 0.22 | 0.07 | 0.37 |
| gradient boosting (HistGBDT) | **0.80** | **1.00** | **0.81** |
| GraphSAGE (mine) | 0.56 | 0.87 | 0.58 |

**Gradient boosting beats my GNN on this dataset** — and that's the known result
for Elliptic (the original paper found Random Forest beat their GCN too). The
reason: 72 of the 165 features are already hand-built one-hop neighbour aggregates,
so a lot of the graph signal is already baked into the table.

I'm reporting this openly because running the baseline and being honest about it is
the point. A GNN earns its place on datasets where node features are weak on their
own, where patterns span many hops, and where you need to score brand-new nodes —
which is where I'd take this next.

---

## What I learned / what I'd do next

- **Evaluation is the hard part, not the model.** My first numbers looked amazing
  and it was a data-split bug. Fixing the temporal split dropped the numbers but
  made them real.
- **Always run the dumb baseline.** It told me the graph wasn't the bottleneck here.
- **Next:** the IBM "Transactions for AML" dataset (account-level structure, labelled
  laundering typologies), an edge-level head to score individual transfers, and a
  temporal GNN since real monitoring is a stream.

---

## Run it

Requires Python 3.12. Uses [uv](https://docs.astral.sh/uv/) for dependencies.

```bash
uv sync
uv run python -m finguard.train      # downloads Elliptic (~700 MB) first run, ~10 min on CPU
uv run python -m finguard.predict    # ~1 min
uv run python -m finguard.baseline   # optional
uv run streamlit run src/finguard/dashboard.py
```

Dashboard opens at **http://localhost:8501**.

**If `uv` isn't found** (terminal opened before it was installed), use the venv directly:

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
