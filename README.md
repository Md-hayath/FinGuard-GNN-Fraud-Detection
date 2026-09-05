# FinGuard — GNN fraud detection

FinGuard scores financial transactions for fraud by modelling them as a graph
(nodes = transactions, edges = payments) and training a **Graph Neural Network**,
so each transaction is judged in the context of its neighbourhood rather than in
isolation — which is where laundering patterns actually show up.

End to end: download the data, build the graph, train the model, score every
transaction, serve an analyst dashboard with per-alert explanations, and benchmark
the whole thing against non-graph models to show where the graph approach helps
and where it doesn't.

Built and evaluated on the public **Elliptic Bitcoin** dataset — 203,769
transactions, 234,355 payment edges.

> Portfolio project on public data — not a production compliance system.
> [GUIDE.md](GUIDE.md) is a longer write-up with the concepts explained from the ground up.

---

## Codebase overview

### Architecture

```
                        ┌──────────────────────────────────────────────┐
   Elliptic dataset     │                  data.py                     │
   (3 CSV files,   ───► │  download + cache      build graph tensors   │
    auto-downloaded)    │  data/elliptic/        x, edge_index, y       │
                        │                        split BY TIME          │
                        └───────────────────────┬──────────────────────┘
                                                │ Graph(train / val / test)
                                                ▼
                        ┌──────────────────────────────────────────────┐
                        │                features.py                   │
                        │  5 graph-shape tags from the edge list       │
                        │  x: (203769, 165) ─► (203769, 170)           │
                        └───────────────────────┬──────────────────────┘
                                                ▼
             ┌─────────────────────────┐   ┌────────────────────────────┐
             │       model.py          │   │        train.py            │
             │  GraphSAGE              │◄──│  focal loss, AdamW          │
             │  170 → 128 → 128 → 1    │   │  early stop on val AUC-PR   │
             └─────────────────────────┘   └───────────┬────────────────┘
                                                       │ artifacts/model.pt
                                                       │ artifacts/metrics.json
                                                       ▼
        ┌──────────────────────┐            ┌────────────────────────────┐
        │     baseline.py      │            │        predict.py          │
        │ logreg + gradient    │            │  score all 203k nodes      │
        │ boosting (no graph)  │            │  ► artifacts/scores.parquet │
        │ ► baselines.json     │            │  ► artifacts/edges.parquet  │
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

### Folder structure

```
FinGuard-GNN-Fraud-Detection/
│
├── README.md                 this file
├── GUIDE.md                   extended write-up (concepts + full walkthrough)
├── LICENSE
├── pyproject.toml             dependencies
├── uv.lock                    exact pinned versions
├── .python-version            3.12
├── Dockerfile                 runs the dashboard in a container
│
├── src/finguard/              ── all my code ──
│   ├── data.py                download Elliptic, build graph, split by time
│   ├── features.py            5 graph-shape tags (fan-in/out, relay, ...)
│   ├── model.py               GraphSAGE network + focal loss
│   ├── metrics.py             AUC-PR, precision@k, recall@budget
│   ├── train.py               training loop + early stopping
│   ├── baseline.py            non-graph models for comparison
│   ├── predict.py             score every transaction → parquet
│   ├── explain.py             per-alert explanation
│   └── dashboard.py           Streamlit app
│
├── tests/                     unit tests (metrics, features, model)
│   ├── test_metrics.py
│   ├── test_features.py
│   └── test_model.py
│
├── docs/images/              screenshots for this README
├── .github/workflows/ci.yml   runs tests on every push
│
├── artifacts/                ── created when you run ── (large files git-ignored)
│   ├── model.pt               trained weights
│   ├── metrics.json           validation + test scores
│   ├── baselines.json         baseline comparison
│   ├── training_curve.png     loss / val-AUC-PR per epoch
│   ├── scores.parquet         every transaction scored
│   └── edges.parquet          edge list for the dashboard
│
└── data/elliptic/            ── downloaded dataset ── (git-ignored, ~700 MB)
```

### What each script does (run in this order)

| # | script | input | output | what happens |
|---|---|---|---|---|
| 1 | `data.py` | 3 Elliptic CSVs | a `Graph` object | download + cache the data, build `x` / `edge_index` / `y` / `time_step`, split **by time** into train / val / test |
| 2 | `features.py` | `edge_index` | `x` widened to 170 cols | compute 5 graph-shape tags (fan-in, fan-out, relay, reciprocal, short-cycle) and append them |
| 3 | `train.py` | the `Graph` | `model.pt`, `metrics.json`, `training_curve.png` | build GraphSAGE, train with focal loss, early-stop on validation AUC-PR, pick the alert threshold on validation |
| 4 | `predict.py` | `model.pt` + the `Graph` | `scores.parquet`, `edges.parquet` | run the model over all 203,769 transactions and save the score tables |
| 5 | `baseline.py` | the `Graph` | `baselines.json` | train logistic regression + gradient boosting on the same features, no graph, for comparison |
| 6 | `dashboard.py` | the parquet files + `model.pt` | a web app | alert queue, per-transaction neighbourhood graph, feature saliency, riskiest neighbours |

`metrics.py` and `explain.py` are helpers used by the others — the fraud metrics,
and the per-alert explanation (`explain.py`).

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

<sub>To add these: run the dashboard, save each view into `docs/images/` with the
file names above — see [docs/images/README.md](docs/images/README.md).</sub>

---

## The data

The [Elliptic dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)
was released with *Anti-Money Laundering in Bitcoin* (Weber et al., 2019). `data.py`
downloads it through PyTorch Geometric — three CSV files, ~700 MB unzipped, cached
under `data/elliptic/`:

| file | rows | contents |
|---|---|---|
| `elliptic_txs_features.csv` | 203,769 | `txId`, `time_step` (1–49), then **165 anonymised features** per transaction |
| `elliptic_txs_edgelist.csv` | 234,355 | `txId1, txId2` — Bitcoin flowing from one transaction into another |
| `elliptic_txs_classes.csv` | 203,769 | `txId`, `class` — 1 illicit, 2 licit, unknown |

- A **node** is one transaction, described by 165 numbers (94 "local" to the
  transaction, 72 already "aggregated" from its neighbours — per the authors).
- An **edge** is a payment flowing from transaction A into transaction B.
- Only ~23% of nodes are labelled:

| label | count | share |
|---|---|---|
| licit (0) | 42,019 | 20.6% |
| illicit (1) | 4,545 | 2.2% |
| unknown (−1) | 157,205 | 77.2% |

Unknown nodes stay in the graph (messages flow through them) but are left out of
the loss and every metric. Every transaction also has a **time step** (1–49,
roughly two-week windows), which I use for the split.

---

## Design decisions

**Split by time, not randomly.** Train = time steps ≤ 30, validation = 31–34,
test = ≥ 35. With a random split a test transaction can be wired to *future*
training transactions and the GNN passes information backward along that edge —
the score looks great and then fails on live data. Training on the past and
testing on the future is the honest setup, and it's why my test numbers are lower
than validation.

**GraphSAGE.** It learns an aggregation over a node's neighbours rather than a
fixed embedding per node, so it's *inductive* — it can score a transaction that
wasn't in the training graph. That matches real fraud monitoring, where new
activity arrives constantly.

**Focal loss.** Fraud is ~10% of labelled nodes. Plain cross-entropy lets the easy
"not fraud" cases dominate the gradient; focal loss down-weights them so the model
keeps learning from the rare positives.

**These metrics, not accuracy.** At 90/10 imbalance "always predict licit" is 90%
accurate and catches zero fraud. So I report **AUC-PR** (ranking quality on the
rare class), **precision@100** (how clean the top of the queue is), and
**recall@budget** (fraud caught if analysts review only the top X%).

**Graph-shape tags** (`features.py`). Five rules from the edge list — fan-in,
fan-out, relay, reciprocal, short-cycle — the shapes money movement makes. Fed to
the model as extra inputs and shown as plain-English tags on each alert.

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

![training curve](artifacts/training_curve.png)

Test is lower than validation because the test time steps contain a real
darknet-market-shutdown shift that changed the transaction patterns — every
published model on this dataset drops there. Ranking at the top of the queue
(precision@100 = 0.87) holds up, which is what matters when analysts work alerts
from most to least suspicious.

### Does the graph actually help?

Same 170 features, no message passing:

| model | test AUC-PR | test P@100 | test F1 |
|---|---|---|---|
| logistic regression | 0.22 | 0.07 | 0.37 |
| gradient boosting (HistGBDT) | **0.80** | **1.00** | **0.81** |
| GraphSAGE (mine) | 0.56 | 0.87 | 0.58 |

**Gradient boosting beats my GNN here** — the known result for Elliptic (the
original paper found Random Forest beat their GCN too). The reason: 72 of the 165
features are already one-hop neighbour aggregates, so a lot of the graph signal is
baked into the table. I'm reporting this openly because running the baseline and
being honest about it is the point. A GNN earns its place on data where node
features are weak on their own, where patterns span many hops, and where you need
to score brand-new nodes — which is where I'd take this next.

---

## What I learned / what's next

- **Evaluation is the hard part, not the model.** My first numbers looked amazing
  and it was a data-split bug. The temporal split dropped them but made them real.
- **Always run the dumb baseline** — it told me the graph wasn't the bottleneck.
- **Next:** the IBM "Transactions for AML" dataset (account structure + labelled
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
