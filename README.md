# ExE-LLM: From Implicit Graph Encoding to Explicit Evidence

Official implementation of the paper: **"From Implicit Graph Encoding to Explicit Evidence: A Training-Free LLM Framework for Temporal Knowledge Graph Reasoning"** (Accepted by ACL 2026 Findings).

------

## 🌟 Overview

**ExE-LLM** is a training-free, test-time adaptive framework designed for reasoning on Temporal Knowledge Graphs (TKG). It addresses the distribution shift and inductive generalization challenges by converting implicit graph signals into explicit natural language evidence for Large Language Models (LLMs).

### Key Features

- **Decoupling Topology & Semantics**: Uses heuristic modules (Random Projection) for topology and LLMs for semantic reasoning.
- **Test-Time Adaptation**: Dynamically adjusts retrieval $k$-values and scoring weights ($\alpha, \beta$) based on query features like node degree and temporal gaps.
- **Explicit Evidence Generation**: Converts structural similarity and temporal activation patterns into natural language prompts (Part G).
- **High-Throughput Inference**: Supports manual data parallelism across multiple GPUs for efficient node retrieval.

------

## 📂 Repository Structure

The repository is organized into a modular structure for better scalability and readability:

```
ExE-LLM/
├── core/
│   ├── recall.py            # Multi-path retrieval (Temporal, Structural, Semantic)
│   └── scoring.py           # Heuristic scoring and Random Projection Module
├── sales_intent/            # Supervised intent and discrete-time survival models
├── explainability/          # Evidence-linked prediction and horizon explanations
├── utils/
│   ├── dynamic_few_shot.py  # Test-time example generation
│   └── realtime_plotter.py  # Performance visualization
├── main_link_prediction.py  # Entry for Temporal Link Prediction (A/B or Adaptive)
├── main_node_retrieval.py   # Entry for Node Retrieval (Pointwise/Multi-GPU)
├── requirements.txt         # Project dependencies
└── README.md                # Project documentation
```

------

## 🛠️ Quick Start

### 1. Environment Setup

Clone the repository and install the required dependencies:

```
git clone https://github.com/your-username/ExE-LLM.git
cd ExE-LLM
pip install -r requirements.txt
```

*Note: We recommend using Python 3.9+ and CUDA-enabled PyTorch (>=2.0.0).*

### 2. Data Preparation

All eight dynamic text-attributed graphs provided by [DTGB](https://github.com/zjs123/DTGB/tree/main) can be downloaded from [here](https://drive.google.com/drive/folders/1QFxHIjusLOFma30gF59_hcB19Ix3QZtk?usp=sharing).

| Dataset    | #Entity | #Relation | Train     | Vaild   | Test    |
| ---------- | ------- | --------- | --------- | ------- | ------- |
| ICEWS14    | 12,498  | 260       | 323,895   | -       | 341,409 |
| ICEWS05-15 | 10,094  | 251       | 368,868   | 46,302  | 46,159  |
| ICEWS1819  | 31,796  | 266       | 770,050   | 165,011 | 165,010 |
| GDELT      | 7,691   | 240       | 1,734,399 | 238,765 | 305341  |

Each graph is preserved through three files.

- **edge_list.csv:** stores each edge in DyTAG as a tuple. i.e., `(u, r, i, ts, label)`. `u` is the id of the source entity, `i` is the id of the target entity, `r` is the id of the relation between them, `ts` is the occurring timestamp of this edge, `label` is the label of this edge.
- **entity_text.csv:** stores the mapping from entity ids (e.g., `u` and `i`) to the text descriptions of entities.
- **relation_text.csv:** stores the mapping from relation ids (e.g., `r`) to the text descriptions of relations.

### 3. Running Link Prediction

To run the adaptive link prediction task with dynamic few-shot learning:

```
python main_link_prediction.py \
    --dataset_name ICEWS1819 \
    --neg_sampling_strategy global \
    --adaptive_k_struc \
    --adaptive_k_time \
    --adaptive_k_sem \
    --adaptive_alpha_beta \
    --k_time_factor 0.5 \
    --k_struc_deg_factor 0.2 \
    --k_sem_factor 0.1 \
    --alpha_range 0.25 \
    --beta_range 0.15 \
    --alpha_deg_factor 4 \
    --beta_maturity_factor 44 \
    --seed_value 42 \
    --enable_plotting
    --llm_model_path /path/to/your/llm
    --base_data_dir /path/to/your/Datasets
    --local_model_path /path/to/your/sentence/transformers
```

### 4. Running Node Retrieval

To run high-throughput node retrieval using Pointwise (Yes/No) scoring across multiple GPUs:

```
python main_node_retrieval.py \
    --dataset_name ICEWS1819 \
    --neg_sampling_strategy global \
    --adaptive_k_struc \
    --adaptive_k_time \
    --adaptive_k_sem \
    --adaptive_alpha_beta \
    --k_time_factor 0.5 \
    --k_struc_deg_factor 0.2 \
    --k_sem_factor 0.1 \
    --alpha_range 0.25 \
    --beta_range 0.15 \
    --alpha_deg_factor 4 \
    --beta_maturity_factor 44 \
    --seed_value 42 \
    --enable_plotting
    --llm_model_path /path/to/your/llm
    --base_data_dir /path/to/your/Datasets
    --local_model_path /path/to/your/sentence/transformers
```

------

## ⚙️ Core Parameters

| **Parameter**             | **Description**                                              |
| ------------------------- | ------------------------------------------------------------ |
| `--adaptive_k_*`          | Enable test-time adaptive adjustment for retrieval depth.    |
| `--use_relation_sem`      | Incorporate relation semantics into the heuristic scoring.   |
| `--use_dst_modeling`      | Enable destination-side modeling for bi-directional reasoning. |
| `--p_std_factor`          | Threshold factor for adaptive positive sample purification.  |
| `--neg_sampling_strategy` | Choose from `global`, `hard_positive`, `ambiguous`, or `recall_pool`. |

------

## Explainable sales-intelligence extension

The `sales_intent` and `explainability` packages add a separate supervised layer
on top of ExE-LLM's graph retrieval:

- `extract_temporal_features` creates recency, activity, and explicitly
  categorized pricing/demo/webinar/sales interaction features.
- `IntentPredictor` fits a binary logistic model. It can optionally calibrate
  probabilities on a separate held-out calibration set.
- `PurchaseHorizonPredictor` fits a discrete-time logistic survival model and
  handles right-censored accounts without treating an incomplete interval as a
  non-purchase.
- `EvidenceExtractor` preserves source event IDs. `PredictionExplainer` and
  `HorizonExplainer` return deterministic explanations that cite those IDs.
  Model contributions are reported on the log-odds scale, not as percentages.

The input contract is an `InteractionEvent` per source record, with a stable
`event_id`, timestamp, explicit `event_type`, and optional source text/entity
IDs. For example:

```python
from datetime import datetime, timezone

from explainability import (
    EvidenceExtractor,
    HorizonExplainer,
    PredictionExplainer,
)
from sales_intent import (
    InteractionEvent,
    IntentPredictor,
    PurchaseHorizonPredictor,
    extract_temporal_features,
)

events = [
    InteractionEvent(
        event_id="crm-evt-123",
        timestamp=datetime(2026, 12, 20, tzinfo=timezone.utc),
        event_type="pricing_visit",
        text="Visited the pricing page",
    ),
]
feature_set = extract_temporal_features(events, datetime.now(timezone.utc))
evidence = EvidenceExtractor().extract(events, feature_set)

# Fit on historical account-level features and binary purchase outcomes first.
# Calibration data must be held out from model fitting.
intent_model = IntentPredictor().fit(
    train_features,
    train_outcomes,
    calibration_features=validation_features,
    calibration_outcomes=validation_outcomes,
)
probability = intent_model.predict_probability([feature_set.values])[0]
explanation = PredictionExplainer().explain(
    evidence, intent_model.feature_contributions(feature_set.values)
)

horizon_model = PurchaseHorizonPredictor().fit(
    train_features, purchase_or_censor_days, purchase_observed
)
horizon_prediction = horizon_model.predict([feature_set.values])[0]
horizon_explanation = HorizonExplainer().explain(
    horizon_prediction,
    evidence,
    horizon_model.feature_contributions(feature_set.values),
)
```

For graph-derived predictors, pass numeric signals and the IDs of observed graph
records that support them to `extract_temporal_features` using `graph_signals`
and `graph_evidence_ids`. Supported signal names are
`structural_similarity_to_converted_accounts`,
`shared_converted_neighbors`, and
`semantic_similarity_to_converted_accounts`. The module does not infer a
converted-account cohort: those values must come from historical outcome labels
and ExE-LLM graph/embedding calculations, and cited IDs must resolve to
observed `InteractionEvent` records.

For horizon modeling, fit `PurchaseHorizonPredictor` with account features,
elapsed days to purchase (or censoring), and an `event_observed` boolean. Its
output includes cumulative purchase probability at each configured interval,
the model-derived interval with the largest probability mass, and residual
probability beyond the final interval.

These are reusable model components, not a pre-trained sales application:
the repository contains no CRM event schema, account-level purchase labels,
calibration cohort, or training data for commercial outcomes. Integrators must
map their source events to the normalized categories and fit/evaluate both
models on historical data before presenting probabilities. Numeric timestamps
are interpreted as days on a shared timeline; ISO timestamps are also
supported. No performance or calibration claim is made without that data.

------

## 📑 Citation

Our paper is in the camera-ready submission phase. Complete bibtex citation format will be provided after formal acceptance into the conference.





