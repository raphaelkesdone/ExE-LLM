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

## 📑 Citation

Our paper is in the camera-ready submission phase. Complete bibtex citation format will be provided after formal acceptance into the conference.





