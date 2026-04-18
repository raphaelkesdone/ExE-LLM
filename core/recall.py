# -*- coding: utf-8 -*-

import os
import argparse
import random
from collections import defaultdict
from typing import List, Set

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, util

# =====================================================================================
# 1. Data Loading and Preprocessing Functions
# =====================================================================================


def load_data_for_evaluation(dataset_name: str, base_data_dir: str, val_ratio: float, test_ratio: float):
    """
    To evaluate data loading, ensure the complete training and validation history is used under any configuration,
    while providing two independent test sets: transductive and inductive.
    """
    base_path = os.path.join(base_data_dir, dataset_name)
    graph_df = pd.read_csv(os.path.join(base_path, 'edge_list.csv'), index_col=0)
    entity_df = pd.read_csv(os.path.join(base_path, 'entity_text.csv'), index_col=0)
    relation_df = pd.read_csv(os.path.join(base_path, 'relation_text.csv'), index_col=0)

    entities = entity_df.sort_index()[['i', 'text']].values.tolist()
    relations = relation_df.sort_index()[['i', 'text']].values.tolist()

    node_num = max(graph_df['u'].max(), graph_df['i'].max()) + 1

    graph_df = graph_df.sort_values('ts').reset_index(drop=True)

    # --- Step 1: Perform standard time segmentation ---
    val_time, test_time = np.quantile(graph_df.ts, [1 - val_ratio - test_ratio, 1 - test_ratio])
    
    src_node_ids = graph_df.u.values.astype(np.longlong)
    dst_node_ids = graph_df.i.values.astype(np.longlong)
    node_interact_times = graph_df.ts.values.astype(np.float64)

    random.seed(2020) # Fix the seed to ensure consistent partitioning each time

    node_set = set(src_node_ids) | set(dst_node_ids)
    
    # --- Step 2: Identify new nodes required for inductive testing ---
    test_node_set = set(src_node_ids[node_interact_times > val_time]).union(set(dst_node_ids[node_interact_times > val_time]))
    new_test_node_set = set(random.sample(list(test_node_set), int(0.1 * len(node_set))))

    # --- Step 3: Construct a rigorous inductive training set ---
    # Remove all historical interactions related to the new node to create a training environment for identifying the new node
    new_test_source_mask = graph_df.u.map(lambda x: x in new_test_node_set).values
    new_test_destination_mask = graph_df.i.map(lambda x: x in new_test_node_set).values
    observed_edges_mask = np.logical_and(~new_test_source_mask, ~new_test_destination_mask)
    
    # Training Set Mask (Strictly Excluding New Nodes)
    train_mask_inductive = np.logical_and(node_interact_times <= val_time, observed_edges_mask)
    
    # --- Step 4: Prepare complete historical data required for evaluation ---
    # The validation set and transductive test set are not affected by the filtering of new nodes
    train_mask_full = node_interact_times <= val_time
    val_mask = np.logical_and(node_interact_times > val_time, node_interact_times <= test_time)
    test_mask = node_interact_times > test_time

    # Complete Historical Interaction (for model testing updates)
    full_train_list = graph_df[train_mask_full][['u', 'r', 'i', 'ts', 'label', 'idx']].values.tolist()
    full_val_list = graph_df[val_mask][['u', 'r', 'i', 'ts', 'label', 'idx']].values.tolist()

    # --- Step 5: Construct two independent test sets, Transductive and Inductive ---
    test_df_transductive = graph_df[test_mask]
    
    edge_contains_new_node_mask = np.array([(src in new_test_node_set or dst in new_test_node_set) for src, dst in zip(src_node_ids, dst_node_ids)])
    new_node_test_mask = np.logical_and(test_mask, edge_contains_new_node_mask)
    test_df_inductive = graph_df[new_node_test_mask]

    test_list_transductive = test_df_transductive[['u', 'r', 'i', 'ts', 'label', 'idx']].values.tolist()
    test_list_inductive = test_df_inductive[['u', 'r', 'i', 'ts', 'label', 'idx']].values.tolist()

    print("--- Data Loading (Corrected Logic) ---")
    print(f"Full history for model (Train + Val): {len(full_train_list) + len(full_val_list)} interactions")
    print(f"Test Set (Transductive): {len(test_list_transductive)} interactions")
    print(f"Test Set (Inductive): {len(test_list_inductive)} interactions with new nodes")

    return entities, relations, full_train_list, full_val_list, test_list_transductive, test_list_inductive, node_num


def get_llm_data(dataset_name: str, base_data_dir: str, val_ratio: float, test_ratio: float):
    """
    Load and process dynamic graph datasets.
    """
    base_path = os.path.join(base_data_dir, dataset_name)
    if not os.path.exists(base_path):
        raise FileNotFoundError(f"The dataset path does not exist: {base_path}")
        
    graph_df = pd.read_csv(os.path.join(base_path, 'edge_list.csv'), index_col=0)
    entity_df = pd.read_csv(os.path.join(base_path, 'entity_text.csv'), index_col=0)
    relation_df = pd.read_csv(os.path.join(base_path, 'relation_text.csv'), index_col=0)
    
    entities = entity_df.sort_index()[['i', 'text']].values.tolist()
    relations = relation_df.sort_index()[['i', 'text']].values.tolist()
    
    node_num = max(graph_df['u'].max(), graph_df['i'].max()) + 1
    rel_num = graph_df['r'].max() + 1
    
    graph_df = graph_df.sort_values('ts').reset_index(drop=True)
    
    n_total = len(graph_df)
    n_val = int(n_total * val_ratio)
    n_test = int(n_total * test_ratio)
    n_train = n_total - n_val - n_test
    
    train_df = graph_df.iloc[:n_train]
    val_df = graph_df.iloc[n_train : n_train + n_val]
    test_df = graph_df.iloc[n_train + n_val:]
    
    train_list = train_df[['u', 'r', 'i', 'ts', 'label', 'idx']].values.tolist()
    val_list = val_df[['u', 'r', 'i', 'ts', 'label', 'idx']].values.tolist()
    test_list = test_df[['u', 'r', 'i', 'ts', 'label', 'idx']].values.tolist()
    
    return entities, relations, train_list, val_list, test_list, node_num, rel_num


def get_query(qualruple: list):
    q_head = qualruple[0]
    q_rel = qualruple[1]
    q_tail = qualruple[2]
    q_time = qualruple[3]
    return q_head, q_rel, q_tail, q_time

# =====================================================================================
# 2. Implementation Function of Three-way Recall
# =====================================================================================

def get_active_i_set(q_time: int, top_k: int, all_events: list) -> list:
    active_nodes = {}
    # Traversing from back to front allows for faster identification of the most recent event
    for event in reversed(all_events):
        e_time = event[3]
        if e_time >= q_time:
            continue

        if event[0] not in active_nodes:
            active_nodes[event[0]] = e_time
        if event[2] not in active_nodes:
            active_nodes[event[2]] = e_time
            
    sorted_active_nodes = sorted(active_nodes.items(), key=lambda item: item[1], reverse=True)
    return [(node, time) for node, time in sorted_active_nodes[:top_k]]

def get_or_compute_entity_embeddings(entities: list, model_path: str, file_path: str, device: str) -> torch.Tensor:
    """
    Load or compute semantic vectors for all entities.
    """
    if os.path.exists(file_path):
        print(f"A cached vector file has been discovered. Loading from '{file_path}'...")
        embeddings = torch.load(file_path, map_location=device)
        print("Vector loading completed.")
        return embeddings
    
    print(f"Cache file not found. Loading model from local path '{model_path}'...")
    model = SentenceTransformer(model_path, device=device)
    
    print(f"Calculating semantic vectors for {len(entities)} entities...")
    texts_to_encode = [item[1] for item in entities]
    embeddings = model.encode(
        texts_to_encode, 
        convert_to_tensor=True, 
        show_progress_bar=True,
        device=device
    )
    
    print(f"Calculation completed, saving the vector to '{file_path}'...")
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    torch.save(embeddings, file_path)
    print("Save successful.")
    return embeddings

def get_semantically_similar_nodes(q_head_id: int, top_k: int, all_embeddings: torch.Tensor) -> list:
    """
    Retrieve the top_k nodes that are semantically most similar to the query node q_head.
    """
    if q_head_id >= len(all_embeddings):
        raise ValueError(f"The query ID {q_head_id} exceeds the range of the entity list.")
    query_embedding = all_embeddings[q_head_id]
    cos_scores = util.cos_sim(query_embedding, all_embeddings)[0]
    top_results = torch.topk(cos_scores, k=top_k + 1)
    
    similar_nodes = []
    for score, idx in zip(top_results.values, top_results.indices):
        if idx.item() == q_head_id:
            continue
        similar_nodes.append((idx.item(), score.item()))
    return similar_nodes


def get_structural_nodes(
    q_head_id: int, 
    top_k: int, 
    adj: defaultdict[int, set]
) -> list:
    """
    Receive an already constructed adjacency list to avoid repeated scanning and construction of all historical events.
    """
    if q_head_id not in adj:
        return []
    q_head_neighbors = adj[q_head_id]

    common_neighbors_count = []

    for node_id in adj.keys():
        if node_id == q_head_id or node_id in q_head_neighbors:
            continue
        count = len(q_head_neighbors.intersection(adj[node_id]))
        if count > 0:
            common_neighbors_count.append((node_id, count))

    common_neighbors_count.sort(key=lambda item: item[1], reverse=True)
    return common_neighbors_count[:top_k]

# =====================================================================================
# 3. Integrated recall function
# =====================================================================================

def get_candidate_set(
    query_event: List,
    all_events: List,
    all_entity_embeddings: torch.Tensor,
    adj: defaultdict,
    k_time: int,
    k_struc: int,
    k_sem: int
) -> Set[int]:
    q_head, _, _, q_time = get_query(query_event)

    # 1. Temporal Recall
    time_recalled_nodes_with_info = get_active_i_set(q_time, k_time, all_events)
    time_recalled_ids = {node_id for node_id, time in time_recalled_nodes_with_info}

    # 2. Structural Recall
    struc_recalled_nodes_with_info = get_structural_nodes(q_head, k_struc, adj)
    struc_recalled_ids = {node_id for node_id, count in struc_recalled_nodes_with_info}

    # 3. Semantic Recall
    sem_recalled_nodes_with_info = get_semantically_similar_nodes(q_head, k_sem, all_entity_embeddings)
    sem_recalled_ids = {node_id for node_id, score in sem_recalled_nodes_with_info}

    return time_recalled_ids.union(struc_recalled_ids, sem_recalled_ids)

