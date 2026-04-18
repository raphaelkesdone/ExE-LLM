# -*- coding: utf-8 -*-
import os
import argparse
from collections import defaultdict
from typing import List, Set, Dict
import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sentence_transformers import util



# =====================================================================================
# Calculate relational semantic vectors
# =====================================================================================

def get_or_compute_relation_embeddings(relations: list, model_path: str, file_path: str, device: str) -> torch.Tensor:
    """
    Load or compute semantic vectors for all relations.
    relations: list of (rel_id, rel_text)
    """
    if os.path.exists(file_path):
        print(f"A cached relationship vector file has been discovered. Loading from '{file_path}'...")
        embeddings = torch.load(file_path, map_location=device)
        print("Relationship vector loading completed.")
        return embeddings

    print(f"The relationship cache file was not found. Calculating relationship semantic vectors using the model '{model_path}'...")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_path, device=device)

    sorted_relations = sorted(relations, key=lambda x: x[0])
    texts_to_encode = [item[1] for item in sorted_relations]

    embeddings = model.encode(
        texts_to_encode,
        convert_to_tensor=True,
        show_progress_bar=True,
        device=device
    )

    print(f"Calculation completed, saving the relationship vector to '{file_path}'...")
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    torch.save(embeddings, file_path)
    return embeddings


# =====================================================================================
# 1. Core modules transplanted from TPNet
# =====================================================================================

class RandomProjectionModule(nn.Module):
    """
    This module maintains a series of temporal walk matrices through random feature propagation and extracts pairwise features from them.
    Ported from lxd99/tpnet/TPNet.py
    """

    def __init__(self, node_num: int, edge_num: int, dim_factor: int, num_layer: int, time_decay_weight: float,
                 device: str, beginning_time: np.float64, enforce_dim: int):
        super(RandomProjectionModule, self).__init__()
        self.node_num = node_num
        self.edge_num = edge_num
        if enforce_dim != -1:
            self.dim = enforce_dim
        else:
            # 维度设置为 min(dim_factor * log(2*edge_num), node_num)
            self.dim = min(int(math.log(self.edge_num * 2)) * dim_factor, node_num)

        print(f"--- RandomProjectionModule Initialization ---")
        print(f"   Structural Vector Dimension (dim): {self.dim}")

        self.num_layer = num_layer
        self.time_decay_weight = time_decay_weight
        self.beginning_time = nn.Parameter(torch.tensor(beginning_time), requires_grad=False)
        self.now_time = nn.Parameter(torch.tensor(beginning_time), requires_grad=False)
        self.device = device
        self.random_projections = nn.ParameterList()

        for i in range(self.num_layer + 1):
            if i == 0:
                # Layer 0 is the randomly initialized base projection
                self.random_projections.append(
                    nn.Parameter(torch.normal(0, 1 / math.sqrt(self.dim), (self.node_num, self.dim)),
                                 requires_grad=False))
            else:
                # Higher-order walk projections are initialized to 0
                self.random_projections.append(
                    nn.Parameter(torch.zeros_like(self.random_projections[i - 1]), requires_grad=False))

    def update(self, src_node_ids: np.ndarray, dst_node_ids: np.ndarray, node_interact_times: np.ndarray):
        """Update the time-walk matrix in batches."""
        src_node_ids = torch.from_numpy(src_node_ids).to(self.device)
        dst_node_ids = torch.from_numpy(dst_node_ids).to(self.device)
        next_time = node_interact_times[-1]
        node_interact_times = torch.from_numpy(node_interact_times).to(dtype=torch.float, device=self.device)
        time_weight = torch.exp(-self.time_decay_weight * (next_time - node_interact_times))[:, None]

        # Time Decay: Update decay from the last update time to the current batch time
        for i in range(1, self.num_layer + 1):
            decay_factor = np.power(np.exp(-self.time_decay_weight * (next_time - self.now_time.cpu().numpy())), i)
            self.random_projections[i].data *= decay_factor

        # Incremental Update: Impact of Adding New Interactions
        for i in range(self.num_layer, 0, -1):
            src_update_messages = self.random_projections[i - 1][dst_node_ids] * time_weight
            dst_update_messages = self.random_projections[i - 1][src_node_ids] * time_weight
            self.random_projections[i].scatter_add_(dim=0, index=src_node_ids[:, None].expand(-1, self.dim),
                                                    src=src_update_messages)
            self.random_projections[i].scatter_add_(dim=0, index=dst_node_ids[:, None].expand(-1, self.dim),
                                                    src=dst_update_messages)

        self.now_time.data = torch.tensor(next_time, device=self.device)

    def get_all_projections(self) -> torch.Tensor:
        """Obtain the final structural vector of all nodes (concatenation of projections of all orders)."""

        return torch.cat(list(self.random_projections), dim=1)


# =====================================================================================
# 计算历史伙伴权重的函数
# =====================================================================================

def calculate_historical_partner_weights(
        q_head_id: int,
        q_time: int,
        node_history: defaultdict[int, list],
        time_decay_rate: float
) -> dict:
    """
    Utilize preprocessed node history records to traverse only the relevant historical data of the current query node, thereby avoiding a full-scale scan.

    """
    partner_stats = defaultdict(lambda: {'count': 0, 'last_time': 0})

    if q_head_id not in node_history:
        return {}

    for partner_id, _, timestamp in node_history.get(q_head_id, []):
        if timestamp >= q_time:
            break
        partner_stats[partner_id]['count'] += 1
        partner_stats[partner_id]['last_time'] = timestamp

    partner_weights = {}
    for partner_id, stats in partner_stats.items():
        frequency = stats['count']
        last_interaction_time = stats['last_time']

        time_diff = q_time - last_interaction_time
        time_decay_factor = np.exp(-time_decay_rate * time_diff)
        final_weight = frequency * time_decay_factor
        partner_weights[partner_id] = final_weight

    return partner_weights


def compute_similarity_matrix(
        candidate_list: List[int],
        historical_partner_ids: List[int],
        all_embeddings: torch.Tensor,
        sim_type: str = 'semantic'
) -> torch.Tensor:
    """
    Calculate the similarity matrix between the candidate node list and the historical partner list.

    Parameter:
        candidate_list (List[int]): List of IDs of candidate nodes.
        historical_partner_ids (List[int]): List of IDs of historical partners.
        all_embeddings (torch.Tensor): A tensor containing all node feature vectors.
                                        For semantics, it can be referred to as 'all_entity_embeddings';
                                        for structure, it can be 'all_structural_embeddings'.
        sim_type (str): semantic' or 'structural', used for printing information.

    Return:
        torch.Tensor: A similarity matrix with a shape of [number of candidate nodes, number of historical partners].
    """
    print(f"--- Calculating the {sim_type} similarity matrix ---")

    # Step 1: Efficiently extract the required vectors from the total vector tensor using advanced indexing

    device = all_embeddings.device
    candidate_embeddings = all_embeddings[torch.tensor(candidate_list, device=device)]
    historical_embeddings = all_embeddings[torch.tensor(historical_partner_ids, device=device)]

    # Step 2: Calculate the cosine similarity matrix between the two sets of vectors

    similarity_matrix = util.cos_sim(candidate_embeddings, historical_embeddings)

    print(f"   The {sim_type} similarity matrix calculation is completed, and the matrix shape is: {similarity_matrix.shape}")
    return similarity_matrix


def calculate_candidate_scores(
        q_head_id: int,
        q_time: int,
        candidate_set: Set[int],
        node_history: Dict,
        all_semantic_embeddings: torch.Tensor,
        all_structural_embeddings: torch.Tensor,
        all_relation_embeddings: torch.Tensor = None,
        lambda_time: float = 0.01,
        alpha: float = 0.5,
        beta: float = 0.5,
        use_relation_sem: bool = True,  # Whether to integrate relational semantics
        use_dst_modeling: bool = True  # Whether to enable Dst-end reverse modeling
) -> Dict[int, float]:
    """
    Calculate the final value score for all candidate nodes (Source-end modeling + Destination-end modeling + Self-similarity).
    """
    device = all_semantic_embeddings.device
    candidate_list = sorted(list(candidate_set))
    if not candidate_list:
        return {}

    cand_tensor = torch.tensor(candidate_list, device=device)
    cand_emb_sem = all_semantic_embeddings[cand_tensor]
    cand_emb_str = all_structural_embeddings[cand_tensor]

    # -------------------------------------------------------------------------
    # Part 1: Source-Centric Modeling (Src -> Dst)
    # The 'historical partners + historical relationships' of query node u should be similar to candidate v
    # -------------------------------------------------------------------------
    score_src_vec = torch.zeros(len(candidate_list), device=device)

    # Obtain the valid history of u (t < q_time)
    u_hist_data = []
    if q_head_id in node_history:
        for p, r, t in node_history[q_head_id]:
            if t < q_time:
                u_hist_data.append((p, r, t))

    if u_hist_data:
        p_ids = [x[0] for x in u_hist_data]
        r_ids = [x[1] for x in u_hist_data]
        ts_list = [x[2] for x in u_hist_data]

        # 1.1 Calculate Time Weight
        time_diffs = torch.tensor([q_time - t for t in ts_list], device=device, dtype=torch.float32)
        w_time = torch.exp(-lambda_time * time_diffs)
        if w_time.sum() > 0:
            w_time = w_time / w_time.sum()

        # 1.2 Prepare Historical Vectors
        hist_p_emb_sem = all_semantic_embeddings[torch.tensor(p_ids, device=device)]
        hist_p_emb_str = all_structural_embeddings[torch.tensor(p_ids, device=device)]

        # Semantic Fusion: Partner Vector + Relationship Vector
        if use_relation_sem and all_relation_embeddings is not None:
            hist_r_emb = all_relation_embeddings[torch.tensor(r_ids, device=device)]
            hist_context_sem = hist_p_emb_sem + hist_r_emb
        else:
            hist_context_sem = hist_p_emb_sem

        # 1.3 Calculate Weighted Similarity
        # Semantic Similarity: Candidate vs (Partner + Relation)
        sim_sem_matrix = util.cos_sim(cand_emb_sem, hist_context_sem)  # [num_cand, num_hist]
        # Structural Similarity: Candidate vs. Partner (Structure typically without relational semantics)
        sim_str_matrix = util.cos_sim(cand_emb_str, hist_p_emb_str)  # [num_cand, num_hist]

        sim_total_matrix = alpha * sim_str_matrix + (1 - alpha) * sim_sem_matrix
        score_src_vec = torch.mv(sim_total_matrix, w_time)

    # -------------------------------------------------------------------------
    # Part 2: Destination-Centric Modeling (Dst -> Src)
    # The 'historical partners (aggregated)' of candidate node v should be similar to query node u
    # -------------------------------------------------------------------------
    score_dst_vec = torch.zeros(len(candidate_list), device=device)

    if use_dst_modeling:

        u_sem = all_semantic_embeddings[q_head_id].unsqueeze(0)  # [1, dim]
        u_str = all_structural_embeddings[q_head_id].unsqueeze(0)  # [1, dim]

        # To avoid extremely time-consuming nested loops, we compute the 'historical prototype vector' for each candidate v

        for idx, v_node in enumerate(candidate_list):
            # Retrieve the history of v
            v_hist = node_history.get(v_node, [])
            # Time filtering
            v_valid_hist = [x for x in v_hist if x[2] < q_time]

            if not v_valid_hist:
                # If v has no history, the Dst score is 0 (or remains at default)
                continue

            v_p_ids = [x[0] for x in v_valid_hist]
            v_ts_list = [x[2] for x in v_valid_hist]

            # The historical time weight of v
            v_w = torch.exp(
                -lambda_time * torch.tensor([q_time - t for t in v_ts_list], device=device, dtype=torch.float32))
            if v_w.sum() > 0:
                v_w = v_w / v_w.sum()

            # Historical partner vectors of aggregation v
            v_p_sem_all = all_semantic_embeddings[torch.tensor(v_p_ids, device=device)]
            v_p_str_all = all_structural_embeddings[torch.tensor(v_p_ids, device=device)]

            # The weighted average yields the 'historical prototype of v
            v_agg_sem = (v_p_sem_all * v_w.unsqueeze(1)).sum(dim=0)  # [dim]
            v_agg_str = (v_p_str_all * v_w.unsqueeze(1)).sum(dim=0)  # [dim]

            # Calculate the similarity between the historical prototypes of u and v
            sim_v_sem = torch.nn.functional.cosine_similarity(u_sem, v_agg_sem.unsqueeze(0))
            sim_v_str = torch.nn.functional.cosine_similarity(u_str, v_agg_str.unsqueeze(0))

            score_dst_vec[idx] = alpha * sim_v_str + (1 - alpha) * sim_v_sem

    # -------------------------------------------------------------------------
    # Part 3: Self-Similarity (Feature Matching)
    # Query node u and candidate v are structurally similar (homogeneity)
    # -------------------------------------------------------------------------
    self_sim_sem = util.cos_sim(all_semantic_embeddings[q_head_id].unsqueeze(0), cand_emb_sem).squeeze(0)
    self_sim_str = util.cos_sim(all_structural_embeddings[q_head_id].unsqueeze(0), cand_emb_str).squeeze(0)
    score_self_vec = alpha * self_sim_str + (1 - alpha) * self_sim_sem

    # -------------------------------------------------------------------------
    # Part 4: Final Fusion
    # -------------------------------------------------------------------------
    # Interaction Consistency Score (Average of Src and Dst)
    if use_dst_modeling:
        interaction_score = (score_src_vec + score_dst_vec) / 2.0
    else:
        interaction_score = score_src_vec

    # Final score = beta * interaction score + (1 - beta) * intrinsic feature score
    final_score_vec = beta * interaction_score + (1 - beta) * score_self_vec

    return {node_id: score.item() for node_id, score in zip(candidate_list, final_score_vec)}

