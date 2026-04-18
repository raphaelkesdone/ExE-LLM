# -*- coding: utf-8 -*-
import os
import argparse
from typing import List, Set, Dict, Tuple
import random
import itertools
from collections import defaultdict
import math

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.metrics import average_precision_score, roc_auc_score
from sentence_transformers import util


from utils import RealtimePlotter, FewShotManager
from core import get_query, load_data_for_evaluation, get_active_i_set, get_structural_nodes, \
    get_semantically_similar_nodes, get_or_compute_entity_embeddings, calculate_candidate_scores, get_or_compute_relation_embeddings, RandomProjectionModule


# =====================================================================================
# 3. 第三部分：样本定义与划分 & LLM 预测 (整合了所有自适应修改)
# =====================================================================================

def get_adaptive_hyperparameters(
        args: argparse.Namespace,
        q_head: int,
        q_time: int,
        node_history: defaultdict,
        initial_history: List,
        all_semantic_embeddings: torch.Tensor,
        global_stats: Dict
) -> Dict:
    """
    Dynamically calculate the three-way recall k-value and scoring weight based on the characteristics of the current query.
    """
    adaptive_params = {}
    q_head_degree = len(node_history.get(q_head, []))
    log_degree = math.log(q_head_degree + 1)

    # --- 1. Adaptive adjustment of k_struc ---
    if args.adaptive_k_struc:
        log_avg_degree = global_stats.get('log_avg_degree', math.log(1))
        scaling_factor = 1.0 + args.k_struc_deg_factor * (log_degree - log_avg_degree)
        k_struc_adaptive = int(args.k_struc * scaling_factor)
        adaptive_params['k_struc'] = max(10, min(args.k_struc * 2, k_struc_adaptive))
    else:
        adaptive_params['k_struc'] = args.k_struc

    # --- 2. Adaptive adjustment of k_time ---
    if args.adaptive_k_time:
        base_k = args.k_time

        recent_events = [e for e in initial_history if e[3] < q_time]
        if len(recent_events) > base_k:
            k_th_timestamp = sorted([e[3] for e in recent_events], reverse=True)[base_k - 1]
            delta_t_k = q_time - k_th_timestamp

            avg_delta_t = global_stats.get('avg_delta_t_k', 1)

            scaling_factor = 1.0 - args.k_time_factor * math.tanh((delta_t_k - avg_delta_t) / (avg_delta_t + 1e-6))
            k_time_adaptive = int(base_k * scaling_factor)
            adaptive_params['k_time'] = max(10, min(args.k_time * 2, k_time_adaptive))
        else:
            adaptive_params['k_time'] = args.k_time
    else:
        adaptive_params['k_time'] = args.k_time

    # --- 3. Adaptive Adjustment of k_sem ---
    if args.adaptive_k_sem:
        pool_size = args.k_sem * 2
        query_embedding = all_semantic_embeddings[q_head]
        cos_scores = util.cos_sim(query_embedding, all_semantic_embeddings)[0]
        top_results = torch.topk(cos_scores, k=pool_size)
        top_scores_std = torch.std(top_results.values).item()

        avg_std_sem = global_stats.get('avg_std_sem', 0.1)

        scaling_factor = 1.0 - args.k_sem_factor * math.tanh((top_scores_std - avg_std_sem) / (avg_std_sem + 1e-6))
        k_sem_adaptive = int(args.k_sem * scaling_factor)
        adaptive_params['k_sem'] = max(10, min(args.k_sem * 2, k_sem_adaptive))
    else:
        adaptive_params['k_sem'] = args.k_sem

    # --- 4. Adaptive adjustment of alpha and beta ---
    if args.adaptive_alpha_beta:
        q_head_hist_count = len(node_history.get(q_head, []))
        beta_offset = args.beta_range * math.tanh(
            (q_head_hist_count - global_stats.get('avg_hist_count', 10)) / args.beta_maturity_factor)
        beta_adaptive = args.beta + beta_offset
        adaptive_params['beta'] = max(0.05, min(0.95, beta_adaptive))

        log_avg_degree = global_stats.get('log_avg_degree', math.log(1))
        alpha_offset = args.alpha_range * math.tanh((log_degree - log_avg_degree) / args.alpha_deg_factor)
        alpha_adaptive = args.alpha + alpha_offset
        adaptive_params['alpha'] = max(0.05, min(0.95, alpha_adaptive))
    else:
        adaptive_params['alpha'] = args.alpha
        adaptive_params['beta'] = args.beta

    return adaptive_params


def partition_samples_adaptive(
        scores: Dict[int, float],
        p: float,
        q: float,
        p_std_factor: float,
        p_min_count: int
) -> Tuple[List[int], List[int], List[int]]:
    """
    Adaptive Sample Partitioning: First ensure the base size, then refine using statistical data, with a bottom-line guarantee.

    """
    if not scores:
        return [], [], []

    sorted_nodes = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    num_nodes = len(sorted_nodes)

    p_base_idx = int(num_nodes * p)
    q_idx = int(num_nodes * (1 - q))
    negative_nodes = [node_id for node_id, score in sorted_nodes[q_idx:]]

    initial_positive_pool = sorted_nodes[:p_base_idx]

    if num_nodes > 1 and p_std_factor > 0:
        score_values = np.array(list(scores.values()))
        mean_score = np.mean(score_values)
        std_score = np.std(score_values)
        quality_threshold = mean_score + p_std_factor * std_score
        purified_positive_nodes = [node_id for node_id, score in initial_positive_pool if score > quality_threshold]
    else:
        purified_positive_nodes = [node_id for node_id, score in initial_positive_pool]

    if len(purified_positive_nodes) < p_min_count and initial_positive_pool:
        final_future_positive_nodes = [node_id for node_id, score in initial_positive_pool[:p_min_count]]
    else:
        final_future_positive_nodes = purified_positive_nodes

    final_positive_set = set(final_future_positive_nodes)
    negative_set = set(negative_nodes)
    ambiguous_nodes = [node_id for node_id, score in sorted_nodes if
                       node_id not in final_positive_set and node_id not in negative_set]

    return final_future_positive_nodes, negative_nodes, ambiguous_nodes


def partition_samples(
        scores: Dict[int, float],
        p: float,
        q: float
) -> Tuple[List[int], List[int], List[int]]:
    if not scores:
        return [], [], []
    sorted_nodes = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    num_nodes = len(sorted_nodes)
    p_idx = int(num_nodes * p)
    q_idx = int(num_nodes * (1 - q))
    future_positive_nodes = [node_id for node_id, score in sorted_nodes[:p_idx]]
    negative_nodes = [node_id for node_id, score in sorted_nodes[q_idx:]]
    ambiguous_nodes = [node_id for node_id, score in sorted_nodes[p_idx:q_idx]]
    return future_positive_nodes, negative_nodes, ambiguous_nodes


def get_last_interaction_info_optimized(
        node_id: int,
        q_time: int,
        node_history: defaultdict[int, list],
        relations_map: Dict[int, str],
        cache: Dict
) -> Tuple[str, int, int]:
    if node_id in cache:
        return cache[node_id]
    last_rel_id, last_ts = -1, -1
    if node_id in node_history:
        for partner_id, rel_id, timestamp in reversed(node_history[node_id]):
            if timestamp < q_time:
                last_rel_id = rel_id
                last_ts = timestamp
                break
    if last_ts == -1:
        cache[node_id] = ("<NO_HISTORY>", -1, -1)
        return "<NO_HISTORY>", -1, -1
    rel_text = relations_map.get(last_rel_id, f"Relation_{last_rel_id}")
    cache[node_id] = (rel_text, last_ts, last_rel_id)
    return rel_text, last_ts, last_rel_id


def verify_and_create_sample_quadruples_optimized(
        u_id: int,
        q_time: int,
        future_positive_nodes: List[int],
        ambiguous_nodes: List[int],
        negative_nodes: List[int],
        u_true_history_set: set,
        node_history: defaultdict[int, list],
        relations_map: Dict[int, str]
) -> Tuple[List[Tuple], List[Tuple], List[Tuple]]:
    final_future_pos_samples, final_neg_samples, final_ambiguous_samples = [], [], []
    interaction_cache = {}
    for v_node in future_positive_nodes:
        r_text, t, r_id = get_last_interaction_info_optimized(v_node, q_time, node_history, relations_map,
                                                              interaction_cache)
        if t != -1 and (r_id, v_node, t) not in u_true_history_set:
            final_future_pos_samples.append((u_id, r_text, v_node, t))
    for v_node in negative_nodes:
        r_text, t, r_id = get_last_interaction_info_optimized(v_node, q_time, node_history, relations_map,
                                                              interaction_cache)
        if t != -1:
            final_neg_samples.append((u_id, r_text, v_node, t))
    for v_node in ambiguous_nodes:
        r_text, t, r_id = get_last_interaction_info_optimized(v_node, q_time, node_history, relations_map,
                                                              interaction_cache)
        if t != -1:
            final_ambiguous_samples.append((u_id, r_text, v_node, t))
    return final_future_pos_samples, final_neg_samples, final_ambiguous_samples


def get_node_recent_history_quads(
        node_id: int,
        q_time: int,
        node_history: dict,
        relations_map: dict,
        num_samples: int
) -> List:
    """
    Retrieve the most recent num_samples interaction records (Golden History) for the specified node prior to q_time.
    """
    history_quads = []

    full_hist = node_history.get(node_id, [])


    valid_hist = []
    for partner, r_id, ts in reversed(full_hist):
        if ts < q_time:
            valid_hist.append((partner, r_id, ts))
        if len(valid_hist) >= num_samples:
            break

    valid_hist.reverse()

    for partner, r_id, ts in valid_hist:
        r_text = relations_map.get(r_id, f"Rel_{r_id}")

        history_quads.append((node_id, r_text, partner, ts))

    return history_quads


def build_few_shot_prompt(
        u_id: int,
        u_time: int,
        golden_pos_quads: List,
        future_pos_quads: List,
        neg_quads: List,
        ambiguous_quads: List,

        candidate_golden_quads: List = None,
        skip_instruction: bool = False
) -> str:
    """Construct complete prompts for few-shot learning of LLMs."""
    prompt = ""

    # Part A: Golden Positive
    prompt += "### Golden Positive Examples (Confirmed Past Interactions)\n"
    prompt += "These links have definitely happened:\n"
    for u, r, v, t in golden_pos_quads:
        prompt += f"({u}, {r}, {v}, {t})\n"

    # Part B: Future Positive
    prompt += "\n### Potential Future Links (High-Confidence Candidates)\n"
    prompt += "Based on analysis, these links are highly likely to happen in the future:\n"
    for u, r, v, t in future_pos_quads:
        prompt += f"({u}, might interact with, {v}, {u_time})\n"

    # Part C: Ambiguous
    prompt += "\n### Ambiguous or Neutral Links (Uncertain Candidates)\n"
    prompt += "Based on analysis, the likelihood of these links happening is uncertain:\n"
    for u, r, v, t in ambiguous_quads:
        prompt += f"({u}, might interact with, {v}, {u_time})\n"

    # Part D: Negative
    prompt += "\n### Unlikely Links (Low-Confidence Candidates)\n"
    prompt += "Based on analysis, these links are very unlikely to happen:\n"
    for u, r, v, t in neg_quads:
        prompt += f"({u}, interact with, {v}, {u_time})\n"

    # Part E: Candidate Node Golden Samples ---
    if candidate_golden_quads and len(candidate_golden_quads) > 0:
        prompt += "\n### Candidate Node's History (Context for the Target Candidate)\n"
        prompt += "The candidate node being queried has the following confirmed past interactions:\n"
        for u, r, v, t in candidate_golden_quads:
            prompt += f"({u}, {r}, {v}, {t})\n"

    if not skip_instruction:
        prompt += "\n---\n"
        prompt += "Now, based on all the examples above, analyze the examples and answer the following question. The correct answer could be either A or B. You must only output the letter of the correct option (A or B).\n"

    return prompt


def predict_with_llm(
        prompt_template: str,
        u_id: int,
        v_true: int,
        v_neg: int,
        tokenizer,
        model
) -> Tuple[str, Dict[str, float]]:
    """Link prediction in the form of multiple-choice questions using LLMs"""
    question = f"Question: Which node is more likely to link with node {u_id}?\n  A: {v_true}\n  B: {v_neg}\nAnswer: "

    full_prompt = prompt_template + question


    inputs = tokenizer(full_prompt, return_tensors="pt").to(model.device)
    prompt_length = inputs['attention_mask'].sum(dim=1)

    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
        logits = outputs.logits[0, -1, :]

    # Obtain the token ID of 'A' and 'B
    token_id_A = tokenizer.convert_tokens_to_ids('A')
    token_id_B = tokenizer.convert_tokens_to_ids('B')

    # Obtain the logits corresponding to the ID
    logit_A = logits[token_id_A]
    logit_B = logits[token_id_B]

    # Calculate probabilities using softmax
    probs = torch.nn.functional.softmax(torch.tensor([logit_A, logit_B]), dim=0)
    prob_A = probs[0].item()
    prob_B = probs[1].item()

    prediction = 'A' if prob_A > prob_B else 'B'
    probabilities = {'A': prob_A, 'B': prob_B}

    return prediction, probabilities


# =====================================================================================
# 主评估流程
# =====================================================================================

def evaluate_link_prediction_optimized(args, train_list, val_list, full_test_flow, eval_event_set,
                                       all_semantic_embeddings, all_relation_embeddings, relations_map, node_num):
    """
    An integrated adaptive logic incorporating three-way recall, scoring weights, and sample partitioning.
    """
    PROMPT_PREAMBLE = ""
    PROMPT_PREAMBLE += "You are a link prediction expert in a dynamic graph. Based on the examples of past interactions, determine which of the two new nodes is more likely to connect with the query node.\n\n"
    PROMPT_PREAMBLE += "In the following quadruple `(u, r, v, t)` examples, `u` is the source node ID, `r` is the text describing the link type, `v` is the destination node ID, and `t` is the timestamp of the interaction.\n\n"

    print("\n--- 5. Begin link prediction evaluation on the test set ---")

    # =======================================================================
    # Phase 0: Global Information Precomputation
    # =======================================================================
    print("   - Phase 0: Precompute Global Statistics...")
    initial_history = train_list + val_list
    initial_history.sort(key=lambda x: x[3])

    node_history_for_stats = defaultdict(list)
    for u, r, i, ts, _, _ in initial_history:
        node_history_for_stats[u].append(i)
        node_history_for_stats[i].append(u)

    degrees = [len(neighbors) for neighbors in node_history_for_stats.values()]
    log_degrees = [math.log(d + 1) for d in degrees if d > 0]
    hist_counts = [len(neighbors) for neighbors in node_history_for_stats.values()]

    sample_size = 1000
    delta_t_samples = []
    timestamps_history = sorted([e[3] for e in initial_history])
    if args.adaptive_k_time:
        for _ in tqdm(range(sample_size), desc="   - Sampling calculation of avg_delta_t"):
            rand_idx = random.randint(len(timestamps_history) // 2, len(timestamps_history) - 1)
            q_time_sample = timestamps_history[rand_idx]
            events_before = [ts for ts in timestamps_history if ts < q_time_sample]
            if len(events_before) > args.k_time:
                k_th_ts = sorted(events_before, reverse=True)[args.k_time - 1]
                delta_t_samples.append(q_time_sample - k_th_ts)

    std_sem_samples = []
    if args.adaptive_k_sem:
        node_indices = list(range(node_num))
        for _ in tqdm(range(sample_size), desc="   - Sampling calculation of avg_std_sem"):
            rand_node_idx = random.choice(node_indices)
            pool_size = args.k_sem * 2
            query_emb = all_semantic_embeddings[rand_node_idx]
            cos_scores = util.cos_sim(query_emb, all_semantic_embeddings)[0]
            top_results = torch.topk(cos_scores, k=pool_size)
            std_sem_samples.append(torch.std(top_results.values).item())

    global_stats = {
        'log_avg_degree': np.mean(log_degrees) if log_degrees else math.log(1),
        'avg_hist_count': np.mean(hist_counts) if hist_counts else 1,
        'avg_delta_t_k': np.mean(delta_t_samples) if delta_t_samples else 1,
        'avg_std_sem': np.mean(std_sem_samples) if std_sem_samples else 0.1,
    }
    print(
        f"   - Global Statistics: avg_log_degree={global_stats['log_avg_degree']:.2f}, avg_hist={global_stats['avg_hist_count']:.2f}, avg_delta_t={global_stats['avg_delta_t_k']:.2f}, avg_std_sem={global_stats['avg_std_sem']:.3f}")

    # =======================================================================
    # Phase 1: Initialize dynamic data structures and models
    # =======================================================================
    print("   - Phase 1: Initialize Dynamic Module (RPModule, Adjacency List, Node History)...")
    initial_history = train_list + val_list
    initial_history.sort(key=lambda x: x[3])

    # 1a. Initialize RPModule
    rp_module = RandomProjectionModule(
        node_num=node_num, edge_num=len(initial_history), dim_factor=args.rp_dim_factor,
        num_layer=args.rp_num_layer, time_decay_weight=args.rp_time_decay_weight,
        device=args.device, beginning_time=initial_history[0][3], enforce_dim=-1
    ).to(args.device)
    batch_size = 200
    for i in tqdm(range(0, len(initial_history), batch_size), desc="   - Initialize RPModule"):
        batch = initial_history[i:i + batch_size]
        rp_module.update(np.array([e[0] for e in batch]), np.array([e[2] for e in batch]),
                         np.array([e[3] for e in batch]))

    # 1b. Initialize adjacency list
    adj = defaultdict(set)
    for u, r, i, ts, _, _ in tqdm(initial_history, desc="   - Initialize adjacency list"):
        adj[u].add(i);
        adj[i].add(u)

    # 1c. Initialize Node Interaction History
    node_history = defaultdict(list)
    for u, r, i, ts, _, _ in tqdm(initial_history, desc="   - 1c. Initialize Node Interaction History"):
        node_history[u].append((i, r, ts))
        node_history[i].append((u, r, ts))

    # 1d. Initialize the LLM
    tokenizer = AutoTokenizer.from_pretrained(args.llm_model_path, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(args.llm_model_path, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()

    plotter = None
    if args.enable_plotting:
        plotter = RealtimePlotter(
            task_name='Link Prediction',
            save_path='link_prediction_metrics.pdf',
            metrics=['ROC AUC', 'AP']
        )

    few_shot_manager = None
    if args.enable_dynamic_few_shot:
        few_shot_manager = FewShotManager(max_examples=args.num_fs)

    print("   - All modules have been initialized.")

    # =======================================================================
    # Phase 2: Process test events in chronological order and perform incremental updates
    # =======================================================================
    print("   - Phase 2: Evaluation and Incremental Updates Based on Timestamps...")
    all_calibrated_scores, all_labels = [], []
    all_node_ids = list(range(node_num))
    total_test_events = len(full_test_flow)
    processed_events_count = 0

    test_events_grouped_by_time = itertools.groupby(full_test_flow, key=lambda x: x[3])

    for timestamp, events_at_this_time_iter in tqdm(test_events_grouped_by_time, desc="  Evaluate the test set (by timestamp)"):
        events_at_this_time = list(events_at_this_time_iter)
        current_structural_embeddings = rp_module.get_all_projections().detach()

        for test_event in events_at_this_time:
            if tuple(test_event) in eval_event_set:
                processed_events_count += 1
                q_head, q_rel, q_tail_true, q_time = get_query(test_event)

                # --- Retrieve all adaptive hyperparameters ---
                adaptive_params = get_adaptive_hyperparameters(
                    args, q_head, q_time, node_history, initial_history, all_semantic_embeddings, global_stats
                )
                if processed_events_count % args.print_interval == 0:
                    print(f"\n   [Debug] Event {processed_events_count}: q_head={q_head}, "
                          f"k_time={adaptive_params['k_time']}, k_struc={adaptive_params['k_struc']}, k_sem={adaptive_params['k_sem']}, "
                          f"alpha={adaptive_params['alpha']:.3f}, beta={adaptive_params['beta']:.3f}")

                # --- Three-way recall ---
                time_recalled_ids = {node_id for node_id, _ in
                                     get_active_i_set(q_time, adaptive_params['k_time'], initial_history)}
                struc_recalled_ids = {node_id for node_id, _ in
                                      get_structural_nodes(q_head, adaptive_params['k_struc'], adj)}
                sem_recalled_ids = {node_id for node_id, _ in
                                    get_semantically_similar_nodes(q_head, adaptive_params['k_sem'],
                                                                   all_semantic_embeddings)}
                candidate_set_C = time_recalled_ids.union(struc_recalled_ids, sem_recalled_ids)

                # Ensure that the total number of recalled nodes is not too small
                if len(candidate_set_C) < args.min_recall_num:
                    time_recalled_ids_fb = {node_id for node_id, _ in
                                            get_active_i_set(q_time, args.k_time, initial_history)}
                    struc_recalled_ids_fb = {node_id for node_id, _ in get_structural_nodes(q_head, args.k_struc, adj)}
                    sem_recalled_ids_fb = {node_id for node_id, _ in
                                           get_semantically_similar_nodes(q_head, args.k_sem, all_semantic_embeddings)}
                    candidate_set_C.update(time_recalled_ids_fb)
                    candidate_set_C.update(struc_recalled_ids_fb)
                    candidate_set_C.update(sem_recalled_ids_fb)

                if not candidate_set_C: continue

                # --- Scoring (using adaptive alpha, beta) ---
                final_scores = calculate_candidate_scores(
                    q_head_id=q_head,
                    q_time=q_time,
                    candidate_set=candidate_set_C,
                    node_history=node_history,
                    all_semantic_embeddings=all_semantic_embeddings,
                    all_structural_embeddings=current_structural_embeddings,
                    all_relation_embeddings=all_relation_embeddings,
                    lambda_time=args.lambda_time,
                    alpha=adaptive_params['alpha'],
                    beta=adaptive_params['beta'],
                    use_relation_sem=args.use_relation_sem,
                    use_dst_modeling=args.use_dst_modeling
                )

                # --- Constructing Prompts (Using Adaptive Sample Partitioning) ---
                if args.adaptive_pq:
                    future_pos_nodes, negative_nodes, ambiguous_nodes = partition_samples_adaptive(
                        final_scores, args.p, args.q, args.p_std_factor, args.p_min_count
                    )
                else:
                    future_pos_nodes, negative_nodes, ambiguous_nodes = partition_samples(final_scores, args.p, args.q)

                # --- Negative Sampling Strategy ---
                q_tail_neg = None
                fallback_sampling = False

                if args.neg_sampling_strategy == 'recall_pool':
                    # For negative sampling, reconstruct an independent recall pool using the default k value

                    # Perform three-way recall using the default k value (args.k_*)
                    time_recalled_ids_neg = {node_id for node_id, _ in get_active_i_set(q_time, 55, initial_history)}
                    struc_recalled_ids_neg = {node_id for node_id, _ in get_structural_nodes(q_head, 55, adj)}
                    sem_recalled_ids_neg = {node_id for node_id, _ in
                                            get_semantically_similar_nodes(q_head, 55, all_semantic_embeddings)}

                    # 2. Merge into a recall pool specifically dedicated to negative sampling
                    neg_sampling_recall_pool = time_recalled_ids_neg.union(struc_recalled_ids_neg, sem_recalled_ids_neg)

                    # 3. Negative sampling from this newly generated, non-adaptive pool
                    potential_negatives = list(neg_sampling_recall_pool - {q_head, q_tail_true})

                    if potential_negatives:
                        q_tail_neg = random.choice(potential_negatives)
                    else:
                        # If the new pool is empty or contains only invalid nodes, revert to global sampling.
                        fallback_sampling = True

                if args.neg_sampling_strategy == 'hard_positive':
                    # Sampling from future positive samples, and they cannot be historical partners or future real partners
                    # 1. Retrieve all partners who have interacted in history
                    historical_partners = {partner for partner, r_id, t in node_history.get(q_head, []) if t < q_time}
                    # 2. Retrieve all real partners that will interact in the future (t' > q_time)
                    future_partners = {event[2] for event in full_test_flow if event[0] == q_head and event[3] > q_time}

                    # 3. Merge the two types of nodes that need to be excluded, namely historical and future
                    nodes_to_exclude = historical_partners.union(future_partners)

                    # 4. Filter out all nodes to be excluded and the correct answer of the current query from the 'Future Positive Sample' pool
                    potential_negatives = [
                        node for node in future_pos_nodes
                        if node != q_tail_true and node not in nodes_to_exclude
                    ]
                    if potential_negatives:
                        q_tail_neg = random.choice(potential_negatives)
                    else:
                        # If there are no candidates after filtering, enable fallback sampling
                        fallback_sampling = True

                elif args.neg_sampling_strategy == 'ambiguous':
                    # Sampling from ambiguous samples
                    potential_negatives = [node for node in ambiguous_nodes if node != q_tail_true]
                    if potential_negatives:
                        q_tail_neg = random.choice(potential_negatives)
                    else:
                        fallback_sampling = True

                elif args.neg_sampling_strategy == 'negative':
                    # Sampling from negative samples
                    potential_negatives = [node for node in negative_nodes if node != q_tail_true]
                    if potential_negatives:
                        q_tail_neg = random.choice(potential_negatives)
                    else:
                        fallback_sampling = True

                # Strategy 1 (global) or any alternative strategy
                if args.neg_sampling_strategy == 'global' or fallback_sampling:
                    q_tail_neg = random.choice(all_node_ids)
                    while q_tail_neg == q_tail_true or q_tail_neg == q_head:
                        q_tail_neg = random.choice(all_node_ids)


                # ---Ensure that negative samples do not appear in the positive evidence of the Prompt ---

                prompt_future_pos_nodes = [node for node in future_pos_nodes if node != q_tail_neg]
                prompt_ambiguous_nodes = [node for node in ambiguous_nodes if node != q_tail_neg]


                # 1. To prepare the historical set for verification of u
                u_history_for_verification = set()
                if q_head in node_history:
                    for partner, r_id, t in node_history[q_head]:
                        if t < q_time:
                            u_history_for_verification.add((r_id, partner, t))

                # 2. Fill the quad list
                future_pos_quads, neg_quads, ambiguous_quads = verify_and_create_sample_quadruples_optimized(
                    q_head, q_time, prompt_future_pos_nodes, prompt_ambiguous_nodes, negative_nodes,
                    u_history_for_verification, node_history, relations_map
                )

                # 3. Obtain positive gold samples
                recent_u_history = node_history.get(q_head, [])[-args.num_golden_samples:]

                golden_pos_quads = []
                for partner, r_id, t in recent_u_history:
                    if t < q_time:
                        r_text = relations_map.get(r_id, f"Rel_{r_id}")
                        golden_pos_quads.append((q_head, r_text, partner, t))

                # 4. Construct the final prompt
                # Before constructing the Prompt, obtain few-shot context first.
                few_shot_context = ""
                if few_shot_manager:
                    few_shot_context = few_shot_manager.get_few_shot_context()

                base_prompt_template = build_few_shot_prompt(
                    q_head, q_time, golden_pos_quads, future_pos_quads, neg_quads[:20], ambiguous_quads
                )

                current_prompt_template = few_shot_context + PROMPT_PREAMBLE + base_prompt_template


                # --- Prediction and Position Calibration ---
                prediction1, probabilities1 = predict_with_llm(current_prompt_template, q_head, q_tail_true, q_tail_neg,
                                                               tokenizer, model)
                prediction2, probabilities2 = predict_with_llm(current_prompt_template, q_head, q_tail_neg, q_tail_true,
                                                               tokenizer, model)

                calibrated_score_for_true_node = (probabilities1['A'] + probabilities2['B']) / 2.0
                calibrated_score_for_neg_node = (probabilities1['B'] + probabilities2['A']) / 2.0

                # Judge whether the prediction is incorrect and generate new few-shot samples
                if few_shot_manager and few_shot_manager.can_add_more() and probabilities1['A'] >= probabilities1['B']:
                    few_shot_manager.generate_and_add_example(
                        prompt_preamble=PROMPT_PREAMBLE,
                        failed_prompt_template=base_prompt_template,
                        q_head=q_head,
                        v_true=q_tail_true,
                        v_neg=q_tail_neg,
                        model=model,
                        tokenizer=tokenizer,
                        device=args.device
                    )

                all_calibrated_scores.extend([calibrated_score_for_true_node, calibrated_score_for_neg_node])
                all_labels.extend([1, 0])

                # --- Print intermediate results ---
                if processed_events_count % args.print_interval == 0 and len(all_labels) > 1:
                    current_auc = roc_auc_score(all_labels, all_calibrated_scores)
                    current_ap = average_precision_score(all_labels, all_calibrated_scores)
                    print(
                        f"\n--- Intermediate indicator (event {processed_events_count}/{total_test_events}) --- ROC AUC: {current_auc:.4f}, AP: {current_ap:.4f}")

                    # Invoke the drawing module
                    if plotter:
                        plotter.update_and_plot(
                            event_count=processed_events_count,
                            current_metrics={'ROC AUC': current_auc, 'AP': current_ap}
                        )

        # 2b. Update Phase: Update the state using the just-processed event
        rp_module.update(np.array([e[0] for e in events_at_this_time]), np.array([e[2] for e in events_at_this_time]),
                         np.array([e[3] for e in events_at_this_time]))
        for u, r, i, ts, _, _ in events_at_this_time:
            adj[u].add(i)
            adj[i].add(u)
            node_history[u].append((i, r, ts))
            node_history[i].append((u, r, ts))
        initial_history.extend(events_at_this_time)

    # 4. Calculate and print the final indicators
    final_auc = roc_auc_score(all_labels, all_calibrated_scores)
    final_ap = average_precision_score(all_labels, all_calibrated_scores)
    if plotter and len(all_labels) > 1:
        plotter.update_and_plot(
            event_count=processed_events_count,
            current_metrics={'ROC AUC': final_auc, 'AP': final_ap}
        )
    print(f"\n--- Final Test Metrics ---\nROC AUC: {final_auc:.4f}, AP: {final_ap:.4f}")

    return final_auc, final_ap


def main():
    parser = argparse.ArgumentParser(description="Dynamic Graph Link Prediction")

    # --- Experimental Setup Parameters ---
    parser.add_argument(
        '--setting',
        type=str,
        default='transductive',
        choices=['transductive', 'inductive'],
        help="Experimental setup: 'transductive' (default) or 'inductive'."
    )

    # Data and Path Parameters
    parser.add_argument('--dataset_name', type=str, default='ICEWS1819', help='Dataset Name')
    parser.add_argument('--base_data_dir', type=str, default='/path/to/your/Datasets',
                        help='Base directory for dataset storage')
    parser.add_argument('--local_model_path', type=str, default='/path/to/your/local/semantic/model/path',
                        help='Local Semantic Model Path')
    parser.add_argument('--llm_model_path', type=str, default='/path/to/your/local/LLM/model/path',
                        help='Local LLM Model Path')

    # Recall baseline parameters
    parser.add_argument('--k_time', type=int, default=55, help='Temporal Dimension Recall Count')
    parser.add_argument('--k_struc', type=int, default=55, help='Structural Dimension Recall Count')
    parser.add_argument('--k_sem', type=int, default=55, help='Semantic Dimension Recall Count')

    # Structural Vector Model (RP) Parameters
    parser.add_argument('--rp_dim_factor', type=int, default=10, help='Structural Vector Dimension Factor')
    parser.add_argument('--rp_num_layer', type=int, default=3, help='Maximum Jump Steps for Structural Vector Walk')
    parser.add_argument('--rp_time_decay_weight', type=float, default=1e-7, help='Temporal Decay Weight of Structural Vectors')

    # Scoring Benchmark Hyperparameters
    parser.add_argument('--lambda_time', type=float, default=0.01, help='Time decay rate of historical partner weights')
    parser.add_argument('--alpha', type=float, default=0.5, help='Weighted coefficient of structural/semantic similarity')
    parser.add_argument('--beta', type=float, default=0.5, help='Weighted coefficient of historical/self-similarity score')

    # Sample Division and Prompt Parameter
    # parser.add_argument('--p', type=float, default=0.15, help='Proportion of positive samples in the future')
    # parser.add_argument('--q', type=float, default=0.50, help='Negative sample ratio')
    parser.add_argument('--num_golden_samples', type=int, default=100, help='The optimal number of golden positive samples for prompts')

    # Other parameters
    parser.add_argument('--print_interval', type=int, default=50, help='How often to print intermediate metrics per test event')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Run device (cuda or cpu)')
    parser.add_argument('--enable_plotting', action='store_true',
                        help='Enable real-time plotting of performance metrics.')
    parser.add_argument('--seed_value', type=int, default=42, help='Random seed value')
    parser.add_argument('--num_fs', type=int, default=3, help='Number of few-shot examples')

    # --- Negative Sampling Strategy Parameter ---
    parser.add_argument(
        '--neg_sampling_strategy',
        type=str,
        default='global',
        choices=['global', 'hard_positive', 'ambiguous', 'negative', 'recall_pool'],
        help="""Negative Sampling Strategies:
            global': Global random negative sampling (original strategy);
            hard_positive': Sampling from future positive samples (and non-historical partners);
            ambiguous': Sampling from ambiguous samples;
            negative': Sampling from partitioned negative samples.
            recall_pool': Random sampling from the complete recall pool C.
            """
    )

    # ---Control switches and meta-parameters for adaptive hyperparameters ---

    parser.add_argument('--adaptive_k_struc', action='store_true', help='Enable adaptive adjustment of k_struc')
    parser.add_argument('--adaptive_k_time', action='store_true', help='Enable adaptive adjustment of k_time')
    parser.add_argument('--adaptive_k_sem', action='store_true', help='Enable adaptive adjustment of k_sem')
    parser.add_argument('--adaptive_alpha_beta', action='store_true', help='Enable adaptive adjustment of alpha and beta')

    parser.add_argument('--enable_dynamic_few_shot', action='store_true',
                        help='Enable dynamic few-shot example generation for link prediction.')
    parser.add_argument('--use_relation_sem', action='store_true', help='Whether to integrate relational semantics')
    parser.add_argument('--use_dst_modeling', action='store_true', help='Whether to enable Dst endpoint reverse modeling')

    # k-adaptive meta-parameter
    parser.add_argument('--k_struc_deg_factor', type=float, default=0.2, help='factor for scaling according to log degree')
    parser.add_argument('--k_time_factor', type=float, default=0.5, help='Scaling factor based on time interval')
    parser.add_argument('--k_sem_factor', type=float, default=0.5, help='Scaling factor based on the standard deviation of similarity')
    parser.add_argument('--min_recall_num', type=int, default=120, help='Ensure the bottom line of minimum total recall')

    # alpha/beta adaptive meta-parameter
    parser.add_argument('--alpha_range', type=float, default=0.15, help='The maximum range of alpha fluctuation (baseline value ± this range)')
    parser.add_argument('--alpha_deg_factor', type=float, default=1.0, help='alpha smoothing factor adjusted according to log')
    parser.add_argument('--beta_range', type=float, default=0.2, help='The maximum range of beta float (baseline value ± this range)')
    parser.add_argument('--beta_maturity_factor', type=float, default=20.0,
                        help='Smoothing factor (denominator) adjusted based on historical interaction count')

    parser.add_argument('--p_min_count', type=int, default=8, help='Guarantee the minimum number of future positive samples')

    args = parser.parse_args()

    # ---Set the random seed before all operations begin ---
    seed_value = args.seed_value
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)

    # --- Main Process ---
    print(f"--- 1. Loading and processing data (Mode: {args.setting}) ---")
    entities, relations, train_list, val_list, test_list_trans, test_list_ind, node_num = load_data_for_evaluation(
        args.dataset_name, args.base_data_dir, val_ratio=0.15, test_ratio=0.15
    )

    relations_map = {rel_id: rel_text for rel_id, rel_text in relations}

    print("\n--- 2. Preparing node semantic vectors... ---")
    embedding_file_path = os.path.join(args.base_data_dir, args.dataset_name,
                                       f"{args.dataset_name}_entity_embeddings.pt")
    all_semantic_embeddings = get_or_compute_entity_embeddings(
        entities=entities, model_path=args.local_model_path, file_path=embedding_file_path, device=args.device
    )
    rel_emb_path = os.path.join(args.base_data_dir, args.dataset_name, f"{args.dataset_name}_relation_embeddings.pt")
    all_relation_embeddings = get_or_compute_relation_embeddings(
        relations=relations,
        model_path=args.local_model_path,
        file_path=rel_emb_path,
        device=args.device
    )

    if args.setting == 'transductive':
        test_list_for_eval = test_list_trans
        full_test_flow = test_list_trans
    else:  # inductive
        test_list_for_eval = test_list_ind
        full_test_flow = test_list_trans


    eval_event_set = {tuple(event) for event in test_list_for_eval}

    evaluate_link_prediction_optimized(
        args, train_list, val_list, full_test_flow, eval_event_set,
        all_semantic_embeddings, all_relation_embeddings, relations_map, node_num
    )


if __name__ == '__main__':
    main()