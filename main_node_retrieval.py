# -*- coding: utf-8 -*-
"""
Dynamic Graph Node Retrieval Task Evaluation Script
"""

import os
import argparse
import random
import itertools
from collections import defaultdict
import math
import threading
import queue
import time

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import util

# 导入所有必要的辅助函数
from core.recall import get_query, load_data_for_evaluation, get_active_i_set, get_structural_nodes, \
    get_semantically_similar_nodes, get_or_compute_entity_embeddings
from core.scoring import calculate_candidate_scores, RandomProjectionModule, get_or_compute_relation_embeddings
# 注意：这里导入了 partition_samples_adaptive 以保持逻辑完整
from main_link_prediction import (
    get_adaptive_hyperparameters,
    partition_samples,
    partition_samples_adaptive,
    build_few_shot_prompt,
    verify_and_create_sample_quadruples_optimized,
    get_node_recent_history_quads
)
from utils.realtime_plotter import RealtimePlotter


# =====================================================================================
# 0. Node Activation Time and Structural Similarity
# =====================================================================================

def get_last_activation_time(node_id, q_time, node_history):
    """
    Retrieve the previous activation time of the node before the query time (last interaction timestamp).

    Parameters:
        node_id: Node ID
        q_time: Query timestamp
        node_history: Node history dictionary, formatted as node_id: [(partner, rel_id, timestamp), ...]

    Return:
        float or None: Timestamp of the last activation; return None if there is no historical interaction
    """
    history = node_history.get(node_id, [])
    if not history:
        return None

    valid_interactions = [t for _, _, t in history if t < q_time]

    if not valid_interactions:
        return None

    return max(valid_interactions)


def calculate_structural_similarity(q_head, candidate_node, current_structural_embeddings):
    """
    Calculate the structural similarity between two nodes (cosine similarity).

    Parameters:
        q_head: Query Node ID
        candidate_node: Candidate Node ID
        current_structural_embeddings: Structural Vector Tensor [node_num, embedding_dim]

    Return:
        float: Structural Similarity Score
    """
    try:

        q_head_emb = current_structural_embeddings[q_head]
        candidate_emb = current_structural_embeddings[candidate_node]

        similarity = util.cos_sim(q_head_emb.unsqueeze(0), candidate_emb.unsqueeze(0)).item()

        return round(similarity, 4)
    except (IndexError, RuntimeError) as e:
        print(f"Warning: Error calculating structural similarity between {q_head} and {candidate_node}: {e}")
        return 0.0


def build_part_g_text(q_head, candidate_node, q_time, node_history, current_structural_embeddings):
    """
    Construct Part G text: containing node activation time and structural similarity information.

    Parameters:
        q_head: Query Node ID
        candidate_node: Candidate Node ID
        q_time: Query timestamp
        node_history: Node History Dictionary
        current_structural_embeddings: Structural Vector Tensor

    Return:
        str: Formatted Part G text
    """
    q_head_last_time = get_last_activation_time(q_head, q_time, node_history)
    candidate_last_time = get_last_activation_time(candidate_node, q_time, node_history)


    structural_sim = calculate_structural_similarity(q_head, candidate_node, current_structural_embeddings)


    part_g_text = ""

    if q_head_last_time is not None:
        part_g_text += f"4. Last Activation Time: Node {q_head}'s last interaction occurred at timestamp {q_head_last_time}.\n"
    else:
        part_g_text += f"4. Last Activation Time: Node {q_head} has no previous activity.\n"

    if candidate_last_time is not None:
        part_g_text += f"   Candidate {candidate_node}'s last interaction occurred at timestamp {candidate_last_time}.\n"
    else:
        part_g_text += f"   Candidate {candidate_node} has no previous activity.\n"

    part_g_text += f"5. Structural Similarity Score: The structural similarity between Node {q_head} and Candidate {candidate_node} is {structural_sim:.4f}.\n"

    return part_g_text


# =====================================================================================
# 1. Pointwise Inference Work Function
# =====================================================================================

def _pointwise_inference_worker(
        model,
        device: str,
        sub_batch_prompts: list,
        tokenizer,
        yes_token_id: int,
        no_token_id: int,
        results_queue: queue.Queue,
        gpu_index: int
):

    try:

        inputs = tokenizer(
            sub_batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)

            last_token_logits = outputs.logits[:, -1, :]


        yes_logits = last_token_logits[:, yes_token_id]
        no_logits = last_token_logits[:, no_token_id]

        stacked_logits = torch.stack([yes_logits, no_logits], dim=1)  # [batch, 2]
        probs = torch.nn.functional.softmax(stacked_logits, dim=1)


        yes_probs_cpu = probs[:, 0].cpu()

        results_queue.put((gpu_index, yes_probs_cpu))

    except Exception as e:
        print(f"Error in thread for GPU {gpu_index} ({device}): {e}")
        import traceback
        traceback.print_exc()
        results_queue.put((gpu_index, None))


# =====================================================================================
# 2. Pointwise Scoring Main Control Function
# =====================================================================================

def batch_score_candidates_pointwise_multigpu(
        all_full_prompts: list,
        retrieval_pool: list,
        tokenizer,
        models: list,  # Model List [model_gpu0, model_gpu1, ...]
        per_gpu_batch_size: int
) -> list:


    all_prompts = all_full_prompts

    yes_token_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_token_id = tokenizer.encode("No", add_special_tokens=False)[0]


    num_gpus = len(models)
    total_batch_size = per_gpu_batch_size * num_gpus

    all_scores_ordered = []

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"


    desc = f"    - Multi-GPU Scoring ({num_gpus} GPUs, Total BS={total_batch_size})"
    for i in tqdm(range(0, len(all_prompts), total_batch_size), desc=desc, leave=False):
        current_prompts_chunk = all_prompts[i: i + total_batch_size]

        threads = []
        results_queue = queue.Queue()
        batch_gpu_results = [None] * num_gpus

        for j in range(num_gpus):
            start = j * per_gpu_batch_size
            end = start + per_gpu_batch_size
            sub_prompts = current_prompts_chunk[start:end]

            if not sub_prompts:
                break

            model = models[j]
            device = model.device

            t = threading.Thread(
                target=_pointwise_inference_worker,
                args=(model, device, sub_prompts, tokenizer, yes_token_id, no_token_id, results_queue, j)
            )
            t.start()
            threads.append(t)

        for t in threads:
            t.join()


        while not results_queue.empty():
            gpu_idx, probs = results_queue.get()
            if probs is not None:
                batch_gpu_results[gpu_idx] = probs

        for probs in batch_gpu_results:
            if probs is not None:

                all_scores_ordered.extend(probs.tolist())

    candidate_scores = []
    for idx, node_id in enumerate(retrieval_pool):
        if idx < len(all_scores_ordered):
            score = all_scores_ordered[idx]
            candidate_scores.append({'node_id': node_id, 'score': score})

    return candidate_scores


# =====================================================================================
# 3. Evaluate the main process
# =====================================================================================

def evaluate_retrieval_task(args, train_list, val_list, full_test_flow, eval_event_set, all_semantic_embeddings,
                            all_relation_embeddings, relations_map, node_num):
    print(f"\n--- 5. Start Node Retrieval Evaluation [Sampling Strategy: {args.neg_sampling_strategy}] ---")

    first_prompt_debug_saved = False

    PROMPT_PREAMBLE = ""
    PROMPT_PREAMBLE += "You are a link prediction expert in a dynamic graph. Based on the examples of past interactions, determine which of the two new nodes is more likely to connect with the query node.\n\n"
    PROMPT_PREAMBLE += "In the following quadruple `(u, r, v, t)` examples, `u` is the source node ID, `r` is the text describing the link type, `v` is the destination node ID, and `t` is the timestamp of the interaction.\n\n"

    # =======================================================================
    # Phase 0: Global Information Precomputation
    # =======================================================================
    print("   - Phase 0: Global Information Precomputation...")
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
    print("   - Phase 1: Initialize dynamic data structures and models...")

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

    adj = defaultdict(set);
    node_history = defaultdict(list)
    for u, r, i, ts, _, _ in tqdm(initial_history, desc="   - Initialize adjacency list and Node Interaction History"):
        adj[u].add(i)
        adj[i].add(u)
        node_history[u].append((i, r, ts));
        node_history[i].append((u, r, ts))

    # =======================================================================
    # Phase 2: Multi-GPU Model Loading (Manual Data Parallelism Core)
    # =======================================================================
    print("\n   - Phase 2: Load copies of the LLM model (Manual Data Parallelism)...")
    tokenizer = AutoTokenizer.from_pretrained(args.llm_model_path, use_fast=False)

    num_gpus = torch.cuda.device_count()
    models = []

    if args.device == 'cuda' and num_gpus > 0:
        print(f"   - Detected {num_gpus} GPUs. Loading model copies on each card....")
        for i in range(num_gpus):
            device_name = f'cuda:{i}'
            print(f"     > Loading model to {device_name} ...")
            try:

                model = AutoModelForCausalLM.from_pretrained(
                    args.llm_model_path,
                    torch_dtype=torch.bfloat16,
                    device_map=None
                ).to(device_name)
                model.eval()
                models.append(model)
            except RuntimeError as e:
                print(f"     ! Loading failed (possibly due to insufficient memory): {e}")
                break
        print(f"   - Successfully loaded {len(models)} model copies.")
    else:
        print("   - No GPU detected or CPU forced. Loading a single model.")
        model = AutoModelForCausalLM.from_pretrained(args.llm_model_path, torch_dtype=torch.bfloat16).to(args.device)
        model.eval()
        models.append(model)

    if len(models) == 0:
        raise RuntimeError("No model was successfully loaded!")

    # =======================================================================
    # Phase 3: Logging and Plotting
    # =======================================================================
    plotter = None
    if args.enable_plotting:
        metrics_to_plot = ['MRR'] + [f'Hits@{k}' for k in args.k_values]
        plotter = RealtimePlotter(task_name='Node Retrieval', save_path='node_retrieval_metrics.pdf',
                                  metrics=metrics_to_plot)

    log_f = None
    if args.log_file:
        try:
            os.makedirs(os.path.dirname(args.log_file), exist_ok=True)
            log_f = open(args.log_file, 'w', encoding='utf-8')
            print(f"   - Logs will be written to: {args.log_file}")

            log_f.write(f"Experiment Settings:\n")
            log_f.write(
                f"Adaptive: {args.adaptive_alpha_beta}, Use Rel Sem: {args.use_relation_sem}, Use DST: {args.use_dst_modeling}\n")
            log_f.write("-" * 50 + "\n")
        except Exception as e:
            print(f"   - Warning: Unable to create log file {e}")

    # =======================================================================
    # Phase 4: Evaluation of the Main Loop
    # =======================================================================
    mrr_sum = 0.0
    hits_at_k = {k: 0 for k in args.k_values}
    processed_events_count = 0
    all_node_ids = list(range(node_num))

    test_events_grouped_by_time = itertools.groupby(full_test_flow, key=lambda x: x[3])

    for timestamp, events_at_this_time_iter in tqdm(test_events_grouped_by_time, desc="  Evaluation of Node Retrieval Tasks (by Timestamp)"):
        events_at_this_time = list(events_at_this_time_iter)
        current_structural_embeddings = rp_module.get_all_projections().detach()

        for test_event in events_at_this_time:
            if tuple(test_event) in eval_event_set:
                processed_events_count += 1
                q_head, q_rel, q_tail_true, q_time = get_query(test_event)


                adaptive_params = get_adaptive_hyperparameters(
                    args, q_head, q_time, node_history, initial_history, all_semantic_embeddings, global_stats
                )

                if processed_events_count % args.print_interval == 0:
                    print(f"\n   [Debug] Event {processed_events_count}: q_head={q_head}, "
                          f"k_time={adaptive_params['k_time']}, k_struc={adaptive_params['k_struc']}, k_sem={adaptive_params['k_sem']}, "
                          f"alpha={adaptive_params['alpha']:.3f}, beta={adaptive_params['beta']:.3f}")

                time_recalled_ids = {node_id for node_id, _ in
                                     get_active_i_set(q_time, adaptive_params['k_time'], initial_history)}
                struc_recalled_ids = {node_id for node_id, _ in
                                      get_structural_nodes(q_head, adaptive_params['k_struc'], adj)}
                sem_recalled_ids = {node_id for node_id, _ in
                                    get_semantically_similar_nodes(q_head, adaptive_params['k_sem'],
                                                                   all_semantic_embeddings)}
                candidate_set_C = time_recalled_ids.union(struc_recalled_ids, sem_recalled_ids)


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


                if args.adaptive_pq:
                    future_pos_nodes, negative_nodes, ambiguous_nodes = partition_samples_adaptive(
                        final_scores, args.p, args.q, args.p_std_factor, args.p_min_count
                    )
                else:
                    future_pos_nodes, negative_nodes, ambiguous_nodes = partition_samples(final_scores, args.p, args.q)

                negative_samples = set()
                nodes_to_exclude_base = {q_head, q_tail_true}

                sampling_pool_source = []
                if args.neg_sampling_strategy == 'hard_positive':
                    historical_partners = {p for p, _, _ in node_history.get(q_head, []) if _ < q_time}
                    future_partners = {e[2] for e in full_test_flow if e[0] == q_head and e[3] > q_time}
                    nodes_to_exclude = nodes_to_exclude_base.union(historical_partners, future_partners)
                    sampling_pool_source = [n for n in future_pos_nodes if n not in nodes_to_exclude]
                elif args.neg_sampling_strategy == 'ambiguous':
                    sampling_pool_source = [n for n in ambiguous_nodes if n not in nodes_to_exclude_base]
                elif args.neg_sampling_strategy == 'negative':
                    sampling_pool_source = [n for n in negative_nodes if n not in nodes_to_exclude_base]
                elif args.neg_sampling_strategy == 'recall_pool':
                    sampling_pool_source = [n for n in candidate_set_C if n not in nodes_to_exclude_base]


                if sampling_pool_source:
                    num_to_sample = min(args.num_neg, len(sampling_pool_source))
                    negative_samples.update(random.sample(sampling_pool_source, num_to_sample))

                while len(negative_samples) < args.num_neg:
                    neg_sample = random.choice(all_node_ids)
                    if neg_sample not in nodes_to_exclude_base and neg_sample not in negative_samples:
                        negative_samples.add(neg_sample)

                retrieval_pool = [q_tail_true] + list(negative_samples)
                random.shuffle(retrieval_pool)

                u_history_for_verification = {(r_id, partner, t) for partner, r_id, t in node_history.get(q_head, []) if
                                              t < q_time}
                future_pos_quads, neg_quads, ambiguous_quads = verify_and_create_sample_quadruples_optimized(
                    q_head, q_time, future_pos_nodes, ambiguous_nodes, negative_nodes,
                    u_history_for_verification, node_history, relations_map
                )
                recent_u_history = node_history.get(q_head, [])[-args.num_golden_samples:]
                golden_pos_quads = [(q_head, relations_map.get(r_id, f"Rel_{r_id}"), partner, t) for partner, r_id, t in
                                    recent_u_history if t < q_time]

                base_prompt_template = build_few_shot_prompt(
                    q_head, q_time, golden_pos_quads, future_pos_quads, neg_quads[:20], ambiguous_quads,
                    candidate_golden_quads=None,
                    skip_instruction=True
                )

                instruction_suffix = "\n---\nNow, based on all the examples above, analyze the examples and answer the following question.\n"


                q_rel_text = relations_map.get(q_rel, f"Rel_{q_rel}")

                all_full_prompts = []
                for candidate_node in retrieval_pool:

                    cand_history = get_node_recent_history_quads(
                        candidate_node, q_time, node_history, relations_map, args.num_golden_samples
                    )

                    part_e_text = ""

                    u_neighbors_set = {p for p, _, t in node_history.get(q_head, []) if t < q_time}
                    v_history_filtered = [x for x in node_history.get(candidate_node, []) if
                                          x[2] < q_time]
                    v_neighbors_set = {p for p, _, _ in v_history_filtered}

                    common_neighbors_count = len(u_neighbors_set.intersection(v_neighbors_set))

                    interaction_count = sum(1 for p, _, _ in v_history_filtered if p == q_head)

                    sem_score = util.cos_sim(all_semantic_embeddings[q_head],
                                             all_semantic_embeddings[candidate_node]).item()

                    part_f_text = "\n### Additional Context\n"
                    part_f_text += f"1. Common Neighbors Count: The number of common neighbors between Node {q_head} and Candidate {candidate_node} is {common_neighbors_count}.\n"
                    part_f_text += f"2. Historical Interaction Frequency: Node {q_head} and Candidate {candidate_node} have interacted {interaction_count} times in the past.\n"
                    part_f_text += f"3. Semantic Similarity Score: The semantic similarity score between Node {q_head} and Candidate {candidate_node} is {sem_score:.4f}.\n"

                    full_context = PROMPT_PREAMBLE + base_prompt_template + part_e_text + part_f_text + instruction_suffix

                    question = (
                        f"Question: Based on the history, will node {q_head} interact with ({q_rel_text}) node {candidate_node} at timestamp {q_time}?\n"
                        "Answer Yes or No.\n"
                        "Answer: "
                    )
                    all_full_prompts.append(full_context + question)


                if not first_prompt_debug_saved and len(all_full_prompts) > 0:
                    try:

                        log_dir = os.path.dirname(args.log_file) if args.log_file else "."
                        if not log_dir: log_dir = "."
                        os.makedirs(log_dir, exist_ok=True)
                        debug_prompt_path = os.path.join(log_dir, "first_prompt_samples_1.txt")

                        with open(debug_prompt_path, "w", encoding="utf-8") as f_debug:
                            f_debug.write("=" * 20 + " PROMPT DEBUG SAMPLES (First 5) " + "=" * 20 + "\n\n")

                            num_to_print = min(5, len(all_full_prompts))
                            for i in range(num_to_print):
                                f_debug.write(f"--- Prompt #{i + 1} ---\n")
                                f_debug.write(all_full_prompts[i])
                                f_debug.write("\n\n" + "-" * 50 + "\n\n")

                        print(f"\n   [Debug Info] The first {num_to_print} complete Prompts have been saved to: {debug_prompt_path}")
                        first_prompt_debug_saved = True
                    except Exception as e:
                        print(f"\n   [Warning] Unable to save debug Prompt file: {e}")

                candidate_scores = batch_score_candidates_pointwise_multigpu(
                    all_full_prompts=all_full_prompts,
                    retrieval_pool=retrieval_pool,
                    tokenizer=tokenizer,
                    models=models,
                    per_gpu_batch_size=args.per_gpu_batch_size
                )

                sorted_candidates = sorted(candidate_scores, key=lambda x: x['score'], reverse=True)

                rank = 101
                try:
                    rank = [c['node_id'] for c in sorted_candidates].index(q_tail_true) + 1
                except ValueError:
                    rank = 101

                mrr_sum += 1.0 / rank
                for k in args.k_values:
                    if rank <= k: hits_at_k[k] += 1

                if processed_events_count % args.print_interval == 0:
                    current_mrr = mrr_sum / processed_events_count
                    current_hits_str = ", ".join(
                        [f"H@{k}: {hits_at_k[k] / processed_events_count:.4f}" for k in args.k_values])

                    log_line_1 = f"\n--- Intermediate indicator (event) {processed_events_count}/{len(full_test_flow)}) ---"
                    log_line_2 = f"  MRR: {current_mrr:.4f}, {current_hits_str}"

                    print(log_line_1)
                    print(log_line_2)

                    if log_f:
                        log_f.write(log_line_1 + "\n")
                        log_f.write(log_line_2 + "\n")
                        log_f.flush()
                    if plotter:
                        metrics_for_plot = {f'Hits@{k}': hits_at_k[k] / processed_events_count for k in args.k_values}
                        metrics_for_plot['MRR'] = current_mrr
                        plotter.update_and_plot(processed_events_count, metrics_for_plot)

        rp_module.update(np.array([e[0] for e in events_at_this_time]), np.array([e[2] for e in events_at_this_time]),
                         np.array([e[3] for e in events_at_this_time]))
        for u, r, i, ts, _, _ in events_at_this_time:
            adj[u].add(i);
            adj[i].add(u)
            node_history[u].append((i, r, ts));
            node_history[i].append((u, r, ts))
        initial_history.extend(events_at_this_time)

    final_mrr = mrr_sum / processed_events_count
    final_hits_str = "\n".join([f"  Hits@{k}: {hits_at_k[k] / processed_events_count:.4f}" for k in args.k_values])

    log_line_1 = f"\n--- Final Retrieval Task Metrics ---"
    log_line_2 = f"  MRR: {final_mrr:.4f}"
    log_line_3 = final_hits_str

    print(log_line_1)
    print(log_line_2)
    print(log_line_3)

    if log_f:
        log_f.write(log_line_1 + "\n")
        log_f.write(log_line_2 + "\n")
        log_f.write(log_line_3 + "\n")
        log_f.close()


# =====================================================================================
# 4. 入口参数配置
# =====================================================================================

def main():
    parser = argparse.ArgumentParser(description="Dynamic Graph Node Retrieval Task Evaluation Script")

    # Experimental Setup
    parser.add_argument('--setting', type=str, default='transductive', choices=['transductive', 'inductive'],
                        help="Experimental Setup")
    parser.add_argument('--log_file', type=str,
                        default="/path/to/log/file/path",
                        help="Log file path")

    # Data path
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
    parser.add_argument('--rp_time_decay_weight', type=float, default=1e-7,
                        help='Temporal Decay Weight of Structural Vectors')

    # Scoring Benchmark Hyperparameters
    parser.add_argument('--lambda_time', type=float, default=0.01, help='Time decay rate of historical partner weights')
    parser.add_argument('--alpha', type=float, default=0.5,
                        help='Weighted coefficient of structural/semantic similarity')
    parser.add_argument('--beta', type=float, default=0.5,
                        help='Weighted coefficient of historical/self-similarity score')

    parser.add_argument('--use_relation_sem', action='store_true')
    parser.add_argument('--use_dst_modeling', action='store_true')


    parser.add_argument('--p', type=float, default=0.15)
    parser.add_argument('--q', type=float, default=0.50)
    parser.add_argument('--num_golden_samples', type=int, default=100)
    parser.add_argument('--num_neg', type=int, default=99)
    parser.add_argument('--neg_sampling_strategy', type=str, default='global',
                        choices=['global', 'hard_positive', 'ambiguous', 'negative', 'recall_pool'])


    parser.add_argument('--adaptive_k_struc', action='store_true')
    parser.add_argument('--adaptive_k_time', action='store_true')
    parser.add_argument('--adaptive_k_sem', action='store_true')
    parser.add_argument('--adaptive_alpha_beta', action='store_true')
    parser.add_argument('--adaptive_pq', action='store_true')

    parser.add_argument('--k_struc_deg_factor', type=float, default=0.2)
    parser.add_argument('--k_time_factor', type=float, default=0.5)
    parser.add_argument('--k_sem_factor', type=float, default=0.5)
    parser.add_argument('--min_recall_num', type=int, default=120)
    parser.add_argument('--alpha_range', type=float, default=0.15)
    parser.add_argument('--alpha_deg_factor', type=float, default=1.0)
    parser.add_argument('--beta_range', type=float, default=0.2)
    parser.add_argument('--beta_maturity_factor', type=float, default=20.0)

    parser.add_argument('--print_interval', type=int, default=10, help='How often to print intermediate metrics per test event')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed_value', type=int, default=42)
    parser.add_argument('--k_values', type=int, nargs='+', default=[1, 3, 10], help='List of K values used to evaluate Hits@K')
    parser.add_argument('--enable_plotting', action='store_true', help='Enable real-time plotting')


    parser.add_argument('--per_gpu_batch_size', type=int, default=4)

    args = parser.parse_args()

    random.seed(args.seed_value)
    np.random.seed(args.seed_value)
    torch.manual_seed(args.seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed_value)

    print(f"--- Data is being loaded... ---")
    entities, relations, train_list, val_list, test_list_trans, test_list_ind, node_num = load_data_for_evaluation(
        args.dataset_name, args.base_data_dir, 0.15, 0.15
    )
    relations_map = {rel_id: rel_text for rel_id, rel_text in relations}

    print(f"--- 2. Prepare vectors... ---")
    ent_emb_path = os.path.join(args.base_data_dir, args.dataset_name, f"{args.dataset_name}_entity_embeddings.pt")
    rel_emb_path = os.path.join(args.base_data_dir, args.dataset_name, f"{args.dataset_name}_relation_embeddings.pt")

    all_sem_embs = get_or_compute_entity_embeddings(entities, args.local_model_path, ent_emb_path, args.device)

    all_rel_embs = get_or_compute_relation_embeddings(relations, args.local_model_path, rel_emb_path, args.device)

    if args.setting == 'transductive':
        full_flow = test_list_trans
        eval_set = {tuple(e) for e in test_list_trans}
    else:
        full_flow = test_list_trans
        eval_set = {tuple(e) for e in test_list_ind}

    evaluate_retrieval_task(
        args, train_list, val_list, full_flow, eval_set,
        all_sem_embs, all_rel_embs, relations_map, node_num
    )


if __name__ == '__main__':
    main()