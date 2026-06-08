# -*- coding: utf-8 -*-
"""
Evaluate generated mathematical answers and report accuracy / length statistics.

This script reads a model generation JSONL file, aligns it with the original
dataset examples, extracts final answers from model outputs, grades them against
the gold answers, and writes a separate per-sample correctness JSONL file.

The default entry point uses ``infer_2(args)``, which extends the basic
evaluation flow with:
  - pass@k and per-question avg@k statistics,
  - batch-wise accuracy variance across sampled generations,
  - wrong-id export for downstream filtering,
  - response length and thinking-token length statistics.

Only comments and docstrings were added/rewritten for readability. The runtime
logic, function signatures, command-line arguments, output fields, and metric
computations are intentionally kept unchanged.
"""
import json
from transformers import AutoTokenizer

import re
import importlib.util
import os
import argparse

import random
import time
from datetime import datetime
from tqdm import tqdm
from utils.utils import set_seed, load_jsonl, save_jsonl, construct_prompt
from utils.parser import *
from utils.data_loader import load_data
from utils.math_normalization import *
from utils.grader import *
import pickle
from math import comb
import pdb


def parse_list(arg):
    """Parse a comma-separated command-line value into a Python list."""
    return arg.split(',')


def save_completions(completions, filepath):
    """Serialize sampled completions with pickle for compatibility with older pipelines."""
    with open(filepath, 'wb') as file:
        pickle.dump(completions, file)


def _default_correctness_path(generation_path: str) -> str:
    """Build the default per-sample correctness path next to the generation file."""
    gen_dir = os.path.dirname(os.path.abspath(generation_path))
    base = os.path.basename(generation_path)
    base_noext = os.path.splitext(base)[0] if base else "generations"
    return os.path.join(gen_dir, f"{base_noext}.correctness.jsonl")


def _write_jsonl_line(fp, obj):
    """Write one JSON object as one JSONL record without forcing ASCII escaping."""
    fp.write(json.dumps(obj, ensure_ascii=False) + "\n")


def parse_args():
    """Parse evaluation arguments used to locate the model, data, and generation file."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name_or_path', type=str, default="./", help="model dir")
    parser.add_argument('--n_sampling', type=int, default=1, help="n for sampling")
    parser.add_argument("--k", type=int, default=1, help="Value of k for pass@k calculation")
    parser.add_argument("--data_dir", default="./Data", type=str)
    parser.add_argument('--data_name', type=str, default="math", help='identify how to extract answer')
    parser.add_argument("--split", default="test", type=str)
    parser.add_argument("--generation_path", default="test", type=str)

    parser.add_argument("--prompt_type", default="qwen-base", type=str)

    # Save one compact correctness record per evaluated sample.
    parser.add_argument(
        "--correctness_jsonl",
        type=str,
        default="",
        help=(
            "Save per-sample correctness records to this jsonl. "
            "If empty, will save next to generation_path with suffix .correctness.jsonl"
        ),
    )

    args = parser.parse_args()
    return args


def get_conversation_prompt_by_messages(tokenizer, messages):
    """Render chat messages with the tokenizer's official chat template."""
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    return text


def get_three_prompt(prompt_type, data_name):
    """Dynamically load the system, few-shot, and question-format prompts.

    The prompt file is expected at ``./prompts/{prompt_type}/{data_name}.py``
    and must define ``system_prompt``, ``few_shot_prompt``, and
    ``question_format``.
    """
    file_path = os.path.join(".", "prompts", prompt_type, f"{data_name}.py")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    spec = importlib.util.spec_from_file_location("dynamic_module", file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if hasattr(module, 'system_prompt'):
        system_prompt = module.system_prompt
    else:
        raise AttributeError(f"'system_prompt' not found in {file_path}")

    if hasattr(module, 'few_shot_prompt'):
        few_shot_prompt = module.few_shot_prompt
    else:
        raise AttributeError(f"'few_shot_prompt' not found in {file_path}")

    if hasattr(module, 'question_format'):
        question_format = module.question_format
    else:
        raise AttributeError(f"'question_format' not found in {file_path}")

    return system_prompt, few_shot_prompt, question_format


def read_jsonl(file_path):
    """Load a JSONL file into memory as a list of Python dictionaries."""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            json_obj = json.loads(line.strip())
            data.append(json_obj)
    return data


def infer(args):
    """Basic evaluation path for generated responses.

    This function preserves the original single-file evaluation behavior:
    it extracts answers, computes correctness, optionally computes pass@k,
    saves a per-sample correctness JSONL, and reports response length stats.
    """
    examples = load_data(args.data_name, args.split, args.data_dir)
    file_outputs = read_jsonl(args.generation_path)

    print("llm generate done")
    print(len(file_outputs))

    # Open the sidecar correctness JSONL writer for the basic evaluation path.
    corr_path = args.correctness_jsonl or _default_correctness_path(args.generation_path)
    os.makedirs(os.path.dirname(os.path.abspath(corr_path)), exist_ok=True)
    corr_f = open(corr_path, "w", encoding="utf-8")

    pass_at_k_list = []
    k = args.k

    correct_cnt = 0
    try:
        for i in tqdm(range(len(file_outputs)), "check correct..."):
            d = examples[i]
            gt_cot, gt_ans = parse_ground_truth(d, args.data_name)
            generated_responses = file_outputs[i]['generated_responses']

            # Extract normalized final answers using the dataset-specific parser, then grade them.
            generated_answers = [extract_answer(generated_response, args.data_name) for generated_response in generated_responses]
            is_correct_list = [check_is_correct(generated_answer, gt_ans) for generated_answer in generated_answers]
            is_correct = any(is_correct_list)

            if is_correct:
                correct_cnt += 1

            file_outputs[i]['generated_answers'] = generated_answers
            file_outputs[i]['gold_answer'] = gt_ans
            file_outputs[i]['is_correct'] = is_correct
            file_outputs[i]['answers_correctness'] = is_correct_list

            # Store a compact per-sample record. pass@1 uses only the first sampled response.
            qid = d.get('id', i) if isinstance(d, dict) else i
            pred1 = generated_answers[0] if generated_answers else None
            correct1 = bool(is_correct_list[0]) if is_correct_list else False
            rec = {
                "idx": i,
                "id": qid,
                "gold_answer": gt_ans,
                "pred_answer": pred1,
                "is_correct": correct1,                 # pass@1 criterion: only the first sampled response is used.
                "answers_correctness": is_correct_list,  # Keep all sampled correctness values for multi-sample evaluation.
            }
            _write_jsonl_line(corr_f, rec)

            if len(is_correct_list) > 1:
                correct_answers = sum(is_correct_list)
                n = len(generated_answers)
                if correct_answers > 0:
                    # Standard unbiased pass@k estimator for n generated samples and c correct samples.
                    if n - correct_answers < k:
                        pass_at_k = 1
                    else:
                        pass_at_k = 1 - (comb(n - correct_answers, k) / comb(n, k))
                    pass_at_k_list.append(pass_at_k)
                else:
                    pass_at_k_list.append(0)

    finally:
        corr_f.close()

    print(f"[INFO] Correctness jsonl saved to: {corr_path}")
    print(f"correct cnt / total cnt: {correct_cnt}/{len(file_outputs)}")
    print(f"Acc: {correct_cnt / len(file_outputs):.4f}")

    if pass_at_k_list:
        average_pass_at_k = sum(pass_at_k_list) / len(pass_at_k_list)
        print(f"Pass@{k}: {sum(pass_at_k_list)}/{len(pass_at_k_list)} = {average_pass_at_k:.4f}")
    else:
        print(f"Pass@1: {correct_cnt}/{len(file_outputs)} = {correct_cnt / len(file_outputs):.4f}")

    response_length = []
    token_num = []
    wait_num = []
    alt_num = []

    test_num = len(file_outputs)
    correct_num = 0
    for data in file_outputs:
        response_length.append(len(data['generated_responses'][0].split()))
        tokens_response_len = len(tokenizer(data['generated_responses'][0])['input_ids'])
        token_num.append(tokens_response_len)

    avg_response_length = sum(response_length) / test_num
    avg_token_num = sum(token_num) / test_num

    print("length:", avg_response_length)
    print('token_num:', avg_token_num)


def infer_2(args):
    """Extended evaluation path used by the script entry point.

    Compared with ``infer``, this version additionally records wrong IDs,
    computes per-generation-batch accuracy variance, and measures both full
    response length and thinking-section length before ``</think>``.
    """
    import os, json, re
    from math import comb

    # -------- Local helpers for robust response-text extraction --------
    def _extract_text_from_generated(g):
        """Extract text from common generation containers: string, dict, or nested list."""
        if isinstance(g, str):
            return g
        if isinstance(g, dict):
            for key in ("text", "content", "generated_response", "generated_text",
                        "output", "output_text", "message", "response"):
                v = g.get(key, None)
                if isinstance(v, str):
                    return v
        if isinstance(g, list) and g:
            for item in g:
                t = _extract_text_from_generated(item)
                if t:
                    return t
        return ""

    def _get_response_text(data):
        """Prefer ``generated_responses``; fall back to older nested ``outputs`` format."""
        if isinstance(data, dict) and data.get('generated_responses'):
            first_gen = data['generated_responses'][0]
            return _extract_text_from_generated(first_gen)
        if isinstance(data, dict) and data.get('outputs'):
            o0 = data['outputs'][0] if data['outputs'] else None
            if isinstance(o0, dict) and o0.get('outputs'):
                oo0 = o0['outputs'][0]
                if isinstance(oo0, dict) and isinstance(oo0.get('text'), str):
                    return oo0['text']
        return ""

    # -------- Load the reference dataset and generated model outputs --------
    examples = load_data(args.data_name, args.split, args.data_dir)
    file_outputs = read_jsonl(args.generation_path)

    print("llm generate done")
    print(len(file_outputs))

    # -------- Open a sidecar JSONL writer for per-sample correctness records --------
    corr_path = args.correctness_jsonl or _default_correctness_path(args.generation_path)
    os.makedirs(os.path.dirname(os.path.abspath(corr_path)), exist_ok=True)
    corr_f = open(corr_path, "w", encoding="utf-8")

    # -------- Compute answer correctness and pass@k-style metrics --------
    pass_at_k_list = []
    avg_at_k_list = []   # Per-question average correctness over the first k sampled generations.
    k = args.k

    correct_cnt = 0
    wrong_ids = []  # IDs of examples for which none of the sampled answers is correct.
    # Track correctness by sampling position, so we can measure variance across generation batches.
    batch_correct_counts = [0] * k   # Number of correct answers at each sample index across all questions.
    batch_total_counts = [0] * k     # Number of evaluated questions at each sample index.

    try:
        for i in tqdm(range(len(file_outputs)), "check correct..."):
            d = examples[i]
            gt_cot, gt_ans = parse_ground_truth(d, args.data_name)

            generated_responses = file_outputs[i]['generated_responses']
            generated_answers = [extract_answer(gr, args.data_name) for gr in generated_responses]
            is_correct_list = [check_is_correct(ga, gt_ans) for ga in generated_answers]
            is_correct = any(is_correct_list)

            if is_correct:
                correct_cnt += 1
            else:
                qid = d.get('id', i) if isinstance(d, dict) else i
                wrong_ids.append(qid)

            file_outputs[i]['generated_answers'] = generated_answers
            file_outputs[i]['gold_answer'] = gt_ans
            file_outputs[i]['is_correct'] = is_correct
            file_outputs[i]['answers_correctness'] = is_correct_list

            # Write a compact correctness row. pass@1 uses the first sampled generation only.
            qid = d.get('id', i) if isinstance(d, dict) else i
            pred1 = generated_answers[0] if generated_answers else None
            correct1 = bool(is_correct_list[0]) if is_correct_list else False
            rec = {
                "idx": i,
                "id": qid,
                "gold_answer": gt_ans,
                "pred_answer": pred1,
                "is_correct": correct1,                 # pass@1: only the first sampled generation is considered.
                "answers_correctness": is_correct_list,  # Preserve all sampled correctness values.
            }
            _write_jsonl_line(corr_f, rec)

            # Per-question avg@k: mean correctness over the first k available samples.
            n_samples = len(is_correct_list)
            k_eff = min(k, n_samples) if n_samples > 0 else 0
            if k_eff > 0:
                avg_k_i = sum(is_correct_list[:k_eff]) / k_eff
            else:
                avg_k_i = 0.0
            avg_at_k_list.append(avg_k_i)

            # Batch-wise aggregation: evaluate each sampling position across all questions.
            # For sample position j, add whether the j-th generation is correct.
            for j in range(k_eff):
                if is_correct_list[j]:
                    batch_correct_counts[j] += 1
                batch_total_counts[j] += 1

            if len(is_correct_list) > 1:
                correct_answers = sum(is_correct_list)
                n = len(generated_answers)
                if correct_answers > 0:
                    # Standard unbiased pass@k estimator for n generated samples and c correct samples.
                    if n - correct_answers < k:
                        pass_at_k = 1
                    else:
                        pass_at_k = 1 - (comb(n - correct_answers, k) / comb(n, k))
                    pass_at_k_list.append(pass_at_k)
                else:
                    pass_at_k_list.append(0)

    finally:
        corr_f.close()

    print(f"[INFO] Correctness jsonl saved to: {corr_path}")

    print(f"correct cnt / total cnt: {correct_cnt}/{len(file_outputs)}")
    print(f"Acc: {correct_cnt / len(file_outputs):.4f}")

    if pass_at_k_list:
        average_pass_at_k = sum(pass_at_k_list) / len(pass_at_k_list)
        print(f"Pass@{k}: {sum(pass_at_k_list)}/{len(pass_at_k_list)} = {average_pass_at_k:.4f}")
    else:
        print(f"Pass@1: {correct_cnt}/{len(file_outputs)} = {correct_cnt / len(file_outputs):.4f}")

    # Compute accuracy variance across generation batches / sampling positions.
    # For each sampling position j, compute its accuracy over all evaluated questions.
    batch_acc = []
    for j in range(k):
        if batch_total_counts[j] > 0:
            batch_acc.append(batch_correct_counts[j] / batch_total_counts[j])

    if batch_acc:
        n_b = len(batch_acc)

        mean_batch_acc = sum(batch_acc) / n_b
        var_batch_acc = sum((x - mean_batch_acc) ** 2 for x in batch_acc) / n_b  # Population variance.
        sd_batch_acc = var_batch_acc ** 0.5

        print(f"Batch acc list (k={n_b}): {batch_acc}")
        print(f"Avg accuracy over {n_b} batches: {mean_batch_acc:.4f}")
        print(f"Accuracy variance across batches: {var_batch_acc:.6f}")
        print(f"Accuracy SD across batches: {sd_batch_acc:.6f}")

    # Also report the per-question avg@k distribution for reference.
    if avg_at_k_list:
        n_q = len(avg_at_k_list)
        mean_avg_k_q = sum(avg_at_k_list) / n_q
        var_avg_k_q = sum((x - mean_avg_k_q) ** 2 for x in avg_at_k_list) / n_q
        sd_avg_k_q = var_avg_k_q ** 0.5

        print(f"[Per-question avg@{k}] mean={mean_avg_k_q:.4f}, var={var_avg_k_q:.6f}, sd={sd_avg_k_q:.6f}")
    # ------------------------------------------------

    # Save wrong example IDs to JSON without printing a long list to stdout.
    out_dir = os.path.dirname(os.path.abspath(getattr(args, "generation_path", "wrong_ids.json")))
    os.makedirs(out_dir, exist_ok=True)
    out_name = f"wrong_ids_{getattr(args, 'data_name', 'dataset')}_{getattr(args, 'split', 'split')}.json"
    out_path = os.path.join(out_dir, out_name)
    wrong_payload = {
        "data_name": getattr(args, "data_name", None),
        "split": getattr(args, "split", None),
        "count": len(wrong_ids),
        "ids": wrong_ids,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(wrong_payload, f, ensure_ascii=False, indent=2)
    print(f"[INFO] Wrong IDs saved to: {out_path} (count={len(wrong_ids)})")

    # -------- Token statistics for full responses and pre-</think> reasoning sections --------
    # Each question may have multiple sampled generations; only the first k are summarized.
    # Accumulators are organized by sampling position and therefore have length k.
    batch_word_sum = [0.0] * k           # Total whitespace-token word count per sampling position.
    batch_token_sum = [0.0] * k          # Total tokenizer-token count per sampling position.
    batch_think_token_sum = [0.0] * k    # Total token count before </think> per sampling position.
    batch_count = [0] * k                # Number of valid texts observed per sampling position.

    think_found = 0       # Number of questions where at least one sampled response contains </think>.
    fallback_full = 0     # Number of questions that fall back to full-text length because </think> is absent.

    test_num = len(file_outputs)

    for data in file_outputs:
        # Prefer the current ``generated_responses`` output schema.
        gens = None
        if isinstance(data, dict) and "generated_responses" in data:
            gens = data["generated_responses"]

        sample_has_text = False
        sample_has_think = False

        if isinstance(gens, list) and len(gens) > 0:
            n_samples = len(gens)
            k_eff = min(k, n_samples)

            for j in range(k_eff):
                text = _extract_text_from_generated(gens[j])
                if not text:
                    continue

                sample_has_text = True

                # Whitespace-based word count.
                wlen = len(text.split())
                batch_word_sum[j] += wlen

                # Tokenizer-based full-response token count.
                tlen = len(tokenizer(text)["input_ids"])
                batch_token_sum[j] += tlen

                # Use the text before </think> as the reasoning section; fall back to the full text if absent.
                lower = text.lower()
                idx = lower.find("</think>")
                if idx == -1:
                    idx = lower.find("&lt;/think&gt;")

                if idx != -1:
                    think_text = text[:idx]
                    sample_has_think = True
                else:
                    think_text = text

                t_think = len(
                    tokenizer(think_text, add_special_tokens=False)["input_ids"]
                ) if think_text else 0
                batch_think_token_sum[j] += t_think

                batch_count[j] += 1

        else:
            # Legacy-schema fallback: evaluate one text and assign it to sampling position 0.
            text = _get_response_text(data)
            if text:
                sample_has_text = True

                wlen = len(text.split())
                tlen = len(tokenizer(text)["input_ids"])

                lower = text.lower()
                idx = lower.find("</think>")
                if idx == -1:
                    idx = lower.find("&lt;/think&gt;")

                if idx != -1:
                    think_text = text[:idx]
                    sample_has_think = True
                else:
                    think_text = text

                t_think = len(
                    tokenizer(think_text, add_special_tokens=False)["input_ids"]
                ) if think_text else 0

                batch_word_sum[0] += wlen
                batch_token_sum[0] += tlen
                batch_think_token_sum[0] += t_think
                batch_count[0] += 1

        # Count whether this question has an explicit thinking block.
        if sample_has_text:
            if sample_has_think:
                think_found += 1
            else:
                fallback_full += 1

    # First average length statistics over questions for each sampling position.
    batch_mean_len = []
    batch_mean_token = []
    batch_mean_think_token = []

    for j in range(k):
        if batch_count[j] > 0:
            batch_mean_len.append(batch_word_sum[j] / batch_count[j])
            batch_mean_token.append(batch_token_sum[j] / batch_count[j])
            batch_mean_think_token.append(batch_think_token_sum[j] / batch_count[j])

    def _mean_var(xs):
        if not xs:
            return 0.0, 0.0
        m = sum(xs) / len(xs)
        v = sum((x - m) ** 2 for x in xs) / len(xs)  # Population variance.
        return m, v

    # Then summarize the per-position means across the k sampling positions.
    avg_response_length, var_response_length = _mean_var(batch_mean_len)
    avg_token_num, var_token_num = _mean_var(batch_mean_token)
    avg_think_token_num, var_think_token_num = _mean_var(batch_mean_think_token)
    print(batch_mean_token)
    print("length:", avg_response_length, "var:", var_response_length)
    print("token_num:", avg_token_num, "var:", var_token_num)
    print("sd", var_token_num**0.5)
    print("think_token_num:", avg_think_token_num, "var:", var_think_token_num)
    print(
        f"think blocks found by </think>: {think_found}/{test_num} (fallback_full={fallback_full})"
    )


if __name__ == "__main__":
    args = parse_args()
    # The tokenizer is created globally because the original evaluation functions use it directly.
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    infer_2(args)