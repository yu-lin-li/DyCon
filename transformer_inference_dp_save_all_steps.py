# -*- coding: utf-8 -*-
"""
This script runs a Hugging Face causal language model on a JSONL benchmark split,
writes one JSONL result shard per worker/GPU, and can optionally save hidden states
at every generated double-newline-like token before the model's first `</think>`
marker.
The hidden-state saving logic is designed for reasoning models whose thinking trace
is separated into steps by tokens that decode to double newlines. For Qwen-style
Byte-Pair/Byte-Level tokenizers, the token string for `\n\n` is often represented
as `ĊĊ`, and a space-prefixed variant may appear as `ĠĊĊ`. Therefore this script
searches the tokenizer vocabulary for token strings containing `ĊĊ`, rather than
assuming a single fixed token id.
"""

import os
import json
import argparse
import gc
import random
import numpy as np
import torch
import torch.multiprocessing as mp

from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm


# -----------------------------------------------------------------------------
# General utilities
# -----------------------------------------------------------------------------

def set_seeds(seed=42):
    """Set Python, NumPy, and PyTorch random seeds for reproducible sampling."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _clear_cuda():
    """
    Release cached GPU memory and run Python garbage collection.

    This function is intentionally defensive: `torch.cuda.ipc_collect()` may fail
    in some runtime environments, so the exception is ignored while the regular
    cache clearing and garbage collection still run.
    """
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass
    gc.collect()


def read_jsonl(path):
    """
    Read a JSONL file into a list of Python objects.

    Empty lines are skipped. If the file does not exist, an empty list is returned
    so callers can handle missing input paths without immediately crashing.
    """
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            out.append(json.loads(s))
    return out


def append_jsonl(path, obj):
    """
    Append one JSON object to a JSONL file and force it to disk.

    The explicit `flush()` and `os.fsync()` make each row durable. This is useful
    for long-running inference jobs because already-finished samples remain saved
    even if the process is interrupted later.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_done_indices(path):
    """
    Load previously completed sample indices from an output shard.

    Each valid JSONL row is expected to contain an `idx` field. Malformed rows are
    skipped instead of aborting the whole resume process.
    """
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if "idx" in obj:
                    done.add(int(obj["idx"]))
            except Exception:
                continue
    return done


# -----------------------------------------------------------------------------
# Token-search helpers
# -----------------------------------------------------------------------------

def _find_all_subseq_positions(seq, subseq):
    """
    Return all start indices where `subseq` appears inside `seq`.

    Overlapping matches are allowed. Both inputs are expected to be lists of token
    ids or other comparable values.
    """
    if not subseq:
        return []
    L, M = len(seq), len(subseq)
    out = []
    for s in range(0, L - M + 1):
        if seq[s:s + M] == subseq:
            out.append(s)
    return out


def build_stop_ids_contains(tok, needle: str = "ĊĊ"):
    """
    Build a set of token ids whose tokenizer string contains `needle`.

    For Qwen2/Qwen3 fast tokenizers, common double-newline encodings include:
      - "\n\n"   -> "ĊĊ"
      - " \n\n"  -> "ĠĊĊ"

    Searching by token string is more robust than hard-coding ids, because token
    ids can differ across tokenizer versions or model families.
    """
    vocab = tok.get_vocab()  # Mapping: token string -> token id.
    stop_ids = {int(i) for s, i in vocab.items() if needle in s}
    if not stop_ids:
        raise RuntimeError(f'No tokens containing "{needle}" found in tokenizer vocab.')
    return stop_ids


def first_index_in_set(seq, id_set):
    """
    Return the first index `t` such that `seq[t]` is in `id_set`.

    If no element matches, return None. The id set is normalized to integers so it
    can safely match ids coming from tensors, NumPy values, or plain Python ints.
    """
    s = set(int(x) for x in id_set)
    for t, tid in enumerate(seq):
        if int(tid) in s:
            return t
    return None


def _encode_no_special(tok, text: str):
    """
    Tokenize text without adding BOS/EOS or chat-template special tokens.

    Returning an empty list on failure keeps marker search conservative: if a
    candidate marker cannot be encoded, it is simply ignored.
    """
    try:
        ids = tok.encode(text, add_special_tokens=False)
        return [int(x) for x in ids]
    except Exception:
        return []


def _find_earliest_think_end(gen_ids_list, tokenizer):
    """
    Find the earliest generated-token position where a `</think>` marker starts.

    Several whitespace variants are tested because different templates or models
    may emit the closing marker with a preceding space or newline. The return value
    is `(think_end_gen, matched_pattern_ids)`:
      - `think_end_gen` is the start index of the earliest matched marker.
      - `matched_pattern_ids` is the token-id pattern that matched.

    If no marker is found, the function treats the entire generation as the
    thinking region and returns `(len(gen_ids_list), [])`.
    """
    patterns = [
        "</think>",
        " </think>",
        "\n</think>",
        "\n\n</think>",
    ]
    best = None
    best_pat = []
    for p in patterns:
        pat_ids = _encode_no_special(tokenizer, p)
        if not pat_ids:
            continue
        pos = _find_all_subseq_positions(gen_ids_list, pat_ids)
        if not pos:
            continue
        start = int(pos[0])
        if best is None or start < best:
            best = start
            best_pat = pat_ids
    if best is None:
        return len(gen_ids_list), []
    return best, best_pat


# -----------------------------------------------------------------------------
# Compatibility helper: save only the first double-newline hidden state
# -----------------------------------------------------------------------------

def save_double_newline_token_hs_first_only(
    model,
    tokenizer,
    full_ids_1xT: torch.Tensor,   # [1, T] tensor located on the current compute device.
    prompt_len: int,
    save_path: str,
    hs_device: str = "auto",
):
    """
    Save all-layer hidden states at the first generated double-newline-like token.

    This older helper is kept for compatibility and reference. It searches only
    the generated portion of `full_ids_1xT`, finds the first token whose tokenizer
    string contains `ĊĊ`, then runs a forward pass and stores all hidden layers at
    that single full-sequence position.

    Output format:
      {
        "pos_full": [int],
        "pattern_ids": [int],
        "hs": {layer_id: Tensor[1, H]}
      }
    """
    import os as _os

    stop_ids = build_stop_ids_contains(tokenizer, needle="ĊĊ")

    # Only inspect generated tokens; prompt tokens are excluded by `prompt_len`.
    gen_ids_list = full_ids_1xT[0, prompt_len:].detach().cpu().tolist()
    t0 = first_index_in_set(gen_ids_list, stop_ids)

    pos_full = []
    hit_id = None
    if t0 is not None:
        hit_id = int(gen_ids_list[t0])
        pos_full = [prompt_len + t0]

    hs_out = {}

    def _forward_on(device):
        """Run a full forward pass on `device` and gather the target position."""
        with torch.inference_mode():
            out = model(full_ids_1xT.to(device), output_hidden_states=True, use_cache=False, return_dict=True)
        if len(pos_full) == 0:
            return
        pos = torch.tensor(pos_full, dtype=torch.long, device=out.hidden_states[0].device)
        for lid, h in enumerate(out.hidden_states):  # Each hidden tensor has shape [1, T, H].
            hs_out[int(lid)] = h[0].index_select(0, pos).to("cpu", non_blocking=True)  # Shape: [1, H].

    # Prefer the model's original device unless CPU hidden-state extraction is requested.
    orig_device = next(model.parameters()).device
    try:
        if hs_device in ("auto", "cuda") and torch.cuda.is_available():
            _forward_on(orig_device)
        else:
            if orig_device.type != "cpu":
                model.to("cpu")
            _forward_on(torch.device("cpu"))
    except torch.cuda.OutOfMemoryError:
        if hs_device == "cuda":
            raise
        _clear_cuda()
        model.to("cpu")
        _forward_on(torch.device("cpu"))
    finally:
        # Put the model back so the caller can continue generation on the original device.
        if next(model.parameters()).device != orig_device:
            model.to(orig_device)

    _os.makedirs(_os.path.dirname(save_path), exist_ok=True)
    torch.save({"pos_full": pos_full, "pattern_ids": ([] if hit_id is None else [hit_id]), "hs": hs_out}, save_path)


# -----------------------------------------------------------------------------
# Main hidden-state helper: save all double-newline states before `</think>`
# -----------------------------------------------------------------------------

def save_double_newline_token_hs_before_think_all(
    model,
    tokenizer,
    full_ids_cpu_1xT: torch.Tensor,   # [1, T] tensor on CPU; this reduces GPU memory pressure.
    prompt_len: int,
    save_path: str,
    hs_device: str = "auto",
    block_size: int = 256,
):
    """
    Save hidden states at every generated double-newline-like token before `</think>`.

    The function treats each generated token whose tokenizer string contains `ĊĊ`
    as a step boundary. It keeps only boundaries that occur strictly before the
    first detected `</think>` marker. For every kept boundary, it saves the hidden
    state from every model layer and also records how many thinking tokens remain
    after that boundary.

    Output format:
      {
        "pos_gen": [int] * K,          # Positions in generated tokens, 0-based.
        "pos_full": [int] * K,         # Positions in the full prompt+generation sequence.
        "pattern_ids": [int] * K,      # Matched token id at each selected position.
        "think_end_gen": int,          # Start index of `</think>` in generated tokens.
        "think_end_full": int,         # `prompt_len + think_end_gen`.
        "think_pattern_ids": [int],    # Token-id pattern that matched `</think>`.
        "remain_length": [int] * K,    # Remaining thinking-token count after each boundary.
        "hs": {layer_id: Tensor[K, H]} # Hidden states for each layer.
      }

    The forward pass is chunked and uses KV cache so the script does not need to
    materialize full-sequence hidden states at once. This is important when
    `max_new_tokens` is large.
    """
    import os as _os

    stop_ids = build_stop_ids_contains(tokenizer, needle="ĊĊ")

    # Convert token ids to Python lists on CPU for simple marker search.
    full_ids_list = full_ids_cpu_1xT[0].tolist()
    gen_ids_list = full_ids_list[prompt_len:]
    gen_len = len(gen_ids_list)

    # Find the thinking-region boundary. If no marker exists, the boundary is the
    # end of the generated sequence.
    think_end_gen, think_pat_ids = _find_earliest_think_end(gen_ids_list, tokenizer)
    think_end_gen = int(min(max(think_end_gen, 0), gen_len))
    think_end_full = prompt_len + think_end_gen

    # Collect all double-newline-like tokens before the thinking region ends.
    pos_gen = []
    pos_full = []
    hit_token_ids = []
    remain_length = []
    for t, tid in enumerate(gen_ids_list):
        if t >= think_end_gen:
            break
        if int(tid) in stop_ids:
            pos_gen.append(int(t))
            pos_full.append(int(prompt_len + t))
            hit_token_ids.append(int(tid))
            # Number of thinking tokens left after this boundary token.
            remain_length.append(int(think_end_gen - (t + 1)))

    K = len(pos_full)

    # Always write a hidden-state file. Even an empty file is useful because it
    # records that the sample was processed and had no qualifying step boundary.
    hs_out = {}
    if K == 0:
        _os.makedirs(_os.path.dirname(save_path), exist_ok=True)
        torch.save(
            {
                "pos_gen": pos_gen,
                "pos_full": pos_full,
                "pattern_ids": hit_token_ids,
                "think_end_gen": think_end_gen,
                "think_end_full": think_end_full,
                "think_pattern_ids": think_pat_ids,
                "remain_length": remain_length,
                "hs": hs_out,
            },
            save_path,
        )
        return

    # Choose where to compute hidden states. In `auto` mode, reuse the model's
    # current CUDA device when available; otherwise use CPU.
    orig_device = next(model.parameters()).device
    if hs_device in ("auto", "cuda") and torch.cuda.is_available():
        compute_device = orig_device
    else:
        compute_device = torch.device("cpu")

    # Move the model only if the requested hidden-state device differs from the
    # model's current device. The original device is restored in `finally`.
    moved = False
    if next(model.parameters()).device != compute_device:
        model.to(compute_device)
        moved = True

    # `per_layer[lid]` will hold K CPU tensors of shape [H], later stacked into
    # Tensor[K, H]. Target positions are naturally sorted because they were found
    # by scanning the sequence from left to right.
    per_layer = None
    pos_full_sorted = pos_full

    try:
        with torch.inference_mode():
            T = len(full_ids_list)
            past = None
            cur = 0  # Pointer to the next target position in `pos_full_sorted`.

            # Process the sequence chunk by chunk. The KV cache preserves context,
            # while hidden states are materialized only for the current chunk.
            for start in range(0, T, max(1, int(block_size))):
                end = min(T, start + max(1, int(block_size)))
                chunk = full_ids_cpu_1xT[:, start:end].to(compute_device, non_blocking=True)

                if past is None:
                    out = model(
                        input_ids=chunk,
                        use_cache=True,
                        output_hidden_states=True,
                        return_dict=True,
                    )
                else:
                    out = model(
                        input_ids=chunk,
                        past_key_values=past,
                        use_cache=True,
                        output_hidden_states=True,
                        return_dict=True,
                    )

                past = out.past_key_values

                if per_layer is None:
                    # Hugging Face returns embeddings plus one tensor per layer.
                    # Therefore `len(hidden_states) == num_hidden_layers + 1`.
                    per_layer = [[] for _ in range(len(out.hidden_states))]

                # Gather every target position that falls inside this chunk.
                while cur < K and pos_full_sorted[cur] < end:
                    p = pos_full_sorted[cur]
                    if p >= start:
                        local = int(p - start)  # Position relative to the current chunk.
                        for lid, h in enumerate(out.hidden_states):
                            per_layer[lid].append(h[0, local].detach().to("cpu", non_blocking=True))
                    cur += 1

                # Stop as soon as all requested positions have been gathered.
                if cur >= K:
                    break

        # Convert per-layer lists into tensors. If a layer unexpectedly collected
        # zero vectors, skip that layer rather than crashing after a long run.
        if per_layer is not None:
            for lid, vecs in enumerate(per_layer):
                if len(vecs) != K:
                    if len(vecs) == 0:
                        continue
                hs_out[int(lid)] = torch.stack(vecs, dim=0)  # Shape: [K, H].

    except TypeError:
        # Some custom remote-code models may not support the exact cached forward
        # signature above. Fall back to a full forward pass and index selection.
        # This is less memory efficient but maximizes model compatibility.
        with torch.inference_mode():
            out = model(full_ids_cpu_1xT.to(compute_device), output_hidden_states=True, use_cache=False, return_dict=True)
        pos = torch.tensor(pos_full_sorted, dtype=torch.long, device=out.hidden_states[0].device)
        for lid, h in enumerate(out.hidden_states):
            hs_out[int(lid)] = h[0].index_select(0, pos).to("cpu", non_blocking=True)

    except torch.cuda.OutOfMemoryError:
        if hs_device == "cuda":
            raise
        _clear_cuda()
        model.to("cpu")
        moved = True
        compute_device = torch.device("cpu")

        # Retry the same chunked extraction on CPU. This can be slower, but it
        # allows the main JSONL inference result to survive GPU memory pressure.
        hs_out = {}
        per_layer = None
        with torch.inference_mode():
            T = len(full_ids_list)
            past = None
            cur = 0
            for start in range(0, T, max(1, int(block_size))):
                end = min(T, start + max(1, int(block_size)))
                chunk = full_ids_cpu_1xT[:, start:end].to(compute_device)

                if past is None:
                    out = model(input_ids=chunk, use_cache=True, output_hidden_states=True, return_dict=True)
                else:
                    out = model(
                        input_ids=chunk,
                        past_key_values=past,
                        use_cache=True,
                        output_hidden_states=True,
                        return_dict=True,
                    )
                past = out.past_key_values

                if per_layer is None:
                    per_layer = [[] for _ in range(len(out.hidden_states))]

                while cur < K and pos_full_sorted[cur] < end:
                    p = pos_full_sorted[cur]
                    if p >= start:
                        local = int(p - start)
                        for lid, h in enumerate(out.hidden_states):
                            per_layer[lid].append(h[0, local].detach().to("cpu"))
                    cur += 1
                if cur >= K:
                    break

        if per_layer is not None:
            for lid, vecs in enumerate(per_layer):
                if len(vecs) == K:
                    hs_out[int(lid)] = torch.stack(vecs, dim=0)

    finally:
        # Restore the model to its original device so the worker can keep using it
        # for subsequent generation calls.
        if moved and next(model.parameters()).device != orig_device:
            model.to(orig_device)

    _os.makedirs(_os.path.dirname(save_path), exist_ok=True)
    torch.save(
        {
            "pos_gen": pos_gen,
            "pos_full": pos_full,
            "pattern_ids": hit_token_ids,
            "think_end_gen": think_end_gen,
            "think_end_full": think_end_full,
            "think_pattern_ids": think_pat_ids,
            "remain_length": remain_length,
            "hs": hs_out,
        },
        save_path,
    )


# -----------------------------------------------------------------------------
# Model loading
# -----------------------------------------------------------------------------

def load_model_tokenizer(model_name_or_path, trust_remote_code, device):
    """
    Load the tokenizer and causal language model onto the requested device.

    The tokenizer is configured for left padding, which is the standard choice for
    batched causal-language-model generation. The model uses bfloat16 on CUDA and
    float32 on CPU.
    """
    tok = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        trust_remote_code=trust_remote_code,
        torch_dtype=torch.bfloat16 if (torch.cuda.is_available() and device.type == "cuda") else torch.float32,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    return model, tok


def print_double_newline_token_info_once(tok, rank: int):
    """
    Print how the current tokenizer encodes `\n\n`.

    This diagnostic helper is useful when verifying whether the tokenizer uses a
    single double-newline token or multiple tokens. It is not called by default.
    """
    try:
        pattern_ids = tok.encode("\n\n", add_special_tokens=False)
        pattern_ids = [int(x) for x in pattern_ids]
        pattern_toks = tok.convert_ids_to_tokens(pattern_ids)
        print(f"[rank {rank}] tokenizer('\\n\\n') pattern_ids = {pattern_ids}")
        print(f"[rank {rank}] tokenizer('\\n\\n') pattern_tokens = {pattern_toks}")
    except Exception as e:
        print(f"[rank {rank}] failed to print tokenizer('\\n\\n') info: {e}")


# -----------------------------------------------------------------------------
# Distributed worker
# -----------------------------------------------------------------------------

def worker(rank, world_size, args):
    """
    Run one inference worker.

    Each worker processes a deterministic shard of the dataset: sample `i` belongs
    to worker `rank` when `i % world_size == rank`. This simple modulo sharding
    avoids inter-process communication and allows every worker to append to its own
    output shard safely.
    """
    set_seeds(42 + rank)

    # Bind each spawned process to its corresponding CUDA device when available.
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
    else:
        device = torch.device("cpu")

    dataset_path = os.path.join(args.dataset_dir, args.dataset, "test.jsonl")
    data = read_jsonl(dataset_path)

    model_name = os.path.basename(os.path.normpath(args.model_name_or_path))
    out_dir = os.path.join(args.output_path, model_name, args.dataset)
    os.makedirs(out_dir, exist_ok=True)

    # Every worker writes to a separate shard, which avoids file write contention.
    shard_path = os.path.join(out_dir, f"results.shard{rank}.jsonl")
    done = load_done_indices(shard_path)

    model, tok = load_model_tokenizer(args.model_name_or_path, args.trust_remote_code, device)

    indices = [i for i in range(len(data)) if (i % world_size) == rank]
    pbar = tqdm(total=len(indices), desc=f"rank {rank}", position=rank, leave=True)

    sys_prompt = "Please reason step by step, and put your final answer within \\boxed{}."

    for i in indices:
        # Resume support: skip samples that already exist in this worker's shard.
        if i in done:
            pbar.update(1)
            continue

        q = data[i]
        q_text = q.get("problem", "")

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": q_text},
        ]

        # Build the chat-formatted prompt expected by the model tokenizer.
        # The two commented lines below are kept as optional debugging variants.
        # prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        # prompt = prompt + "<think> Okay, I have finished thinking.</think>"
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt, return_tensors="pt").to(device)

        # Generation arguments. `min_p` is conditionally added because some
        # Transformers versions or model implementations do not support it.
        gen_kwargs = dict(
            do_sample=True,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_new_tokens=args.max_new_tokens,
            return_dict_in_generate=True,
            pad_token_id=tok.eos_token_id,
        )
        if args.min_p is not None:
            gen_kwargs["min_p"] = args.min_p

        try:
            with torch.inference_mode():
                try:
                    gen = model.generate(**inputs, **gen_kwargs)
                except TypeError:
                    # Fall back when `min_p` is not accepted by this model/version.
                    if "min_p" in gen_kwargs:
                        gen_kwargs.pop("min_p", None)
                        gen = model.generate(**inputs, **gen_kwargs)
                    else:
                        raise
        except torch.cuda.OutOfMemoryError:
            _clear_cuda()
            pbar.update(1)
            continue

        full_ids_1xT = gen.sequences  # Shape: [1, T] on the generation device.
        prompt_len = int(inputs["input_ids"].shape[-1])

        # Decode only newly generated tokens, not the prompt.
        gen_ids = full_ids_1xT[0, prompt_len:].detach().cpu()
        response_text = tok.decode(gen_ids, skip_special_tokens=True)
        generate_response_length = int(gen_ids.numel())

        # Optionally save hidden states at every generated double-newline-like
        # token before the first `</think>` marker.
        if args.save_step_hs:
            hidden_path = os.path.join(out_dir, f"hidden_{i}.pt")
            try:
                # Keep token ids on CPU during extraction to reduce GPU memory use.
                full_ids_cpu_1xT = full_ids_1xT.detach().cpu()
                save_double_newline_token_hs_before_think_all(
                    model=model,
                    tokenizer=tok,
                    full_ids_cpu_1xT=full_ids_cpu_1xT,
                    prompt_len=prompt_len,
                    save_path=hidden_path,
                    hs_device=args.hs_device,
                    block_size=args.hs_block_size,
                )
                del full_ids_cpu_1xT
            except torch.cuda.OutOfMemoryError:
                _clear_cuda()
                # Hidden-state dumping is optional; still preserve the JSONL result.
                pass

        # Store the response and answer metadata. The result format is intentionally
        # simple so downstream evaluators can merge shards and compute metrics.
        out_row = {
            "idx": i,
            "question": q_text,
            "generated_responses": [response_text],
            "gold_answer": q.get("answer", ""),
            "generate_response_length": generate_response_length,
        }
        append_jsonl(shard_path, out_row)
        done.add(i)

        # Free references from this sample before moving to the next one.
        del gen, inputs, full_ids_1xT, gen_ids
        _clear_cuda()
        pbar.update(1)

    pbar.close()


# -----------------------------------------------------------------------------
# Command-line entry point
# -----------------------------------------------------------------------------

def main():
    """Parse command-line arguments and launch one or more inference workers."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name_or_path", type=str, required=True)
    ap.add_argument("--dataset_dir", type=str, required=True)
    ap.add_argument("--dataset", type=str, required=True)
    ap.add_argument("--output_path", type=str, required=True)

    ap.add_argument("--num_gpus", type=int, default=1)
    ap.add_argument("--trust_remote_code", action="store_true")

    # Sampling defaults used by the original experiment setup.
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--min_p", type=float, default=0.0)
    ap.add_argument("--max_new_tokens", type=int, default=81920)  # Alternative tested values: 32768, 16384.

    # Hidden-state dump options.
    ap.add_argument("--save_step_hs", action="store_true")
    ap.add_argument("--hs_device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--hs_block_size", type=int, default=256)

    args = ap.parse_args()

    world_size = max(1, int(args.num_gpus))
    if world_size == 1:
        worker(0, 1, args)
    else:
        mp.spawn(worker, nprocs=world_size, args=(world_size, args))


if __name__ == "__main__":
    main()
