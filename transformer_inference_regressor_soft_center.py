# -*- coding: utf-8 -*-
"""
DyCon soft-suppression inference script.

This script runs autoregressive inference with a thinking model and dynamically
uses a previously trained remaining-thinking-length regressor. At each reasoning
checkpoint, usually a double-newline token represented by tokenizer strings
containing "ĊĊ", the script extracts the current hidden state, predicts the
normalized remaining thinking length, and then uses that prediction to softly
suppress the first tokens of several reflection / verification phrases.
Main output:
  - results.shard{rank}.jsonl

Each output row contains the original question, generated response, gold answer,
response length, and a list of checkpoint records. Each checkpoint record stores
the regressor prediction and the actual suppression statistics used during
generation.
"""

import os
import json
import argparse
import gc
import random
from typing import List, Set, Tuple, Optional

import numpy as np
import torch
import torch.multiprocessing as mp
import joblib
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm


# ------------------------
# Basic utility functions
# ------------------------

def set_seeds(seed: int = 42):
    """
    Set Python, NumPy, and PyTorch random seeds.

    Each distributed worker uses a different seed offset, but within one worker
    this keeps sampling behavior as reproducible as possible.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _clear_cuda():
    """
    Release cached CUDA memory and collect Python garbage.

    This is called after each sample and after CUDA OOM events to reduce memory
    fragmentation during long autoregressive decoding runs.
    """
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass
    gc.collect()


def read_jsonl(path: str):
    """
    Read a JSONL file into a list of Python objects.

    Empty lines are ignored. If the path does not exist, an empty list is
    returned so callers can handle missing datasets gracefully.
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


def append_jsonl(path: str, obj: dict):
    """
    Append one JSON object to a JSONL file and flush it to disk immediately.

    The explicit flush and fsync make interrupted long runs easier to resume,
    because completed rows are already persisted.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_done_indices(path: str) -> Set[int]:
    """
    Load completed sample indices from an existing shard file.

    This implements simple resume behavior: if an output row with a given idx
    already exists, that sample is skipped in future runs.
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


# ------------------------
# Checkpoint token-id builder
# ------------------------

def build_stop_ids_contains(tok, needle: str = "ĊĊ") -> Set[int]:
    """
    Return token ids whose tokenizer string contains the checkpoint marker.

    In Qwen-style tokenizers, a double newline "\n\n" is commonly represented
    by token strings containing "ĊĊ". These tokens are treated as reasoning
    checkpoints, where the DyCon regressor observes the current hidden state.
    """
    vocab = tok.get_vocab()  # token string -> token id
    stop_ids = {int(i) for s, i in vocab.items() if needle in s}
    if not stop_ids:
        raise RuntimeError(f'No tokens containing "{needle}" found in tokenizer vocab.')
    return stop_ids


# ------------------------
# Model and tokenizer loading
# ------------------------

def load_model_tokenizer(model_name_or_path: str, trust_remote_code: bool, device: torch.device):
    """
    Load tokenizer and causal language model onto the target device.

    The tokenizer is configured for left padding, which is the common setting for
    decoder-only generation. If no pad token is defined, the EOS token is reused
    as the pad token.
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


# ------------------------
# DyCon regressor helpers
# ------------------------

def safe_predict_regressor(reg, x_1d: np.ndarray) -> float:
    """
    Run the sklearn/joblib regressor on one hidden-state vector.

    The trained regressor expects a 2D feature matrix, so the single vector is
    reshaped from [H] to [1, H]. The scalar prediction is returned as a float.
    """
    X = x_1d.reshape(1, -1)
    y = reg.predict(X)
    return float(np.asarray(y).reshape(-1)[0])


def maybe_clip_pred(pred: float, norm_mode: str) -> float:
    """
    Clip normalized regressor predictions to [0, 1] when appropriate.

    For log/minmax target normalization, the regressor prediction represents a
    normalized remaining-thinking-length score. The original behavior treats it
    as a [0, 1] quantity and clips out-of-range predictions.
    """
    if norm_mode in ("log", "minmax"):
        if pred < 0.0:
            return 0.0
        if pred > 1.0:
            return 1.0
    return float(pred)


# ------------------------
# Sampling helpers
# ------------------------

def _top_k_filtering(logits: torch.Tensor, top_k: int):
    """
    Keep only the top-k logits and mask the rest with -inf.

    This function mirrors the standard top-k sampling filter used before
    softmax-based token sampling.
    """
    if top_k is None or int(top_k) <= 0:
        return logits
    top_k = int(top_k)
    if top_k >= logits.shape[-1]:
        return logits
    v, _ = torch.topk(logits, top_k, dim=-1)
    kth = v[..., -1, None]
    return torch.where(logits < kth, torch.full_like(logits, -float("inf")), logits)


def _top_p_filtering(logits: torch.Tensor, top_p: float):
    """
    Apply nucleus sampling filtering.

    Tokens are sorted by probability, and tokens outside the smallest prefix
    whose cumulative probability exceeds top_p are masked.
    """
    if top_p is None:
        return logits
    top_p = float(top_p)
    if top_p >= 1.0 or top_p <= 0.0:
        return logits

    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    probs = torch.softmax(sorted_logits, dim=-1)
    cumprobs = torch.cumsum(probs, dim=-1)

    cutoff = cumprobs > top_p
    cutoff[..., 0] = False
    sorted_logits = torch.where(cutoff, torch.full_like(sorted_logits, -float("inf")), sorted_logits)

    new_logits = torch.full_like(logits, -float("inf"))
    new_logits.scatter_(dim=-1, index=sorted_idx, src=sorted_logits)
    return new_logits


def _min_p_filtering(logits: torch.Tensor, min_p: float):
    """
    Apply min-p filtering.

    A token is kept if its probability is at least min_p times the maximum token
    probability. The current argmax token is always kept to avoid empty support.
    """
    if min_p is None:
        return logits
    min_p = float(min_p)
    if min_p <= 0.0:
        return logits

    probs = torch.softmax(logits, dim=-1)
    max_prob = probs.max(dim=-1, keepdim=True).values
    keep = probs >= (min_p * max_prob)
    keep[..., probs.argmax(dim=-1, keepdim=True)] = True
    return torch.where(keep, logits, torch.full_like(logits, -float("inf")))


def sample_next_token(
    logits: torch.Tensor,
    do_sample: bool,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
) -> int:
    """
    Sample one next token from logits.

    The function supports greedy decoding when do_sample is False or temperature
    is non-positive. Otherwise it applies temperature scaling, top-k filtering,
    top-p filtering, min-p filtering, and multinomial sampling.
    """
    if not do_sample:
        return int(torch.argmax(logits, dim=-1).item())

    temp = float(temperature) if temperature is not None else 1.0
    if temp <= 0:
        return int(torch.argmax(logits, dim=-1).item())

    logits = logits / temp
    logits = _top_k_filtering(logits, top_k)
    logits = _top_p_filtering(logits, top_p)
    logits = _min_p_filtering(logits, min_p)

    probs = torch.softmax(logits, dim=-1)
    if torch.isnan(probs).any() or torch.isinf(probs).any() or float(probs.sum()) <= 0.0:
        return int(torch.argmax(logits, dim=-1).item())

    return int(torch.multinomial(probs, num_samples=1).item())


# ------------------------
# Reflection phrase suppression setup
# ------------------------

# Phrases whose first-token ids will be softly suppressed when the DyCon
# regressor predicts that little reasoning remains. The code suppresses only the
# first token of common phrase variants, not every token in the phrase.
DEFAULT_BAN_PHRASES = ("wait,verify,make sure,hold on,think again, correct, incorrect,let me check,seems right")


def _clean_phrase_list(s: str) -> List[str]:
    """
    Parse a comma-separated phrase string into non-empty phrases.
    """
    out = []
    for x in (s or "").split(","):
        t = x.strip()
        if t:
            out.append(t)
    return out


def build_ban_first_token_ids(tok, phrases_csv: str) -> Set[int]:
    """
    Convert banned phrase variants into a set of first-token ids.

    For each phrase, the function tries raw, lowercase, capitalized, and
    leading-space variants, plus several punctuation suffixes. Only the first
    token id of each tokenized variant is stored. During decoding, those token
    ids are softly penalized rather than hard-blocked.
    """
    phrases = _clean_phrase_list(phrases_csv)
    ban_ids: Set[int] = set()

    suffixes = ["", ",", ".", ":", ";"]
    for p in phrases:
        candidates = set()
        candidates.add(p)
        candidates.add(p.lower())
        candidates.add(p.capitalize())
        candidates.add(" " + p)
        candidates.add(" " + p.lower())
        candidates.add(" " + p.capitalize())

        more = set()
        for c in list(candidates):
            for suf in suffixes:
                more.add(c + suf)
        candidates |= more

        for c in candidates:
            try:
                ids = tok(c, add_special_tokens=False)["input_ids"]
                if ids:
                    ban_ids.add(int(ids[0]))
            except Exception:
                continue

    return ban_ids


# ------------------------
# Gap-based soft suppression
# ------------------------

def trimmed_mean_lastdim(x: torch.Tensor, trim_ratio: float = 0.1) -> torch.Tensor:
    """
    Compute a trimmed mean over the vocabulary dimension.

    This helper is kept as an alternative center estimator for logits. The main
    suppression function currently uses the regular mean, while median,
    trimmed mean, and winsorized mean remain as commented alternatives.

    Args:
        x: Logit tensor with shape [1, V] or [B, V].
        trim_ratio: Fraction removed from both low and high ends.

    Returns:
        Mean tensor with shape [1, 1] or [B, 1].
    """
    V = x.size(-1)
    k = int(V * trim_ratio)
    if 2 * k >= V:
        # If trimming would remove too much of the vocabulary, use the standard mean.
        return x.mean(dim=-1, keepdim=True)

    xs, _ = torch.sort(x, dim=-1)                # [1,V]
    trimmed = xs[..., k: V - k]                  # [1, V-2k]
    return trimmed.mean(dim=-1, keepdim=True)    # [1,1]


def winsorized_mean_lastdim(x: torch.Tensor, trim_ratio: float = 0.1) -> torch.Tensor:
    """
    Compute a winsorized mean over the vocabulary dimension.

    Extreme low/high logits are clipped to percentile-like boundaries before
    taking the mean. This function is available as an alternative center
    estimator but is not enabled by default.
    """
    V = x.size(-1)
    k = int(V * trim_ratio)
    if 2 * k >= V:
        return x.mean(dim=-1, keepdim=True)

    xs, _ = torch.sort(x, dim=-1)
    lo = xs[..., k:k+1]          # [1,1]
    hi = xs[..., V-k-1:V-k]      # [1,1]
    xw = x.clamp(min=lo, max=hi) # broadcast
    return xw.mean(dim=-1, keepdim=True)


def apply_gap_suppression(
    logits_1xV: torch.Tensor,
    ban_first_ids: Set[int],
    pred01: float,
    ban_beta: float = 0.3,
) -> Tuple[torch.Tensor, float, float, float]:
    """
    Apply DyCon-style soft suppression to selected reflection-token logits.

    pred01 is the regressor output after clipping. It represents normalized
    remaining thinking length: larger values mean more thinking is predicted to
    remain. The suppression gate is x = clamp(1 - pred01, 0, 1), so suppression
    becomes stronger when the model appears close to the end of its reasoning.

    Only the first-token ids of configured reflection phrases are penalized. The
    penalty depends on how far each banned-token logit is above the global logit
    center, which avoids pushing already-low logits much lower.

    ban_beta controls the gentle-distance ratio threshold. When x < ban_beta,
    suppression uses a softer sqrt gap; otherwise it uses the stronger linear
    gap. If the model is not shortening enough, decrease this ratio so the
    stronger linear region starts earlier. If accuracy drops, increase this
    ratio so more cases stay in the gentle sqrt region. This can also be viewed
    in reverse as a knob that promotes more thinking on harder questions.

    Returns:
        updated logits, suppression gate x, mean penalty, max penalty.
    """
    if not ban_first_ids:
        return logits_1xV, 0.0, 0.0, 0.0

    # Convert normalized remaining-length prediction into a suppression gate.
    p = float(pred01)
    x = 1.0 - p
    if x < 0.0:
        x = 0.0
    elif x > 1.0:
        x = 1.0
    if x <= 0.0:
        return logits_1xV, float(x), 0.0, 0.0

    out = logits_1xV.clone()
    mu = out.mean(dim=-1, keepdim=True)  # [1,1]
    # mu = out.median(dim=-1, keepdim=True).values  # [1,1]
    # mu = trimmed_mean_lastdim(out, trim_ratio=0.1)  # [1,1]
    # mu = winsorized_mean_lastdim(out, trim_ratio=0.1)  # [1,1]

    ids = torch.tensor(sorted(ban_first_ids), device=out.device, dtype=torch.long)

    z_t = out[:, ids]  # [1,B]
    gap = torch.clamp(z_t - mu, min=0.0)

    # ban_beta is the gentle-distance ratio threshold.
    # - Smaller ban_beta: the stronger linear penalty starts earlier, so the
    #   model is encouraged to shorten reasoning more aggressively.
    # - Larger ban_beta: more of the low-x region uses the gentler sqrt penalty,
    #   which is safer when accuracy drops.
    # In reverse, this threshold can be treated as a hard-question thinking knob:
    # increasing the gentle region lets uncertain / harder cases preserve more
    # reflection instead of being suppressed too early.
    gentle_ratio = float(ban_beta)
    if gentle_ratio < 0.0:
        gentle_ratio = 0.0
    elif gentle_ratio > 1.0:
        gentle_ratio = 1.0

    if x < gentle_ratio:
        delta = float(x) * torch.sqrt(gap)
    else:
        delta = float(x) * gap
    out[:, ids] = z_t - delta
    dmean = float(delta.mean().item()) if delta.numel() else 0.0
    dmax = float(delta.max().item()) if delta.numel() else 0.0
    return out, float(x), dmean, dmax


def decode_regressor_soft(
    model,
    tok,
    prompt_ids_1xT: torch.Tensor,
    stop_ids: Set[int],
    reg,
    norm_mode: str,
    reg_layer: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
    ban_first_ids: Set[int],
    ban_beta: float = 30.0,
):
    """
    Decode one sample with DyCon regressor-guided soft suppression.

    The decoding loop keeps the model KV cache. At every generated token, the
    current next-token logits are optionally suppressed before sampling. When the
    sampled token is a checkpoint token, the model is immediately fed this token
    with output_hidden_states=True; the selected layer hidden state is passed to
    the trained regressor, and the prediction updates current_pred for future
    suppression decisions.

    Args:
        model: Causal language model in eval mode.
        tok: Matching tokenizer.
        prompt_ids_1xT: Tokenized prompt with shape [1, T].
        stop_ids: Token ids treated as reasoning checkpoints.
        reg: Trained sklearn pipeline/regressor, or None.
        norm_mode: Target normalization mode used by the regressor.
        reg_layer: Layer index used for hidden-state features.
        max_new_tokens: Maximum number of generated tokens.
        temperature, top_p, top_k, min_p: Sampling parameters.
        ban_first_ids: Token ids to softly suppress.
        ban_beta: Gentle-distance ratio threshold. Smaller values make
            suppression become stronger earlier; larger values preserve more
            gentle suppression and can help when accuracy drops.

    Returns:
        full_ids_1xS: Prompt plus generated token ids.
        checkpoints: List of checkpoint records with prediction and suppression statistics.
    """
    device = prompt_ids_1xT.device
    eos_id = tok.eos_token_id

    checkpoints = []
    current_pred = 1.0  # Default means no suppression until the first regressor prediction.

    # Prefill the KV cache using the full prompt. Hidden states are not needed here.
    with torch.inference_mode():
        out = model(prompt_ids_1xT, use_cache=True, output_hidden_states=False, return_dict=True)
    past = out.past_key_values
    next_logits = out.logits[:, -1, :]  # [1,V]

    generated: List[int] = []
    remaining = int(max_new_tokens)

    def _step_feed(token_id: int, need_hidden: bool):
        """
        Feed exactly one generated token through the model with the current cache.

        If need_hidden is True, hidden states for this single-token step are
        returned so the DyCon regressor can observe the checkpoint state.
        """
        nonlocal past
        tok_tensor = torch.tensor([[int(token_id)]], device=device, dtype=torch.long)
        with torch.inference_mode():
            o = model(
                tok_tensor,
                past_key_values=past,
                use_cache=True,
                output_hidden_states=bool(need_hidden),
                return_dict=True,
            )
        past = o.past_key_values
        return o.logits[:, -1, :], (o.hidden_states if need_hidden else None)

    while remaining > 0:
        # Apply suppression before sampling the next token. The current_pred value
        # comes from the latest checkpoint prediction.
        next_logits2, x, dmean, dmax = apply_gap_suppression(
            logits_1xV=next_logits,
            ban_first_ids=ban_first_ids,
            pred01=current_pred,
            ban_beta=float(ban_beta),
        )

        token_id = sample_next_token(
            next_logits2,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
        )

        generated.append(int(token_id))
        remaining -= 1

        if eos_id is not None and int(token_id) == int(eos_id):
            break

        is_checkpoint = int(token_id) in stop_ids
        need_hidden = bool(is_checkpoint and reg is not None)

        next_logits, hs = _step_feed(token_id, need_hidden=need_hidden)

        if is_checkpoint:
            # Position in the full prompt+generation sequence for this checkpoint token.
            pos_full = int(prompt_ids_1xT.shape[-1] + len(generated) - 1)

            pred = None
            if reg is not None and hs is not None and len(hs) > 0:
                L = int(reg_layer)
                if L < 0:
                    L = len(hs) - 1
                if L >= len(hs):
                    L = len(hs) - 1

                h = hs[L]  # [1,1,H]
                rep = h[0, -1, :].detach().to("cpu", dtype=torch.float32).numpy().astype(np.float32)
                pred = safe_predict_regressor(reg, rep)
                pred = maybe_clip_pred(pred, norm_mode)
                current_pred = float(pred)
            # x/dmean/dmax describe the suppression applied before sampling this checkpoint token.
            checkpoints.append({
                "step": len(checkpoints),
                "pos_full": pos_full,
                "pred": (None if pred is None else float(pred)),
                "x": float(x),
                "dmean": float(dmean),
                "dmax": float(dmax),
            })

    full_ids = torch.cat(
        [prompt_ids_1xT, torch.tensor([generated], device=device, dtype=torch.long)],
        dim=1
    )
    return full_ids, checkpoints


# ------------------------
# Distributed worker
# ------------------------

def worker(rank: int, world_size: int, args):
    """
    Process one rank's shard of the dataset.

    Samples are assigned by idx % world_size == rank. Each rank writes its own
    results.shard{rank}.jsonl file and skips already completed ids for resume.
    """
    set_seeds(int(args.seed) + rank)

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

    shard_path = os.path.join(out_dir, f"results.shard{rank}.jsonl")
    done = load_done_indices(shard_path)

    model, tok = load_model_tokenizer(args.model_name_or_path, args.trust_remote_code, device)
    stop_ids = build_stop_ids_contains(tok, needle=args.checkpoint_needle)

    # Build the set of token ids whose logits may be softly suppressed.
    ban_first_ids = build_ban_first_token_ids(tok, args.ban_phrases)

    # Load the trained DyCon regressor and metadata. The metadata provides the
    # target normalization mode and the best layer selected during training.
    reg = None
    meta = None
    norm_mode = "log"
    meta_best_layer = -1
    if args.reg and args.reg_meta:
        reg = joblib.load(args.reg)
        with open(args.reg_meta, "r", encoding="utf-8") as f:
            meta = json.load(f)
        try:
            norm_mode = str(meta.get("target", {}).get("norm_mode", "log"))
        except Exception:
            norm_mode = "log"
        try:
            meta_best_layer = int(meta.get("best_layer", -1))
        except Exception:
            meta_best_layer = -1

    # CLI --reg_layer overrides the layer stored in the metadata.
    reg_layer = int(args.reg_layer) if args.reg_layer is not None else int(meta_best_layer)

    indices = [i for i in range(len(data)) if (i % world_size) == rank]
    pbar = tqdm(total=len(indices), desc=f"rank {rank}", position=rank, leave=True)

    sys_prompt = args.system_prompt.strip() if args.system_prompt else \
        "Please reason step by step, and put your final answer within \\boxed{}."

    for i in indices:
        if i in done:
            pbar.update(1)
            continue

        q = data[i]
        q_text = q.get("problem", "")
        # Optional prompt template for binary commonsense experiments. It is kept
        # commented out as a reference and is not part of the active logic.
        # messages = [
        #     {
        #         "role": "system",
        #         "content": (
        #             "You answer binary commonsense questions. "
        #             "Think step by step briefly, then output your final answer EXACTLY as a single LaTeX box on its own final line: "
        #             "\\boxed{Yes} or \\boxed{No}. "
        #             "Only these two are allowed; do not put anything else inside the box or print additional boxes."
        #         ),
        #     },
        #     {
        #         "role": "user",
        #         "content": q.get("problem", "") + "\n\nAnswer with \\boxed{Yes} or \\boxed{No} only."
        #     },
        # ]
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": q_text},
        ]

        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt, return_tensors="pt").to(device)
        prompt_len0 = int(inputs["input_ids"].shape[-1])

        try:
            full_ids, checkpoints = decode_regressor_soft(
                model=model,
                tok=tok,
                prompt_ids_1xT=inputs["input_ids"],
                stop_ids=stop_ids,
                reg=reg,
                norm_mode=norm_mode,
                reg_layer=reg_layer,
                max_new_tokens=int(args.max_new_tokens),
                temperature=float(args.temperature),
                top_p=float(args.top_p),
                top_k=int(args.top_k),
                min_p=float(args.min_p),
                ban_first_ids=ban_first_ids,
                ban_beta=float(args.ban_beta),
            )
        except torch.cuda.OutOfMemoryError:
            _clear_cuda()
            pbar.update(1)
            continue

        gen_all_ids = full_ids[0, prompt_len0:].detach().cpu()
        response_text = tok.decode(gen_all_ids, skip_special_tokens=True)

        generate_response_length = int(gen_all_ids.numel())

        out_row = {
            "idx": int(i),
            "question": q_text,
            "generated_responses": [response_text],
            "gold_answer": q.get("answer", ""),
            "generate_response_length": generate_response_length,
            "checkpoints": checkpoints,
        }

        append_jsonl(shard_path, out_row)
        done.add(i)

        del full_ids, gen_all_ids, inputs
        _clear_cuda()
        pbar.update(1)

    pbar.close()


# ------------------------
# Command-line entry point
# ------------------------

def main():
    """
    Parse command-line arguments and launch one or more worker processes.
    """
    ap = argparse.ArgumentParser()

    ap.add_argument("--model_name_or_path", type=str, required=True)
    ap.add_argument("--dataset_dir", type=str, required=True)
    ap.add_argument("--dataset", type=str, required=True)
    ap.add_argument("--output_path", type=str, required=True)

    ap.add_argument("--num_gpus", type=int, default=1)
    ap.add_argument("--trust_remote_code", action="store_true")

    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--min_p", type=float, default=0.0)
    ap.add_argument("--max_new_tokens", type=int, default=81920)

    # Tokenizer token-string needle used to identify reasoning checkpoints.
    ap.add_argument("--checkpoint_needle", type=str, default="ĊĊ",
                    help='Tokenizer token-string needle used as checkpoint (default "ĊĊ" ~ "\\n\\n").')

    # Paths to the trained DyCon regressor and its metadata.
    ap.add_argument("--reg", type=str, default="", help="Path to sklearn regressor/pipeline joblib")
    ap.add_argument("--reg_meta", type=str, default="", help="Path to reg_meta.json (for norm_mode/best_layer)")
    ap.add_argument("--reg_layer", type=int, default=None, help="Override meta.best_layer (default: meta)")

    # Reflection phrase suppression configuration.
    ap.add_argument("--ban_phrases", type=str, default=DEFAULT_BAN_PHRASES,
                    help="Comma-separated phrases; we suppress FIRST token ids of common variants.")
    ap.add_argument("--ban_beta", type=float, default=0.3,
                    help=(
                        "Gentle-distance ratio threshold for gap suppression. "
                        "When x < ban_beta, use the softer sqrt gap; otherwise use the stronger linear gap. "
                        "Decrease it if reasoning is not shortened enough; increase it if accuracy drops. "
                        "It can also be used in reverse as a hard-question thinking knob."
                    ))

    ap.add_argument("--system_prompt", type=str, default="")
    ap.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()

    world_size = max(1, int(args.num_gpus))
    if world_size == 1:
        worker(0, 1, args)
    else:
        mp.spawn(worker, nprocs=world_size, args=(world_size, args))


if __name__ == "__main__":
    main()
