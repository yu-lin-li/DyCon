# -*- coding: utf-8 -*-
"""
train_remain_length_reg_auto_layer.py  (Ridge-only, 3 target-normalization modes)

This script trains a lightweight regressor that predicts the remaining thinking
length from hidden states saved at reasoning step boundaries.

The supervised learning problem is:

    f(hidden_state_at_step_boundary[layer]) -> remain_length_target

where each training example is an event-level point, not a question-level point.
A single hidden_*.pt file may contain K step-boundary events, so it can contribute
K training examples when --k -1 is used.

Target modes:
  - raw   : use remain_length directly on the original token-count scale
  - minmax: min-max normalize remain_length into [0, 1]
  - log   : apply log1p(remain_length), then min-max normalize into [0, 1]

Main features:
  - Supports automatic layer selection with --layer -1.
  - Searches over layer x ridge_alpha using the train/validation split.
  - Saves exactly one final sklearn Pipeline as remain_reg.joblib.
  - Saves full training metadata, search scores, target transform statistics,
    and data split information as remain_reg_meta.json.

Expected hidden_*.pt format:
  obj["hs"]            : dict[layer_id -> Tensor[K, H]]
                         K is the number of saved reasoning-step events.
                         H is the model hidden dimension.
  obj["remain_length"] : list or array with length K
                         Each value is the number of thinking tokens remaining
                         after the corresponding step-boundary token.

Optional wrong-id filtering:
  If wrong_id.jsonl exists by default, ids inside it are excluded from training.
  This is useful when the regressor should be trained only on samples that the
  base model answered correctly. The sample id is inferred from the hidden file
  name: hidden_<ID>.pt.
"""

import os
import glob
import json
import time
import argparse
import re
import ast  # Robust parsing fallback for Python-literal wrong-id files.
from typing import Dict, List, Optional, Tuple, Any, Set
from collections import defaultdict

import numpy as np
import torch

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.linear_model import Ridge

import joblib


# -------------------------
# Utilities
# -------------------------

# Hidden-state files are expected to be named like hidden_123.pt.
# The captured integer is used as the question/sample id for optional filtering.
_HIDDEN_ID_RE = re.compile(r"^hidden_(\d+)\.pt$")


def parse_hidden_file_id(path: str) -> Optional[int]:
    """
    Infer the integer sample id from a hidden-state filename.

    Example:
        hidden_123.pt -> 123

    Returns:
        The parsed integer id if the basename matches the expected pattern;
        otherwise None. Files without a valid id are not automatically removed
        by the wrong-id filter, because the script cannot prove that they are
        wrong-answer files.
    """
    base = os.path.basename(path)
    m = _HIDDEN_ID_RE.match(base)
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None


def load_wrong_ids_jsonl(path: str) -> Set[int]:
    """
    Load sample ids that should be excluded from training.

    The file is intentionally parsed permissively because wrong-id files are
    often created by quick evaluation scripts and may appear in slightly
    different formats.

    Supported formats:
      - JSONL: each line is a JSON object or list.
      - JSON: the entire file is a JSON object/list, including pretty-printed
        multi-line JSON.
      - Python-literal dict/list using single quotes, parsed with
        ast.literal_eval as a fallback.
      - Files with a UTF-8 BOM.

    Extraction rule:
      - If the parsed object is a dict, use obj["ids"] when it exists.
      - If the parsed object is a list, treat the list itself as ids.
      - Invalid ids are silently skipped.
    """
    wrong: Set[int] = set()
    if not path:
        return wrong
    if not os.path.exists(path):
        return wrong

    def _extract_ids(obj: Any) -> List[int]:
        """
        Normalize a parsed object into a list of integer ids.

        This helper keeps the outer loader simple and centralizes the tolerant
        conversion logic. Non-integer-like values are ignored instead of raising
        an error, because a wrong-id file may contain auxiliary fields.
        """
        ids = None
        if isinstance(obj, dict):
            ids = obj.get("ids", None)
        elif isinstance(obj, list):
            ids = obj

        out: List[int] = []
        if isinstance(ids, list):
            for x in ids:
                try:
                    out.append(int(x))
                except Exception:
                    pass
        return out

    # Read the whole file first. This supports pretty-printed JSON and avoids
    # incorrectly treating multi-line JSON as JSONL.
    with open(path, "r", encoding="utf-8-sig") as f:
        content = f.read()

    # Prefer whole-file parsing. This is the most common case for .json files
    # and for pretty-printed outputs.
    s_all = content.strip()
    if s_all:
        # First try strict JSON.
        try:
            obj = json.loads(s_all)
            for i in _extract_ids(obj):
                wrong.add(i)
            return wrong
        except Exception:
            # Then try Python literals, e.g. {'ids': [1, 2, 3]}.
            try:
                obj = ast.literal_eval(s_all)
                for i in _extract_ids(obj):
                    wrong.add(i)
                return wrong
            except Exception:
                # If whole-file parsing fails, fall back to JSONL parsing below.
                pass

    # JSONL fallback: parse each non-empty, non-comment line independently.
    with open(path, "r", encoding="utf-8-sig") as f:
        for ln, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            # Allow simple comment lines in manually edited files.
            if s.startswith("#") or s.startswith("//"):
                continue
            try:
                obj = json.loads(s)
            except Exception:
                try:
                    obj = ast.literal_eval(s)
                except Exception as e:
                    raise ValueError(f"JSON parse error in wrong_id file at line {ln}: {e}")

            for i in _extract_ids(obj):
                wrong.add(i)

    return wrong


def find_hidden_files_in_folder(folder: str) -> List[str]:
    """
    Find hidden_*.pt files under a folder.

    The function searches both:
      1. directly inside the folder, and
      2. recursively inside all subfolders.

    Duplicates are removed while preserving sorted discovery order.
    """
    pat1 = os.path.join(folder, "hidden_*.pt")
    pat2 = os.path.join(folder, "**", "hidden_*.pt")
    files = sorted(glob.glob(pat1)) + sorted(glob.glob(pat2, recursive=True))
    seen = set()
    out = []
    for f in files:
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


def gather_folders(args) -> List[str]:
    """
    Collect input folders from all supported command-line styles.

    Supported styles:
      - --folder A --folder B
      - --folders A B C
      - --folder1 A --folder2 B ... --folder32 Z

    The returned list is deduplicated while preserving the user-provided order.
    """
    folders: List[str] = []
    if isinstance(args.folder, list):
        folders.extend([x for x in args.folder if x])
    if getattr(args, "folders", None):
        folders.extend([x for x in args.folders if x])

    for k in range(1, 33):
        v = getattr(args, f"folder{k}", "") or ""
        v = v.strip()
        if v:
            folders.append(v)

    seen = set()
    out = []
    for f in folders:
        f = f.strip()
        if not f or f in seen:
            continue
        seen.add(f)
        out.append(f)
    return out


def _to_numpy_f32(x: torch.Tensor) -> np.ndarray:
    """
    Convert a torch tensor to a CPU float32 numpy array.

    Hidden states may be saved in bf16/fp16/fp32 depending on the original model
    and extraction device. Ridge regression expects numpy arrays, and float32 is
    a safe compact representation for these features.
    """
    return x.detach().to(dtype=torch.float32).cpu().numpy()


def transform_target(remain: np.ndarray, mode: str) -> Tuple[np.ndarray, Dict[str, float], str]:
    """
    Transform raw remaining-length values into the regression target.

    Args:
        remain: Raw remaining thinking lengths, one value per event.
        mode: Target transform mode. Must be one of:
              - "raw": use original remain_length values.
              - "minmax": min-max normalize raw remain_length into [0, 1].
              - "log": apply log1p first, then min-max normalize into [0, 1].

    Returns:
        y: The regression target used by sklearn.
        meta: Transform statistics needed for downstream interpretation or
              inverse transformation.
        label: A readable target description for logs and metadata.

    Why log mode is useful:
        remain_length is a token count and can be highly skewed. log1p compresses
        extremely long reasoning traces while preserving the order of examples.
    """
    r = remain.astype(np.float32)

    if mode == "raw":
        meta = {"mode": "raw"}
        return r, meta, "remain_length (raw)"

    if mode == "log":
        x = np.log1p(r)
        label = "log1p(remain_length) min-max"
    else:
        x = r
        label = "remain_length min-max"

    mn = float(x.min())
    mx = float(x.max())
    meta = {"mode": mode, "y_min": mn, "y_max": mx}

    # Degenerate case: all targets are identical. A zero target avoids division
    # by zero and makes the regression target well-defined.
    if mx - mn < 1e-12:
        y = np.zeros_like(x, dtype=np.float32)
    else:
        y = (x - mn) / (mx - mn)

    # Numerical guard. For normalized modes, the target is expected to stay in
    # [0, 1], and later predictions are clipped to the same range.
    y = np.clip(y, 0.0, 1.0).astype(np.float32)
    return y, meta, label


# -------------------------
# Load event-level training points
# -------------------------


def load_hidden_meta(hidden_path: str) -> Optional[Dict[str, Any]]:
    """
    Load lightweight metadata from one hidden_*.pt file.

    This function validates only the information needed for indexing:
      - number of events K,
      - hidden dimension H,
      - available layer ids,
      - raw remain_length values.

    It does not return the full hidden-state matrices for training. The actual
    feature matrix is loaded later layer-by-layer by load_layer_matrix_for_events.
    This avoids keeping every layer from every file in memory at once.

    Returns None when the file is missing required fields or has incompatible
    tensor shapes.
    """
    try:
        obj = torch.load(hidden_path, map_location="cpu")
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None

    hs = obj.get("hs", None)
    rem = obj.get("remain_length", None)

    if not isinstance(hs, dict) or len(hs) == 0:
        return None
    if rem is None:
        return None

    remain = np.asarray(rem, dtype=np.float32)
    if remain.ndim != 1 or len(remain) <= 0:
        return None

    K = int(len(remain))

    layers = set()
    H = None
    for lid, mat in hs.items():
        try:
            lid_int = int(lid)
        except Exception:
            continue
        # A valid layer matrix must have one row per saved event and one column
        # per hidden dimension: Tensor[K, H].
        if torch.is_tensor(mat) and mat.ndim == 2 and int(mat.shape[0]) == K:
            if H is None:
                H = int(mat.shape[1])
                layers.add(lid_int)
            else:
                # Keep only layers with the same hidden dimension. Mixed H would
                # make a single regression feature matrix impossible.
                if int(mat.shape[1]) == H:
                    layers.add(lid_int)

    if H is None or len(layers) == 0:
        return None

    return {"K": K, "H": H, "layers": layers, "remain": remain}


def build_event_index(
    folders: List[str],
    k: int,
    max_points: int,
    seed: int,
    wrong_ids: Optional[Set[int]] = None,
    disable_wrong_filter: bool = False,
) -> Tuple[List[Tuple[str, int, str]], np.ndarray, int, List[int]]:
    """
    Build the event-level sample index used by the regressor.

    Each returned event is a tuple:

        (hidden_file_path, event_index_inside_file, folder_tag)

    The feature vector for that event will later be:

        obj["hs"][layer_id][event_index_inside_file]

    and the target before normalization is:

        obj["remain_length"][event_index_inside_file]

    Args:
        folders: Folders containing hidden_*.pt files.
        k: Which event index to use from each file.
           - k >= 0: use only the k-th step-boundary event if it exists.
           - k == -1: use all step-boundary events from each file.
        max_points: Optional random cap on the number of event-level examples.
        seed: Random seed for subsampling.
        wrong_ids: Sample ids to exclude, usually from wrong-answer examples.
        disable_wrong_filter: If True, ignore wrong_ids entirely.

    Returns:
        candidates: Event index list.
        y_rem: Raw remain_length target for each event.
        H: Shared hidden dimension.
        common_layers: Layer ids that are available in every sampled file.
    """
    rng = np.random.RandomState(seed)

    all_candidates: List[Tuple[str, int, str]] = []
    file_metas: Dict[str, Dict[str, Any]] = {}

    wrong_ids = wrong_ids or set()
    filtered_files = 0
    kept_files = 0
    unknown_id_files = 0

    for folder in folders:
        # The folder tag is used only for optional stratification. It helps keep
        # train/val/test splits balanced when multiple source folders are used.
        tag = os.path.basename(folder.rstrip("/\\")) or folder
        for hp in find_hidden_files_in_folder(folder):
            # Optional correctness filter. If hidden_<ID>.pt corresponds to a
            # wrong-answer id, skip the entire file so none of its events are used.
            if (not disable_wrong_filter) and wrong_ids:
                hid = parse_hidden_file_id(hp)
                if hid is None:
                    unknown_id_files += 1
                else:
                    if hid in wrong_ids:
                        filtered_files += 1
                        continue

            meta = load_hidden_meta(hp)
            if meta is None:
                continue

            file_metas[hp] = meta
            kept_files += 1
            K = meta["K"]
            if k >= 0:
                # Use one fixed event index per hidden file, such as only the
                # first boundary when k=0.
                if k < K:
                    all_candidates.append((hp, int(k), tag))
            else:
                # Expand one hidden file into K event-level examples.
                for kk in range(K):
                    all_candidates.append((hp, int(kk), tag))

    if not all_candidates:
        raise RuntimeError(
            "No usable events found. Expect hidden_*.pt contains keys: 'hs' (dict[layer->Tensor[K,H]]) "
            "and 'remain_length' (len K). "
            "Also check your wrong_id filter didn't filter everything."
        )

    if (not disable_wrong_filter) and wrong_ids:
        print(
            f"[info] wrong-id filter ON | wrong_ids={len(wrong_ids)} "
            f"| filtered_files={filtered_files} | kept_files={kept_files} | unknown_id_files={unknown_id_files}"
        )

    # Optional event-level subsampling. This is useful when --k -1 creates a very
    # large number of step-boundary examples.
    if max_points and len(all_candidates) > int(max_points):
        idx = rng.choice(len(all_candidates), size=int(max_points), replace=False)
        idx = np.asarray(idx, dtype=np.int64)
        candidates = [all_candidates[i] for i in idx.tolist()]
    else:
        candidates = all_candidates

    # Enforce one shared hidden dimension H. This protects against accidentally
    # mixing hidden states from different model sizes in the same regression run.
    H = None
    used_files = sorted(set(hp for hp, _, _ in candidates))
    bad = set()
    for hp in used_files:
        meta = file_metas[hp]
        if H is None:
            H = int(meta["H"])
        elif int(meta["H"]) != int(H):
            bad.add(hp)
    if bad:
        candidates = [(hp, kk, tag) for (hp, kk, tag) in candidates if hp not in bad]
        used_files = sorted(set(hp for hp, _, _ in candidates))

    if not candidates:
        raise RuntimeError("After enforcing consistent hidden dim H, no events remain.")

    # Only layers that exist in every used file can be searched or selected.
    # This keeps each layer-specific feature matrix complete.
    common_layers = None
    for hp in used_files:
        layers = set(file_metas[hp]["layers"])
        if common_layers is None:
            common_layers = layers
        else:
            common_layers &= layers
    if common_layers is None or len(common_layers) == 0:
        raise RuntimeError("Common layer set is empty across sampled files.")
    common_layers = sorted(int(x) for x in common_layers)

    # Build the raw target vector aligned 1-to-1 with candidates.
    y_rem = np.zeros((len(candidates),), dtype=np.float32)
    for i, (hp, kk, _) in enumerate(candidates):
        y_rem[i] = float(file_metas[hp]["remain"][kk])

    return candidates, y_rem, int(H), common_layers


def load_layer_matrix_for_events(
    events: List[Tuple[str, int, str]],
    layer_id: int,
    H: int,
) -> np.ndarray:
    """
    Materialize the feature matrix X for one selected layer.

    Args:
        events: Event index list returned by build_event_index.
        layer_id: Which hidden-state layer to load.
        H: Expected hidden dimension.

    Returns:
        X with shape [N_events, H]. Row i corresponds to events[i].

    Implementation detail:
        Events are grouped by hidden file so each .pt file is loaded once per
        layer, instead of once per event. This matters because a single file may
        contribute many step-boundary events when --k -1 is used.
    """
    X = np.zeros((len(events), H), dtype=np.float32)
    by_file: Dict[str, List[Tuple[int, int]]] = defaultdict(list)  # hp -> [(row_i, kk)]
    for i, (hp, kk, _) in enumerate(events):
        by_file[hp].append((i, kk))

    for hp, pairs in by_file.items():
        obj = torch.load(hp, map_location="cpu")
        hs = obj["hs"]
        mat = hs[int(layer_id)]  # Tensor[K,H]
        for i, kk in pairs:
            X[i] = _to_numpy_f32(mat[kk])

    return X


# -------------------------
# Ridge-regression grid
# -------------------------


def build_ridge_grid(seed: int) -> List[Dict[str, Any]]:
    """
    Build the hyperparameter grid for Ridge regression.

    Ridge is used here because hidden states are high-dimensional and often
    correlated. The L2 penalty controlled by alpha stabilizes the linear fit.
    """
    alphas = [0.01, 0.1, 1.0, 10.0, 100.0]
    grid: List[Dict[str, Any]] = []
    for a in alphas:
        grid.append({
            "name": "Ridge",
            "make": lambda aa=a: Ridge(alpha=float(aa), random_state=seed),
            "params": {"alpha": float(a)},
        })
    return grid


def make_pipeline(model) -> Pipeline:
    """
    Wrap the regressor with feature standardization.

    StandardScaler is important for linear models because hidden-state
    dimensions may have different scales. The saved joblib object is therefore a
    complete inference pipeline: scaler + trained Ridge model.
    """
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def maybe_clip_pred(pred: np.ndarray, norm_mode: str) -> np.ndarray:
    """
    Clip predictions only when the target was normalized into [0, 1].

    For raw targets, clipping would change the meaning of the original token-count
    scale, so raw predictions are returned unchanged.
    """
    if norm_mode in ("log", "minmax"):
        return np.clip(pred, 0.0, 1.0).astype(np.float32)
    return pred.astype(np.float32)


# -------------------------
# Main training entry point
# -------------------------


def main():
    """
    Command-line entry point.

    High-level workflow:
      1. Parse folders and optional wrong-id filter.
      2. Build an event-level dataset from hidden_*.pt files.
      3. Transform remain_length according to --norm_mode.
      4. Split events into train/validation/test sets.
      5. Search over layer x Ridge alpha using validation R2.
      6. Refit the best model on train + validation.
      7. Save the final pipeline and detailed metadata.
    """
    ap = argparse.ArgumentParser()

    ap.add_argument("--folder", type=str, action="append", default=[],
                    help="One or more folders. You can pass --folder multiple times.")
    ap.add_argument("--folders", type=str, nargs="+", default=[])
    for k in range(1, 33):
        ap.add_argument(f"--folder{k}", type=str, default="")

    ap.add_argument("--k", type=int, default=0,
                    help="Which '\\n\\n' event index to use. 0=first. -1=use ALL events.")
    ap.add_argument("--layer", type=int, required=True,
                    help="If -1, scan all common layers and pick best; otherwise use the specified layer.")

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--val_size_in_train", type=float, default=0.25)

    ap.add_argument("--max_points", type=int, default=0,
                    help="Cap #events for training (after expanding by k). 0 means no cap.")

    ap.add_argument(
        "--norm_mode",
        type=str,
        default="log",
        choices=["raw", "log", "minmax"],
        help="Target transform: raw=use original remain_length; log=log1p then minmax; minmax=raw then minmax"
    )

    ap.add_argument("--out_dir", type=str, default="",
                    help="Save dir for remain_reg.joblib + meta.json. Default: <first_folder>/remain_reg")

    ap.add_argument(
        "--wrong_id_path",
        type=str,
        default="wrong_id.jsonl",
        help="Path to wrong_id.jsonl (jsonl/json). IDs inside will be excluded. Default: ./wrong_id.jsonl"
    )
    ap.add_argument(
        "--disable_wrong_filter",
        action="store_true",
        help="Disable excluding wrong ids even if wrong_id_path exists."
    )

    args = ap.parse_args()

    folders = gather_folders(args)
    if not folders:
        raise SystemExit("No folder provided. Use --folder / --folders / --folder1..")

    seed = int(args.seed)
    req_layer = int(args.layer)
    kk = int(args.k)
    norm_mode = str(args.norm_mode)

    # Load ids to exclude when the wrong-id filter is enabled and the file exists.
    # These ids usually correspond to questions answered incorrectly by the base
    # model, so removing them trains the regressor on correct-reasoning traces.
    wrong_ids: Set[int] = set()
    if not args.disable_wrong_filter:
        wrong_path = (args.wrong_id_path or "").strip()
        if wrong_path and os.path.exists(wrong_path):
            wrong_ids = load_wrong_ids_jsonl(wrong_path)
        else:
            print(f"[info] wrong-id filter: file not found at '{wrong_path}', skip filtering.")

    # Build the event index and collect the raw remain_length target. This step
    # does not yet load a full X matrix for any layer.
    events, y_rem_raw, H, common_layers = build_event_index(
        folders=folders,
        k=kk,
        max_points=int(args.max_points),
        seed=seed,
        wrong_ids=wrong_ids,
        disable_wrong_filter=bool(args.disable_wrong_filter),
    )
    N = len(events)
    folder_tags = np.asarray([tag for (_, _, tag) in events], dtype=object)

    # Convert raw remain_length into the selected regression target. The metadata
    # is saved so downstream code can understand the target scale.
    y, y_meta, y_label = transform_target(y_rem_raw, mode=norm_mode)
    print(f"[info] events={N} | H={H} | common_layers={len(common_layers)} | k={kk} | target={y_label}")

    # If multiple folders are mixed, stratify by folder tag so each split keeps a
    # similar source-folder distribution.
    strat = folder_tags if len(set(folder_tags.tolist())) > 1 else None

    idx_all = np.arange(N, dtype=np.int64)
    idx_tr_all, idx_te = train_test_split(
        idx_all, test_size=float(args.test_size), random_state=seed, stratify=strat
    )
    idx_tr, idx_val = train_test_split(
        idx_tr_all,
        test_size=float(args.val_size_in_train),
        random_state=seed,
        stratify=(folder_tags[idx_tr_all] if strat is not None else None),
    )

    y_tr = y[idx_tr]
    y_val = y[idx_val]
    y_te = y[idx_te]

    ridge_grid = build_ridge_grid(seed=seed)

    # Search over layer and alpha. Validation R2 is the primary selection metric,
    # and validation MAE is used as a tie-breaker.
    print("\n===== Grid search (layer × ridge_alpha) on train/val =====")
    best = None
    all_scores: List[Dict[str, Any]] = []

    layers_to_try = common_layers
    if req_layer != -1:
        if req_layer not in common_layers:
            raise RuntimeError(f"--layer {req_layer} not in common_layers. Example available: {common_layers[:10]} ...")
        layers_to_try = [int(req_layer)]
        print(f"[info] use provided layer={req_layer} (skip layer scan)")

    t0 = time.time()
    for lid in layers_to_try:
        # Materialize features for one layer at a time. This avoids loading all
        # layer feature matrices into memory simultaneously.
        X = load_layer_matrix_for_events(events, layer_id=int(lid), H=H)
        X_tr = X[idx_tr]
        X_val = X[idx_val]
        X_te = X[idx_te]  # Used only for reporting during search, not selection.

        for cfg in ridge_grid:
            pipe = make_pipeline(cfg["make"]())
            pipe.fit(X_tr, y_tr)

            pred_val = maybe_clip_pred(pipe.predict(X_val), norm_mode)
            val_r2 = float(r2_score(y_val, pred_val))
            val_mae = float(mean_absolute_error(y_val, pred_val))

            pred_te = maybe_clip_pred(pipe.predict(X_te), norm_mode)
            te_r2 = float(r2_score(y_te, pred_te))
            te_mae = float(mean_absolute_error(y_te, pred_te))

            rec = {
                "layer": int(lid),
                "regressor": "Ridge",
                "params": cfg["params"],
                "val_r2": val_r2,
                "val_mae": val_mae,
                "test_r2": te_r2,
                "test_mae": te_mae,
            }
            all_scores.append(rec)

            # Higher R2 is better. If two configs have the same R2, lower MAE is
            # preferred, implemented as -val_mae in the comparison key.
            key = (val_r2, -val_mae)
            if best is None or key > (best["val_r2"], -best["val_mae"]):
                best = rec

        if (int(lid) % 4) == 0:
            layer_best = [r for r in all_scores if r["layer"] == int(lid)]
            layer_best = sorted(layer_best, key=lambda d: (d["val_r2"], -d["val_mae"]), reverse=True)[0]
            print(f"[scan] layer={int(lid):3d} | best_alpha={layer_best['params']['alpha']} val_R2={layer_best['val_r2']:.4f} val_MAE={layer_best['val_mae']:.4f}")

    if best is None:
        raise RuntimeError("Search failed: no model successfully trained.")

    t1 = time.time()
    print("\n===== Best config (by val_R2, tie-break val_MAE) =====")
    print(f"best_layer : {best['layer']}")
    print(f"best_alpha : {best['params']['alpha']}")
    print(f"val_R2/MAE : {best['val_r2']:.4f} / {best['val_mae']:.4f}")
    print(f"test_R2/MAE: {best['test_r2']:.4f} / {best['test_mae']:.4f}")
    print(f"[time] search_time={t1 - t0:.2f}s | tried={len(all_scores)}")

    # Refit the selected configuration on train + validation. The test split is
    # kept untouched for the final reported score.
    best_layer = int(best["layer"])
    best_alpha = float(best["params"]["alpha"])

    X_best = load_layer_matrix_for_events(events, layer_id=best_layer, H=H)
    X_tr_all = X_best[idx_tr_all]
    X_te = X_best[idx_te]
    y_tr_all = y[idx_tr_all]

    final_pipe = make_pipeline(Ridge(alpha=best_alpha, random_state=seed))
    final_pipe.fit(X_tr_all, y_tr_all)

    pred_te = maybe_clip_pred(final_pipe.predict(X_te), norm_mode)
    te_r2 = float(r2_score(y_te, pred_te))
    te_mae = float(mean_absolute_error(y_te, pred_te))

    print("\n===== Final refit on train_all =====")
    print(f"test_R2/MAE: {te_r2:.4f} / {te_mae:.4f}")

    # Save the final model and all metadata needed to reproduce or interpret the
    # training run.
    out_dir = (args.out_dir.strip() or os.path.join(folders[0], "remain_reg"))
    os.makedirs(out_dir, exist_ok=True)

    joblib_path = os.path.join(out_dir, "remain_reg.joblib")
    meta_path = os.path.join(out_dir, "remain_reg_meta.json")

    joblib.dump(final_pipe, joblib_path)

    scored_sorted = sorted(all_scores, key=lambda d: (d["val_r2"], -d["val_mae"]), reverse=True)

    meta = {
        "task": "remain_length_regression",
        "model_family": "RidgeOnly",
        "best_layer": best_layer,
        "k": int(kk),
        "target": {
            "what": "remain_length" if norm_mode == "raw" else "normalized_remain_length",
            "norm_mode": norm_mode,
            "norm_label": y_label,
            "norm_meta": y_meta,
        },
        "selection": {
            "criterion": "max(val_R2), tie-break min(val_MAE)",
            "best_alpha": best_alpha,
            "val": {"r2": float(best["val_r2"]), "mae": float(best["val_mae"])},
            "test_quick_during_search": {"r2": float(best["test_r2"]), "mae": float(best["test_mae"])},
            "test_after_refit_on_train_all": {"r2": float(te_r2), "mae": float(te_mae)},
        },
        "grid": {
            "layers_tried": layers_to_try,
            "alphas_tried": [float(r["params"]["alpha"]) for r in ridge_grid],
            "topk": scored_sorted[:50],
        },
        "data": {
            "N_events": int(N),
            "H": int(H),
            "common_layers": common_layers,
            "folders": folders,
            "max_points": int(args.max_points),
            "split": {
                "test_size": float(args.test_size),
                "val_size_in_train": float(args.val_size_in_train),
                "N_train_all": int(len(idx_tr_all)),
                "N_train": int(len(idx_tr)),
                "N_val": int(len(idx_val)),
                "N_test": int(len(idx_te)),
            },
        },
        "wrong_id_filter": {
            "enabled": (not bool(args.disable_wrong_filter)) and bool(wrong_ids),
            "wrong_id_path": (args.wrong_id_path or ""),
            "num_wrong_ids": int(len(wrong_ids)),
            "note": "Exclude hidden_<ID>.pt if ID in wrong_ids; files with non-matching filename are kept.",
        },
        "timestamp": time.time(),
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\n[OK] saved regressor: {joblib_path}")
    print(f"[OK] saved meta     : {meta_path}")


if __name__ == "__main__":
    main()
