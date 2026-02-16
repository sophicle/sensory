"""
Compute alignment from a list of sensory encoder models to all language model runs
in run_id, evaluating only on keys that are shared among all models in that subdir.
"""

import argparse, logging
from pathlib import Path
import pandas as pd

from src.utils import metrics
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def prepare_features(x, q=0.95, exact=False, device=None):
    """Remove outliers then move to the target device."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    x = metrics.remove_outliers(x.float(), q=q, exact=exact)
    return x.to(device)


def load_pt_embeddings(folder, restrict=None):
    out = {}
    for f in Path(folder).glob("*.pt"):
        key = f.stem.removesuffix(".wav")
        if restrict and key not in restrict:
            continue
        # F7 fix: corrupted .pt files should be skipped with a warning,
        # not crash the entire alignment computation for the directory.
        try:
            out[key] = torch.load(f, map_location="cpu", weights_only=True).float()
        except Exception as e:
            logger.warning("Skipping corrupted file %s: %s", f, e)
    return out


def pair(dict1, dict2):
    keys = set(dict1) & set(dict2)
    if not keys:
        raise ValueError("No common keys between the two embedding sets.")
    t1 = torch.stack([dict1[k] for k in keys])
    t2 = torch.stack([dict2[k] for k in keys])
    return t1, t2


def compute_alignment(
    model1_dir,
    model2_dir,
    metric="mutual_knn",
    precise=True,
    topk=10,
    restrict_to_keys=None,
):
    """
    model1_dir : sensory encoder (embeddings ≈ (1, T?, D))
    model2_dir : language model (embeddings ≈ (1, L, T?, D))
    """
    m1_dict = load_pt_embeddings(model1_dir, restrict_to_keys)
    m2_dict = load_pt_embeddings(model2_dir, restrict_to_keys)
    print(
        f"Sensory Encoder loaded {len(m1_dict)} embeddings from {model1_dir}"
        f" and LLM loaded {len(m2_dict)} embeddings from {model2_dir}"
    )

    # sensory encoder
    # NOTE: squeeze(1) is correct here for the upstream embedding shape
    # (1, T, D) -> (T, D). The filtered alignment pipeline in
    # alignment_helpers.py uses iterative squeeze(0) for its different
    # input convention. Both are correct for their respective callers.
    for k, v in m1_dict.items():
        v = v.squeeze(1)
        if v.ndim == 3:
            v = v.mean(dim=1)  # (1, D)
        m1_dict[k] = v

    # language model
    for k, v in m2_dict.items():
        v = v.squeeze(1)
        if v.ndim == 4:
            v = v.mean(dim=2)  # (1, L, D)
        m2_dict[k] = v

    m1_raw, m2_raw = pair(m1_dict, m2_dict)
    m1_raw, m2_raw = m1_raw.squeeze(1), m2_raw.squeeze(1)
    assert len(m1_dict) > 1 and len(m2_dict) > 1, "Need N>1 before stacking!"

    x = prepare_features(m1_raw, exact=precise)  # (N, D)
    y_all = prepare_features(m2_raw, exact=precise)  # (N, L, D)

    rows = []
    kwargs = {"topk": topk} if "knn" in metric else {}

    x = F.normalize(x, p=2, dim=-1)
    for layer in range(y_all.shape[1]):
        y = F.normalize(y_all[:, layer, :], p=2, dim=-1)
        if metric == "mutual_knn":
            score = metrics.AlignmentMetrics.mutual_knn(x, y, **kwargs)
            rows.append({"layer": layer, "score": score, "metric": metric})
        else:
            score = metrics.AlignmentMetrics.measure(metric, x, y, **kwargs)
            rows.append({"layer": layer, "score": score, "metric": metric})

    # mean layer
    y_mean = F.normalize(y_all.mean(dim=1), p=2, dim=-1)
    if metric == "mutual_knn":
        score = metrics.AlignmentMetrics.mutual_knn(x, y_mean, **kwargs)
        rows.append({"layer": "mean", "score": score, "metric": metric})
    else:
        score = metrics.AlignmentMetrics.measure(metric, x, y_mean, **kwargs)
        rows.append({"layer": "mean", "score": score, "metric": metric})

    return rows


# main
def main():
    p = argparse.ArgumentParser("Layer-wise alignment")
    p.add_argument(
        "--run_id",
        required=True,
        help="Folder under runs/ containing the candidate language models",
    )
    p.add_argument(
        "--datasets",
        nargs="+",
        required=True,
        help="Dataset to compare, uses sensory encoders in *_sensory_encoders",
    )
    p.add_argument(
        "--metric",
        default="mutual_knn",
        help="Alignment metric to use (default: mutual_knn)",
    )
    p.add_argument(
        "--all_layers",
        action="store_true",
        help="If set, include all layers (default: only mean layer)",
    )
    args = p.parse_args()

    runs_root = Path("runs")
    lm_root = runs_root / args.run_id
    alignment_dir = lm_root / "alignment"
    alignment_dir.mkdir(parents=True, exist_ok=True)

    # sensory encoder dirs
    se_dirs = []
    for ds in args.datasets:
        se_dir = runs_root / f"{ds}_sensory_encoders"
        if not se_dir.is_dir():
            logger.warning(f"missing {se_dir}")
            continue
        se_dirs.extend([d for d in se_dir.iterdir() if d.is_dir()])
    if not se_dirs:
        raise RuntimeError("No sensory encoders found.")

    # language model dirs
    lm_dirs = [d for d in lm_root.iterdir() if d.is_dir() and d.name != "alignment"]

    rows = []
    for se in se_dirs:
        for lm in lm_dirs:
            logger.info(f"-> sensory_encoder={se.name}  vs  language_model={lm.name}")
            try:
                result = compute_alignment(
                    se, lm, metric=args.metric, restrict_to_keys=None
                )

                if not args.all_layers:
                    result = [r for r in result if r["layer"] == "mean"]

                for r in result:
                    r.update(sensory_encoder=se.name, language_model=lm.name)
                rows.extend(result)

                best = max(result, key=lambda r: r["score"])
                logger.info(f"   best layer={best['layer']} score={best['score']:.4f}")
            except Exception as e:
                logger.warning(f"   failed: {e}")

    out_csv = alignment_dir / "alignment_scores.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    logger.info(f"Saved → {out_csv}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )
    main()
