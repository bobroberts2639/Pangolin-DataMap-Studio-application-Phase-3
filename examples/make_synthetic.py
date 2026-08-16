"""Generate a small synthetic embeddings dataset with themed text metadata.

Creates well-separated Gaussian blobs in 32-D, each blob assigned a topic
vocabulary so c-TF-IDF labeling produces recognizable cluster names.
Writes embeddings.npy + metadata.csv next to this script (or to --out).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TOPICS = {
    "astronomy": ["telescope", "galaxy", "nebula", "orbit", "supernova",
                  "asteroid", "cosmology", "planet"],
    "cooking": ["recipe", "saute", "braise", "seasoning", "skillet",
                "marinade", "simmer", "garlic"],
    "cycling": ["peloton", "derailleur", "cadence", "sprint", "climb",
                "handlebar", "gravel", "crankset"],
    "finance": ["dividend", "portfolio", "equity", "hedge", "liquidity",
                "arbitrage", "yield", "valuation"],
}


def make_synthetic(
    n_per_cluster: int = 60,
    n_dims: int = 32,
    seed: int = 7,
) -> tuple[np.ndarray, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    names = list(TOPICS)
    centers = rng.normal(0.0, 8.0, size=(len(names), n_dims))

    rows, blocks = [], []
    for k, name in enumerate(names):
        blocks.append(centers[k] + rng.normal(0.0, 1.0, size=(n_per_cluster, n_dims)))
        vocab = TOPICS[name]
        for i in range(n_per_cluster):
            words = rng.choice(vocab, size=5, replace=True)
            rows.append(
                {
                    "id": f"{name}-{i:03d}",
                    "topic": name,
                    "text": " ".join(words),
                }
            )

    embeddings = np.vstack(blocks).astype(np.float32)
    metadata = pd.DataFrame(rows)

    order = rng.permutation(len(metadata))  # shuffle so clusters aren't contiguous
    return embeddings[order], metadata.iloc[order].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--n-per-cluster", type=int, default=60)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    emb, meta = make_synthetic(n_per_cluster=args.n_per_cluster, seed=args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "embeddings.npy", emb)
    meta.to_csv(args.out / "metadata.csv", index=False)
    print(f"Wrote {emb.shape} embeddings and {len(meta)} metadata rows to {args.out}")


if __name__ == "__main__":
    main()
