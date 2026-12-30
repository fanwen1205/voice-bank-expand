"""Exact one-to-many search with bounded score blocks. No new-to-new comparison."""
import numpy as np
from .index import flagged, signature


def search(new, banks, cfg):
    if any(i.key != new.key for i in banks):
        raise ValueError("模型或预处理版本不同，禁止混用声纹索引")
    all_refs = [r for bank in banks for r in bank.rows]
    refs = [r for r in all_refs if "index" in r]
    hashes = {r["sha256"]: r for r in all_refs if "sha256" in r}
    bad = [r for r in all_refs if flagged(r, cfg)]
    context = signature([new.key, all_refs, cfg.review, cfg.duplicate, cfg.consistency])
    matrix = np.concatenate([b.vectors for b in banks], axis=0) if refs else np.empty((0, 256))
    results = []
    for row in new.rows:
        digest = row.get("sha256")
        exact = hashes.get(digest)
        hits = []
        if "index" in row and refs:
            query = new.vectors[row["index"]]
            scores = np.clip(matrix @ query, -1., 1.)
            # Include all ties at cutoff for deterministic top-k even on duplicate files.
            k = min(len(refs), cfg.top_k)
            cutoff = float(np.partition(scores, len(refs)-k)[-k])
            minimum = cutoff if cfg.review is None else min(cutoff, cfg.review)
            ids = np.flatnonzero(scores >= minimum)
            ids = ids[np.argsort(-scores[ids], kind="stable")]
            hits = [(refs[i], float(scores[i])) for rank, i in enumerate(ids)
                    if rank < k or (cfg.review is not None and scores[i] >= cfg.review)]
        best = hits[0][1] if hits else None
        if exact:
            status = "exact"
        elif flagged(row, cfg):
            status = "invalid"
        elif bad:
            status = "incomplete"
        elif best is not None and cfg.duplicate is not None and best >= cfg.duplicate:
            status = "suspected"
        elif not refs:
            status = "empty_bank"
        elif cfg.review is None:
            status = "unrated"
        elif best >= cfg.review:
            status = "review"
        else:
            status = "passed"
        results.append(dict(row=row, best=best, exact=exact, status=status, hits=hits,
                            token=signature([context, row, status])))
    return results
