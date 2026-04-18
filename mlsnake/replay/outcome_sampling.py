"""Pure helpers for outcome-stratified replay sampling."""

from __future__ import annotations


OUTCOME_BUCKET_CODES = (1, 2, 3)


def normalize_outcome_shares(
    hit_wall_share: float,
    hit_self_share: float,
    starvation_share: float,
) -> dict[int, float]:
    """Normalize outcome bucket shares onto the three fatal outcome codes."""

    raw = {
        1: max(0.0, float(hit_wall_share)),
        2: max(0.0, float(hit_self_share)),
        3: max(0.0, float(starvation_share)),
    }
    total = sum(raw.values())
    if total <= 0.0:
        return {code: 0.0 for code in OUTCOME_BUCKET_CODES}
    return {code: raw[code] / total for code in OUTCOME_BUCKET_CODES}


def allocate_outcome_counts(
    batch_size: int,
    replay_fraction: float,
    shares: dict[int, float],
) -> tuple[int, dict[int, int]]:
    """Split one batch into global PER draws plus per-outcome quotas."""

    total = int(max(0, batch_size))
    stratified = int(round(total * max(0.0, min(1.0, float(replay_fraction)))))
    if total <= 0 or stratified <= 0:
        return total, {code: 0 for code in OUTCOME_BUCKET_CODES}

    normalized = {code: max(0.0, float(shares.get(code, 0.0))) for code in OUTCOME_BUCKET_CODES}
    share_total = sum(normalized.values())
    if share_total <= 0.0:
        return total, {code: 0 for code in OUTCOME_BUCKET_CODES}

    normalized = {code: normalized[code] / share_total for code in OUTCOME_BUCKET_CODES}
    exact = {code: stratified * normalized[code] for code in OUTCOME_BUCKET_CODES}
    counts = {code: int(exact[code]) for code in OUTCOME_BUCKET_CODES}
    remainder = int(stratified - sum(counts.values()))
    order = sorted(
        OUTCOME_BUCKET_CODES,
        key=lambda code: (exact[code] - counts[code], normalized[code], -code),
        reverse=True,
    )
    for code in order[:remainder]:
        counts[code] += 1
    global_count = int(total - sum(counts.values()))
    return global_count, counts


__all__ = ["OUTCOME_BUCKET_CODES", "allocate_outcome_counts", "normalize_outcome_shares"]
