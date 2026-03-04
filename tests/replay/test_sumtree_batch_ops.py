import numpy as np

from mlsnake.replay import SumTree


def test_sumtree_get_prefix_indices_matches_scalar():
    # Small tree to keep the test deterministic and fast.
    cap = 16
    tree = SumTree(capacity=cap)

    # Set strictly positive priorities so total > 0.
    rng = np.random.default_rng(123)
    pri = rng.random(cap, dtype=np.float32) + 0.1
    for i in range(cap):
        tree.update(i, float(pri[i]))

    total = float(tree.total)
    assert total > 0.0

    masses = (rng.random(200, dtype=np.float32) * np.nextafter(total, 0.0)).astype(np.float32)
    idx_vec = tree.get_prefix_indices(masses)

    idx_ref = np.array([tree.get_prefix_index(float(m)) for m in masses], dtype=np.int64)
    assert np.array_equal(idx_vec, idx_ref)


def test_sumtree_update_batch_matches_sequential_total():
    cap = 32
    tree_a = SumTree(capacity=cap)
    tree_b = SumTree(capacity=cap)

    # Initialize both with the same values.
    init = np.linspace(0.1, 1.0, cap, dtype=np.float32)
    for i in range(cap):
        tree_a.update(i, float(init[i]))
        tree_b.update(i, float(init[i]))

    # Update a subset of leaves (unique indices).
    idxs = np.array([0, 3, 7, 11, 20, 31], dtype=np.int64)
    new_vals = np.array([0.5, 0.2, 1.5, 0.9, 0.05, 2.0], dtype=np.float32)

    for i, v in zip(idxs, new_vals):
        tree_a.update(int(i), float(v))
    tree_b.update_batch(idxs, new_vals)

    # Total should match exactly (float32 arithmetic, but same operations).
    assert np.isclose(tree_a.total, tree_b.total, rtol=0.0, atol=1e-6)
