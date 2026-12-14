import numpy as np
import pytest

from probe import side_effects as se


def test_arm_conditions_skip_empty_and_duplicate_arms():
    arms = {"a": [[14, 1]], "a_copy": [[14, 1]], "empty": [], "b": [[15, 2]]}
    assert se.arm_conditions(arms) == ["base", "a_zero", "a_flip", "b_zero", "b_flip", "p50c"]
    assert list(se.distinct_arms(arms)) == ["a", "b"]


def test_pick_math_excludes_and_is_fixed():
    rows = [{"id": f"m{i}"} for i in range(50)]
    excl = {f"m{i}" for i in range(10)}
    a = se.pick_math(rows, excl, 20, seed=101)
    assert len(a) == 20 and len({r["id"] for r in a}) == 20
    assert not excl & {r["id"] for r in a}
    assert a == se.pick_math(rows, excl, 20, seed=101)


def test_signflip_detects_shift_and_not_noise():
    rng = np.random.default_rng(0)
    assert se.signflip_p(rng.normal(0.5, 0.1, 50), n_perm=2000) < 0.01
    assert se.signflip_p(rng.normal(0.0, 1.0, 50), n_perm=2000) > 0.05
    assert se.signflip_p(np.zeros(10), n_perm=100) == 1.0      # no difference at all


def test_perm_diff_detects_difference():
    rng = np.random.default_rng(1)
    assert se.perm_diff_p(rng.normal(1, 0.2, 40), rng.normal(0, 0.2, 40), n_perm=2000) < 0.01
    assert se.perm_diff_p(rng.normal(0, 1, 40), rng.normal(0, 1, 40), n_perm=2000) > 0.05


def test_mcnemar_exact():
    assert se.mcnemar_p([True] * 5, [True] * 5) == 1.0
    # 10 discordant pairs all one way: p = 2 * 0.5^10
    a = [True] * 10 + [False] * 5
    b = [False] * 10 + [False] * 5
    assert se.mcnemar_p(a, b) == pytest.approx(2 / 1024)
    # balanced discordance
    assert se.mcnemar_p([True, False] * 4, [False, True] * 4) == 1.0


def test_length_batches_never_mix_lengths_and_cover_everything():
    seqs = [[0] * n for n in (3, 5, 3, 5, 5, 7)]
    batches = list(se.length_batches(seqs, max_tokens=10, max_batch=64))
    assert sorted(i for b in batches for i in b) == list(range(6))
    for b in batches:
        assert len({len(seqs[i]) for i in b}) == 1
        assert len(b) * len(seqs[b[0]]) <= 10 or len(b) == 1


def test_plain_grade_reads_last_boxed():
    pytest.importorskip("math_verify")
    assert se.plain_grade("so \\boxed{3} no wait \\boxed{4}", "4")
    assert not se.plain_grade("the answer is 4", "4")
