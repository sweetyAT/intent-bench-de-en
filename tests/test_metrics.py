from intent_bench.metrics import accuracy, macro_f1, mcnemar


def test_accuracy():
    assert accuracy(["a", "b", "c", "d"], ["a", "b", "x", "d"]) == 0.75


def test_macro_f1_perfect():
    assert macro_f1(["a", "b", "a"], ["a", "b", "a"]) == 1.0


def test_mcnemar_counts_only_disagreements():
    en = [True, True, True, False, True]
    de = [True, False, False, False, True]
    result = mcnemar(en, de)
    assert result["a_only_correct"] == 2
    assert result["b_only_correct"] == 0


def test_mcnemar_identical_systems_is_not_significant():
    same = [True, False, True]
    assert mcnemar(same, same)["p_value"] == 1.0


def test_mcnemar_big_one_sided_difference_is_significant():
    en = [True] * 50
    de = [False] * 50
    assert mcnemar(en, de)["p_value"] < 0.001
