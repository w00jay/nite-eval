"""Comparators: the normalising form, and the exact form for format checks."""

from nite_engine.compare import approx, contains, eq, get_path, matches, same_set, to_comparator


def test_eq_ignores_case_and_surrounding_whitespace():
    assert eq("Dana")("  dana ")
    assert not eq("Dana")("Danae")


def test_eq_accepts_numeric_strings():
    assert eq(42)("42") and eq("3.50")(3.5) and eq(1200)("1,200")
    assert not eq(1)(True) and not eq(True)(1) and eq(True)(True) and not eq(False)(0)


def test_exact_eq_does_not_normalise():
    assert not eq("Dana", exact=True)("dana") and eq("Dana", exact=True)("Dana")


def test_approx_has_a_tolerance_and_reads_numeric_strings():
    assert approx(0.85, 0.01)("0.847") and not approx(0.85, 0.001)(0.847) and not approx(1, 1)("n/a")


def test_same_set_ignores_order_and_normalises():
    assert same_set(["A", "b"])(["B", " a"]) and not same_set(["a"])(["a", "b"]) and not same_set(["a"])("a")
    assert not same_set(["A"], exact=True)(["a"])


def test_contains_and_matches():
    assert contains("gateway")("The Gateway design") and not contains("gateway", exact=True)("The Gateway design")
    assert matches(r"^pg_\d{4}$")("pg_4417") and not matches(r"^pg_\d{4}$")(4417)


def test_a_literal_becomes_eq_and_paths_read_nested_dicts():
    assert to_comparator("x")(" X ") and to_comparator(lambda v: v is None)(None)
    assert get_path({"a": {"b": 2}}, "a.b") == 2 and get_path({"a": 1}, "a.b") is None


def test_commas_count_only_as_thousands_separators():
    assert not eq(12)("1,2") and not eq(34)("3,4") and not approx(12, 0)("1,2")
    assert eq(1200)("1,200") and eq(1234567)("1,234,567") and not eq(12345)("1,2345")


def test_only_plain_finite_decimals_are_numbers():
    assert not eq("inf")("Infinity") and not eq(1000)("1e3") and not eq(float("inf"))(float("inf"))
    assert not approx(0, 1e9)("nan") and eq("-3.50")(-3.5) and eq("0.5")(0.5)


def test_same_set_compares_as_sets():
    assert same_set(["a"])(["a", "a"]) and same_set(["A", "b"])(["b", "a", "B"]) and not same_set(["a"])(["b"])


BIG_INT = 10**400
BIG_TEXT = "9" * 400


def test_a_number_too_large_for_a_float_is_simply_not_equal():
    assert not eq(5)(BIG_INT) and not eq(5)(BIG_TEXT) and not eq(BIG_TEXT)(5)
    assert not approx(5, 1)(BIG_INT) and not approx(5, 1)(BIG_TEXT)
    assert not same_set([5])([BIG_INT]) and not same_set([5])([BIG_TEXT])
    assert eq(BIG_INT)(BIG_INT) and eq(BIG_TEXT)(BIG_TEXT)  # the same huge value is still itself
