from afs.source_pack import _concepts


def test_query_returns_expected_result():
    assert _concepts("query") == {"query"}


def test_queries_returns_expected_result():
    assert _concepts("queries") == {"query"}


def test_concepts_returns_expected_set():
    assert _concepts("QueryClasses") == {"query", "class"}
