from pathlib import Path
from src.utils import normalize_whitespace, parse_filename_metadata


def test_normalize_collapses_runs_of_spaces():
    assert normalize_whitespace("a    b\t\tc") == "a b c"


def test_normalize_strips_trailing_whitespace_before_newline():
    assert normalize_whitespace("line1   \nline2") == "line1\nline2"


def test_normalize_collapses_excess_blank_lines():
    assert normalize_whitespace("a\n\n\n\nb") == "a\n\nb"


def test_normalize_preserves_paragraph_break():
    assert normalize_whitespace("para1\n\npara2") == "para1\n\npara2"


def test_parse_filename_admin_guide():
    p = Path("latest_administration-guide_101010_aws-integration-automated.md")
    meta = parse_filename_metadata(p)
    assert meta == {
        "category": "administration-guide",
        "doc_id": "101010",
        "slug": "aws-integration-automated",
    }


def test_parse_filename_policies():
    p = Path("latest_lacework-forticnapp-policies_42_some-policy.md")
    meta = parse_filename_metadata(p)
    assert meta["category"] == "lacework-forticnapp-policies"
    assert meta["doc_id"] == "42"
    assert meta["slug"] == "some-policy"


def test_parse_filename_unknown_pattern():
    p = Path("not-a-doc.md")
    meta = parse_filename_metadata(p)
    assert meta["category"] == "unknown"
    assert meta["slug"] == "not-a-doc"
