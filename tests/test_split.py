import pytest

from langchain_opami._split import MAX_CHARS, OpamiProtectError, split_text
from langchain_opami.middleware import MAX_CHARS as MIDDLEWARE_MAX_CHARS


def rejoin(pairs: list[tuple[str, str]]) -> str:
    return "".join(p + s for p, s in pairs)


def test_limit_is_reexported_by_the_middleware():
    assert MIDDLEWARE_MAX_CHARS == MAX_CHARS == 20_000


def test_exactly_the_limit_is_one_piece():
    text = "a" * (MAX_CHARS // 2) + " " + "b" * (MAX_CHARS // 2 - 1)
    assert len(text) == MAX_CHARS
    assert split_text(text) == [(text, "")]


def test_rejoin_invariant():
    text = ("word " * 3_000 + "\n") * 5
    pairs = split_text(text)
    assert len(pairs) > 1
    assert rejoin(pairs) == text
    assert all(len(p) <= MAX_CHARS for p, _ in pairs)


def test_blank_line_beats_line_break_beats_space():
    blank = "a" * 5_000 + "\n\n" + "b" * 5_000 + "\n" + "c " * 5_000
    pairs = split_text(blank + "d" * 5_000)
    assert pairs[0][1] == "\n\n" or "\n\n" in [s for _, s in pairs]
    assert pairs[0] == ("a" * 5_000, "\n\n")

    newline = "a" * 5_000 + "\n" + "b " * 7_000 + "c" * 2_000
    assert split_text(newline)[0] == ("a" * 5_000, "\n")

    space = "ab " * 7_000
    pairs = split_text(space)
    assert pairs[0][1] == " " and not pairs[0][0].endswith(" ")


def test_crlf_blank_line_and_tab_separators_are_kept():
    text = "a" * 10_000 + "\r\n \r\n" + "b" * 15_000
    assert split_text(text)[0] == ("a" * 10_000, "\r\n \r\n")
    tabbed = "a" * 10_000 + "\t\t" + "b" * 15_000
    assert split_text(tabbed)[0] == ("a" * 10_000, "\t\t")
    assert rejoin(split_text(text)) == text
    assert rejoin(split_text(tabbed)) == tabbed


def test_cut_exactly_at_the_limit():
    text = "a" * MAX_CHARS + " " + "b" * 10
    assert split_text(text) == [("a" * MAX_CHARS, " "), ("b" * 10, "")]


def test_leading_whitespace_gives_an_empty_first_piece():
    text = " " + "a" * 10 + " " + "b" * (MAX_CHARS - 5)
    pairs = split_text("\n\n" + "a" * MAX_CHARS + " tail")
    assert pairs[0] == ("", "\n\n")
    assert rejoin(pairs) == "\n\n" + "a" * MAX_CHARS + " tail"
    assert rejoin(split_text(text)) == text


def test_unsplittable_run_raises_a_fixed_message():
    with pytest.raises(OpamiProtectError) as err:
        split_text("z" * (MAX_CHARS + 1))
    assert "z" not in str(err.value) and "20,001" not in str(err.value)
    assert str(err.value).startswith("A message text has more than 20,000 characters")
