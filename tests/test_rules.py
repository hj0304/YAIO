"""규정집 나누기 테스트. PDF는 커밋하지 않으므로 지어낸 문장으로 확인한다."""
from yaio.rules import MAX_CHARS, _heading, _split_long, join_lines


def test_join_lines_rejoins_words_and_keeps_items():
    text = "제9조 [보상] ① 선수가 다음에 해\r\n당하는 경우 보상한\r\n다. 단, 예외를 둔다.\r\n② 다음 항\r\n[2020.1.21 ➜ 2025.1.21 개정]"
    assert join_lines(text) == "제9조 [보상] ① 선수가 다음에 해당하는 경우 보상한다. 단, 예외를 둔다.\n② 다음 항"


def test_join_lines_keeps_lettered_list():
    assert join_lines("가. 신청서\n나. 사본\n다. 증명원").split("\n") == ["가. 신청서", "나. 사본", "다. 증명원"]


def test_heading_ignores_references_at_line_start():
    assert _heading("제10조 [계약] 구단은", "KBO 규약", (9, 0)) == ((10, 0), "제10조", "계약")
    assert _heading("제3조 [정의]에 따라", "KBO 규약", (9, 0)) is None
    assert _heading("5.09⒟ 참조)", "야구규칙", (5, 8)) is None
    assert _heading("5.09 아웃", "야구규칙", (5, 8)) == ((5, 9), "5.09", "아웃")


def test_split_long_breaks_only_between_lines():
    lines = [f"{i}. " + "가" * 300 for i in range(1, 7)]
    parts = _split_long("\n".join(lines))
    assert len(parts) > 1 and all(len(part) <= MAX_CHARS for part in parts)
    assert "\n".join(parts).split("\n") == lines
