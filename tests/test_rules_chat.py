"""규정 챗봇 테스트. 모델과 API는 부르지 않고 프롬프트와 키 읽기만 확인한다."""
import pytest

from yaio import rules_chat
from yaio.rules import Chunk


def test_rules_prompt_puts_article_names_before_question():
    chunks = [Chunk("KBO 규약 제9조", "KBO 규약", "보상", 1, 40, "제9조 [보상] 구단은 보상한다."), Chunk("야구규칙 5.09", "야구규칙", "아웃", 2, 90, "타자는 아웃된다.")]
    prompt = rules_chat.rules_prompt(chunks, "보상은 누가 해요?")
    assert prompt.startswith("규정:\n[KBO 규약 제9조 보상]\n제9조 [보상] 구단은 보상한다.\n\n[야구규칙 5.09 아웃]\n타자는 아웃된다.")
    assert prompt.endswith("질문: 보상은 누가 해요?")


def test_api_key_reads_env_file_and_prefers_environment(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text('OTHER=1\nTEST_RULES_KEY="from-file"\n', encoding="utf-8")
    monkeypatch.setattr(rules_chat, "ROOT", tmp_path)
    monkeypatch.delenv("TEST_RULES_KEY", raising=False)
    assert rules_chat.api_key("") == ""
    assert rules_chat.api_key("TEST_RULES_KEY") == "from-file"
    monkeypatch.setenv("TEST_RULES_KEY", "from-env")
    assert rules_chat.api_key("TEST_RULES_KEY") == "from-env"
    with pytest.raises(SystemExit):
        rules_chat.api_key("MISSING_RULES_KEY")
