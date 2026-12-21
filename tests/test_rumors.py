import pandas as pd
import pytest

from yaio import rumors


@pytest.mark.parametrize("title, label", [
    ("[오피셜] 가나구단, 홍길동과 4년 총액 50억 원 FA 계약", "official"),
    ("KBO, FA 승인 선수 20명 공시", "official"),
    ("홍길동, 4년 50억원에 가나구단 잔류", "official"),
    ("\"금액 제시했다\" 가나구단 단장, 홍길동과 두 번째 만남", "sourced"),
    ("[단독] 가나구단, 홍길동에 4년 제안", "sourced"),
    ("FA 최대어 홍길동, 어디로 갈까", "speculation"),
    ("홍길동 가나구단행 유력", "speculation"),
    ("[일문일답] 홍길동 \"우승이 목표\"", "mention"),
    ("홍길동이 돌아본 지난 시즌", "mention"),
])
def test_keyword_label_follows_rule_order(title, label):
    assert rumors.keyword_label(title) == label


def test_load_labeled_reads_the_file(tmp_path):
    (tmp_path / "rumors").mkdir()
    rows = pd.DataFrame({"title": ["가", "나"], "label": ["official", "mention"], "period": "2024-2027", "press": "", "url": ""})
    rows.to_csv(tmp_path / rumors.LABELED_FILE, index=False, encoding="utf-8-sig")
    loaded = rumors.load_labeled(tmp_path)
    assert loaded.title.tolist() == ["가", "나"] and set(loaded.label) <= set(rumors.LABELS) and set(rumors.NAMES) == set(rumors.LABELS)


def test_grade_falls_back_to_keyword_rules_without_a_trained_model(tmp_path, monkeypatch):
    monkeypatch.setattr(rumors, "MODEL_DIR", tmp_path)
    graded = rumors.grade(["[오피셜] 가나구단, 홍길동과 FA 계약", " ", "홍길동 가나구단행 유력"])
    assert graded["기사"] == [{"제목": "[오피셜] 가나구단, 홍길동과 FA 계약", "등급": "공식 발표"}, {"제목": "홍길동 가나구단행 유력", "등급": "기자 관측"}]
    assert "키워드 규칙" in graded["방법"]


def test_grade_uses_the_trained_model_when_it_is_saved(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text("{}")
    monkeypatch.setattr(rumors, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(rumors, "_saved", lambda: ("토크나이저", "모델"))
    monkeypatch.setattr(rumors, "predict", lambda tokenizer, model, titles: ["sourced"] * len(titles))
    graded = rumors.grade(["가나구단, 홍길동에 4년 제안"])
    assert graded["기사"] == [{"제목": "가나구단, 홍길동에 4년 제안", "등급": "당사자발 구체 보도"}] and rumors.ENCODER in graded["방법"]
