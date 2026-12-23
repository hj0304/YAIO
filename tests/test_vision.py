"""선수·유니폼 비전 모듈(색상 히스토그램, 소형 CNN, 등번호 DigitCNN, 식별 흐름) 단위 테스트."""
import numpy as np
import torch

from yaio import vision


def test_spatial_color_histogram_and_perturbation_shapes():
    img = np.zeros((80, 60, 3), dtype=np.uint8)
    img[:24, :, 0] = 220  # 빨간 모자
    img[56:, :, 2] = 200  # 파란 상의
    hist = vision.spatial_color_histogram(img, bins=8)
    assert hist.shape == (72,) and np.isclose(np.linalg.norm(hist), 1.0)
    pert = vision.perturb_image(img, np.random.default_rng(7))
    assert pert.shape == img.shape and pert.dtype == np.uint8


def test_small_uniform_cnn_and_digit_cnn_forward():
    ucnn = vision.SmallUniformCNN(num_classes=10)
    out = ucnn(torch.randn(4, 3, 64, 64))
    assert out.shape == (4, 10)

    patch = vision.render_jersey_number(27, size=32)
    assert patch.shape == (32, 32) and 0.0 <= patch.min() <= patch.max() <= 1.0
    dcnn = vision.DigitCNN(100)
    dout = dcnn(torch.tensor(patch[None, None, :, :], dtype=torch.float32))
    assert dout.shape == (1, 100)


def test_identify_with_fake_bundle_and_back_number_filter(tmp_path, monkeypatch, processed):
    # 네트워크나 대용량 백본 없이 가짜 8차원 임베딩으로 식별·필터링·YAIO 카드 연결을 검증한다
    monkeypatch.setattr(vision, "encode_backbone", lambda imgs, model_name="": np.tile(np.eye(1, 8, 0, dtype=np.float32), (len(imgs), 1)))
    dcnn = vision.DigitCNN(100)
    bundle = {
        "backbone": "fake",
        "teams": ["LG", "삼성"],
        "coef": torch.tensor([[2.0] + [0.0] * 7, [-1.0] + [0.0] * 7], dtype=torch.float32),
        "intercept": torch.tensor([0.0, 0.0], dtype=torch.float32),
        "embeddings": torch.tensor([[1.0] + [0.0] * 7, [0.9, 0.435] + [0.0] * 6, [0.2, 0.98] + [0.0] * 6], dtype=torch.float32),
        "meta": [
            {"team": "LG", "name": "선수0", "number": "27", "role": "포수", "page": 12},
            {"team": "LG", "name": "홍창기", "number": "51", "role": "외야수", "page": 12},
            {"team": "삼성", "name": "원태인", "number": "18", "role": "투수", "page": 89},
        ],
        "digit_state": dcnn.state_dict(),
    }
    model_file = tmp_path / "vision_model.pt"
    torch.save(bundle, model_file)

    dummy_img = np.zeros((48, 48, 3), dtype=np.uint8)
    res = vision.identify(dummy_img, model_path=model_file, processed_dir=processed)
    assert res["유니폼 구단 예측"][0]["구단"] == "LG"
    assert res["후보 선수"][0]["선수"] == "선수0"
    assert "1순위 선수 YAIO 분석" in res  # 가짜 리그의 '선수0' 기록과 연결됨

    filtered = vision.identify(dummy_img, back_number="51", team_hint="엘지", model_path=model_file, processed_dir=processed)
    assert len(filtered["후보 선수"]) == 1 and filtered["후보 선수"][0]["선수"] == "홍창기"

    missing = vision.identify(dummy_img, model_path=tmp_path / "missing.pt", processed_dir=processed)
    assert "없다" in missing["결과"]
