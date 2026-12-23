"""구단 유니폼·선수 시각 인식 모델 비교 실험. 실행: python experiments/vision_models.py

2026 KBO 가이드북에서 추출한 10개 구단 선수단 상반신 사진(~900여 장)으로 네 가지 컴퓨터 비전 방법을
5겹 층화 교차 검증(원본 평가 + 무작위 크롭·반전·밝기 변형 평가)으로 견준다.
1. 영역별 색상 히스토그램(모자·얼굴·유니폼 상의 RGB 분포) + 로지스틱 회귀 (기준선)
2. 처음부터 학습한 3층 합성곱 신경망 (SmallUniformCNN)
3. ImageNet 사전학습 CNN 전이학습 (microsoft/resnet-18 + 로지스틱 회귀)
4. ImageNet 사전학습 Vision Transformer 전이학습 (WinKawaks/vit-tiny-patch16-224 + 로지스틱 회귀)

결과는 data/processed/vision_report.csv로 저장해 파이프라인 보고서와 모델 성적표에 싣는다.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from yaio import vision

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "processed" / "vision_report.csv"


def _resize_tensor(images: list[np.ndarray], size: int = 64) -> torch.Tensor:
    arrs = []
    for img in images:
        pil = Image.fromarray(np.asarray(img, dtype=np.uint8)[..., :3]).resize((size, size), Image.Resampling.BILINEAR)
        arr = np.asarray(pil, dtype=np.float32).transpose(2, 0, 1) / 255.0
        arrs.append((arr - 0.5) / 0.5)
    return torch.tensor(np.array(arrs), dtype=torch.float32)


def eval_linear_features(x_clean: np.ndarray, x_pert: np.ndarray, y: np.ndarray, splits, c_val: float = 10.0,
                         x_aug_train: np.ndarray | None = None) -> tuple[float, float, float, float, int]:
    clean_preds, pert_preds, trues = [], [], []
    n_classes = len(np.unique(y))
    for tr, va in splits:
        clf = vision._make_logreg(c_val=c_val, max_iter=1000)
        if x_aug_train is not None:
            clf.fit(np.vstack([x_clean[tr], x_aug_train[tr]]), np.concatenate([y[tr], y[tr]]))
        else:
            clf.fit(x_clean[tr], y[tr])
        clean_preds.append(clf.predict(x_clean[va]))
        pert_preds.append(clf.predict(x_pert[va]))
        trues.append(y[va])
    yt = np.concatenate(trues)
    yc = np.concatenate(clean_preds)
    yp = np.concatenate(pert_preds)
    trained_params = (x_clean.shape[1] + 1) * n_classes
    return (
        float(accuracy_score(yt, yc)),
        float(f1_score(yt, yc, average="macro")),
        float(accuracy_score(yt, yp)),
        float(f1_score(yt, yp, average="macro")),
        trained_params,
    )


def eval_scratch_cnn(clean_imgs: list[np.ndarray], pert_imgs: list[np.ndarray], y: np.ndarray, splits, epochs: int = 16) -> tuple[float, float, float, float, int]:
    x_clean = _resize_tensor(clean_imgs, 64)
    x_pert = _resize_tensor(pert_imgs, 64)
    y_t = torch.tensor(y, dtype=torch.long)
    n_classes = len(np.unique(y))
    clean_preds, pert_preds, trues = [], [], []
    param_count = 0

    for fold_i, (tr, va) in enumerate(splits):
        torch.manual_seed(42 + fold_i)
        model = vision.SmallUniformCNN(num_classes=n_classes)
        param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-3)
        tr_t = torch.tensor(tr, dtype=torch.long)
        model.train()
        for _ in range(epochs):
            perm = tr_t[torch.randperm(len(tr_t))]
            for s in range(0, len(perm), 32):
                idx = perm[s: s + 32]
                batch = x_clean[idx]
                if torch.rand(1).item() < 0.5:
                    batch = torch.flip(batch, dims=[3])
                opt.zero_grad()
                loss = F.cross_entropy(model(batch), y_t[idx])
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            clean_preds.append(model(x_clean[va]).argmax(dim=1).numpy())
            pert_preds.append(model(x_pert[va]).argmax(dim=1).numpy())
            trues.append(y[va])

    yt = np.concatenate(trues)
    yc = np.concatenate(clean_preds)
    yp = np.concatenate(pert_preds)
    return (
        float(accuracy_score(yt, yc)),
        float(f1_score(yt, yc, average="macro")),
        float(accuracy_score(yt, yp)),
        float(f1_score(yt, yp, average="macro")),
        param_count,
    )


def main():
    t0 = time.time()
    samples = vision.extract_guidebook_portraits()
    if not samples:
        raise SystemExit("2026_가이드북.pdf가 없어 비전 실험을 실행할 수 없다.")
    teams = sorted(set(s["team"] for s in samples))
    team_to_idx = {t: i for i, t in enumerate(teams)}
    y = np.array([team_to_idx[s["team"]] for s in samples])
    clean_imgs = [s["image"] for s in samples]
    rng = np.random.default_rng(2026)
    pert_imgs = [vision.perturb_image(img, rng) for img in clean_imgs]
    print(f"추출한 선수단 사진: {len(samples)}장 · {len(teams)}개 구단 ({time.time() - t0:.1f}초)")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(skf.split(clean_imgs, y))
    rows = []

    # 1. 영역별 색상 히스토그램 기준선
    ts = time.time()
    h_clean = np.array([vision.spatial_color_histogram(img) for img in clean_imgs])
    h_pert = np.array([vision.spatial_color_histogram(img) for img in pert_imgs])
    acc, f1, p_acc, p_f1, params = eval_linear_features(h_clean, h_pert, y, splits, c_val=20.0)
    rows.append({"method": "color_hist", "label": "영역별 색상 히스토그램 + 로지스틱 회귀(기준선)",
                 "samples": len(samples), "parameters": params, "cv_acc": acc, "cv_f1": f1,
                 "perturbed_acc": p_acc, "perturbed_f1": p_f1, "seconds": round(time.time() - ts, 1)})
    print(f"색상 히스토그램: 원본 {acc:.1%}(F1 {f1:.3f}) · 변형 {p_acc:.1%}(F1 {p_f1:.3f})")

    # 2. 처음부터 학습한 3층 CNN
    ts = time.time()
    acc, f1, p_acc, p_f1, params = eval_scratch_cnn(clean_imgs, pert_imgs, y, splits)
    rows.append({"method": "small_cnn", "label": "직접 학습한 3층 CNN (64×64)",
                 "samples": len(samples), "parameters": params, "cv_acc": acc, "cv_f1": f1,
                 "perturbed_acc": p_acc, "perturbed_f1": p_f1, "seconds": round(time.time() - ts, 1)})
    print(f"직접 학습 CNN:   원본 {acc:.1%}(F1 {f1:.3f}) · 변형 {p_acc:.1%}(F1 {p_f1:.3f})")

    # 3. 사전학습 ResNet-18 전이학습
    ts = time.time()
    r_clean = vision.encode_backbone(clean_imgs, "microsoft/resnet-18")
    r_pert = vision.encode_backbone(pert_imgs, "microsoft/resnet-18")
    acc, f1, p_acc, p_f1, params = eval_linear_features(r_clean, r_pert, y, splits, c_val=10.0)
    rows.append({"method": "resnet18", "label": "사전학습 CNN 전이학습 (ResNet-18, 얼림 + 선형 분류기)",
                 "samples": len(samples), "parameters": params, "cv_acc": acc, "cv_f1": f1,
                 "perturbed_acc": p_acc, "perturbed_f1": p_f1, "seconds": round(time.time() - ts, 1)})
    print(f"ResNet-18:       원본 {acc:.1%}(F1 {f1:.3f}) · 변형 {p_acc:.1%}(F1 {p_f1:.3f})")

    # 4. 사전학습 ViT-Tiny 전이학습
    ts = time.time()
    v_clean = vision.encode_backbone(clean_imgs, "WinKawaks/vit-tiny-patch16-224")
    v_pert = vision.encode_backbone(pert_imgs, "WinKawaks/vit-tiny-patch16-224")
    acc, f1, p_acc, p_f1, params = eval_linear_features(v_clean, v_pert, y, splits, c_val=10.0)
    rows.append({"method": "vit_tiny", "label": "사전학습 ViT 전이학습 (ViT-Tiny, 얼림 + 선형 분류기)",
                 "samples": len(samples), "parameters": params, "cv_acc": acc, "cv_f1": f1,
                 "perturbed_acc": p_acc, "perturbed_f1": p_f1, "seconds": round(time.time() - ts, 1)})
    print(f"ViT-Tiny:        원본 {acc:.1%}(F1 {f1:.3f}) · 변형 {p_acc:.1%}(F1 {p_f1:.3f})")

    # 5. 사전학습 ViT-Tiny + 변형 증강 학습(훈련 폴드에만 독립 변형 추가)
    ts = time.time()
    rng_aug = np.random.default_rng(77)
    aug_imgs = [vision.perturb_image(img, rng_aug) for img in clean_imgs]
    v_aug = vision.encode_backbone(aug_imgs, "WinKawaks/vit-tiny-patch16-224")
    acc, f1, p_acc, p_f1, params = eval_linear_features(v_clean, v_pert, y, splits, c_val=10.0, x_aug_train=v_aug)
    rows.append({"method": "vit_tiny_aug", "label": "사전학습 ViT + 변형 증강 학습 (ViT-Tiny, 최종 채택)",
                 "samples": len(samples), "parameters": params, "cv_acc": acc, "cv_f1": f1,
                 "perturbed_acc": p_acc, "perturbed_f1": p_f1, "seconds": round(time.time() - ts, 1)})
    print(f"ViT-Tiny(증강):  원본 {acc:.1%}(F1 {f1:.3f}) · 변형 {p_acc:.1%}(F1 {p_f1:.3f})")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"결과를 {OUT.relative_to(ROOT)}에 저장했다")


if __name__ == "__main__":
    main()
