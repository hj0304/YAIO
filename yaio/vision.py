"""사진 속 KBO 선수·구단 유니폼 인식(컴퓨터 비전). 실행: python -m yaio.vision --train

2026 KBO 가이드북(data/raw/rules/2026_가이드북.pdf, 커밋 제외)의 10개 구단 선수단 증명사진에서
1) 구단 유니폼·모자 시각 분류기(10개 구단 확률)와 선수별 시각 특징 색인(ResNet-18 임베딩)을 만들고,
2) 유니폼 등번호 숫자 조각을 읽는 소형 합성곱 신경망(DigitCNN)과 2026 배번부(roster_2026)를 결합해
정면 상반신 사진이나 등번호 사진/힌트에서 후보 선수를 찾고 YAIO의 시즌 WAR·FA 판정 정보를 함께 돌려준다.

원본 사진은 저장하거나 재배포하지 않으며, 학습 결과(data/processed/vision_model.pt, 커밋 제외)에는 특징 벡터와 가중치만 둔다.
"""
from __future__ import annotations

import argparse
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import records
from .rules import RULES_DIR
from .tools import DIR as PROCESSED_DIR, TEAM_ALIASES

MODEL_PATH = PROCESSED_DIR / "vision_model.pt"
BACKBONE = "WinKawaks/vit-tiny-patch16-224"
KBO_10_TEAMS = ("LG", "한화", "SSG", "삼성", "NC", "KT", "롯데", "KIA", "두산", "키움")
_PROFILE_RE = re.compile(r"(?:(?<=[\n\r\t ])(\d{1,3})[ \t]+)?([가-힣A-Za-z][가-힣A-Za-z ·]{0,18}?)\s*\([A-Za-z ,.'-]{2,45}\)")
_RUNTIME_CACHE: dict[str, object] = {}


def spatial_color_histogram(rgb: np.ndarray, bins: int = 8) -> np.ndarray:
    """상단(모자)·중단(얼굴)·하단(유니폼 상의) 세 영역의 정규화 RGB 히스토그램(기준선 특성)."""
    arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    arr = arr[..., :3]
    h = arr.shape[0]
    cuts = [arr[: max(1, int(h * 0.3))], arr[int(h * 0.3): max(2, int(h * 0.7))], arr[int(h * 0.7):]]
    feats = []
    edges = np.linspace(0, 256, bins + 1)
    for band in cuts:
        if band.size == 0:
            feats.append(np.zeros(3 * bins, dtype=np.float32))
            continue
        for ch in range(3):
            hist, _ = np.histogram(band[..., ch], bins=edges)
            total = max(int(hist.sum()), 1)
            feats.append((hist / total).astype(np.float32))
    vec = np.concatenate(feats)
    norm = float(np.linalg.norm(vec)) or 1.0
    return vec / norm


def perturb_image(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """실제 촬영 환경 차이를 흉내 낸 변형(무작위 가장자리 크롭·좌우 반전·밝기/대비 변화)."""
    from PIL import Image

    arr = np.asarray(rgb, dtype=np.uint8)[..., :3]
    h, w, _ = arr.shape
    dy, dx = int(h * rng.uniform(0.04, 0.14)), int(w * rng.uniform(0.04, 0.14))
    cropped = arr[dy: max(dy + 8, h - dy), dx: max(dx + 8, w - dx)]
    if rng.random() < 0.5:
        cropped = cropped[:, ::-1]
    pil = Image.fromarray(cropped).resize((w, h), Image.Resampling.BILINEAR)
    out = np.asarray(pil, dtype=np.float32)
    alpha = float(rng.uniform(0.82, 1.18))
    beta = float(rng.uniform(-18.0, 18.0))
    out = np.clip(out * alpha + beta, 0, 255).astype(np.uint8)
    return out


class SmallUniformCNN(nn.Module):
    """사전학습 없이 64×64 RGB 이미지에서 구단 유니폼을 분류하는 3층 합성곱 신경망."""

    def __init__(self, num_classes: int = len(KBO_10_TEAMS)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.head = nn.Linear(96 * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.net(x).flatten(1)
        return self.head(feat)


class DigitCNN(nn.Module):
    """유니폼 등번호(0~99) 조각(1×32×32 흑백)을 100개 번호(0~99)로 바로 분류하는 소형 CNN."""

    def __init__(self, num_classes: int = 100):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.classifier = nn.Linear(64 * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x).flatten(1))


def render_jersey_number(number: int, size: int = 32, rng: np.random.Generator | None = None) -> np.ndarray:
    """등번호 학습·검증용 합성 유니폼 번호 패치(32×32 float32, 0~1)."""
    from PIL import Image, ImageDraw, ImageFont

    rng = rng or np.random.default_rng(number)
    invert = bool(rng.random() < 0.5)
    bg = int(rng.integers(15, 70)) if invert else int(rng.integers(190, 245))
    fg = int(rng.integers(200, 255)) if invert else int(rng.integers(10, 65))
    canvas = Image.new("L", (64, 64), color=bg)
    draw = ImageDraw.Draw(canvas)
    text = str(int(number))
    font_size = int(rng.integers(26, 36)) if len(text) == 2 else int(rng.integers(32, 42))
    try:
        font = ImageFont.truetype("arialbd.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    ox = (64 - tw) // 2 + int(rng.integers(-4, 5)) - bbox[0]
    oy = (64 - th) // 2 + int(rng.integers(-4, 5)) - bbox[1]
    draw.text((ox, oy), text, fill=fg, font=font)
    angle = float(rng.uniform(-10.0, 10.0))
    canvas = canvas.rotate(angle, fillcolor=bg).resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    noise = rng.normal(0.0, 0.03, size=arr.shape).astype(np.float32)
    return np.clip(arr + noise, 0.0, 1.0)


def train_digit_cnn(samples_per_number: int = 24, epochs: int = 12, seed: int = 42) -> tuple[DigitCNN, float]:
    """0~99 등번호 합성 패치로 DigitCNN을 학습하고 검증 정확도를 돌려준다."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for num in range(100):
        for _ in range(samples_per_number):
            xs.append(render_jersey_number(num, size=32, rng=rng))
            ys.append(num)
    x_tensor = torch.tensor(np.array(xs)[:, None, :, :], dtype=torch.float32)
    y_tensor = torch.tensor(ys, dtype=torch.long)
    perm = torch.randperm(len(y_tensor), generator=torch.Generator().manual_seed(seed))
    split = int(len(perm) * 0.85)
    tr_idx, va_idx = perm[:split], perm[split:]

    torch.manual_seed(seed)
    model = DigitCNN(100)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    model.train()
    for _ in range(epochs):
        shuf = tr_idx[torch.randperm(len(tr_idx))]
        for start in range(0, len(shuf), 64):
            batch = shuf[start: start + 64]
            opt.zero_grad()
            loss = F.cross_entropy(model(x_tensor[batch]), y_tensor[batch])
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        preds = model(x_tensor[va_idx]).argmax(dim=1)
        val_acc = float((preds == y_tensor[va_idx]).float().mean().item())
    return model, val_acc


def extract_guidebook_portraits(folder: Path = RULES_DIR, scale: float = 2.0) -> list[dict]:
    """2026 가이드북에서 10개 구단 선수·코치 증명사진 RGB 배열과 (team, name, number, role) 라벨을 뽑는다."""
    import pypdfium2
    import pypdfium2.raw as pdfium

    pdf_path = Path(folder) / "2026_가이드북.pdf"
    if not pdf_path.exists():
        return []
    roster = records.extract_roster(folder)
    roster_10 = roster[roster.team.isin(KBO_10_TEAMS)]
    by_team_name = {(row.team, row.name): (str(row.number), row.role) for row in roster_10.itertuples()}

    samples, current_team = [], ""
    with pypdfium2.PdfDocument(pdf_path) as pdf:
        for page_idx in range(len(pdf)):
            page = pdf[page_idx]
            tp = page.get_textpage()
            full_text = tp.get_text_range()
            for key, label in records.GUIDEBOOK_TEAMS.items():
                if key in full_text:
                    current_team = label
                    break
            if current_team not in KBO_10_TEAMS or ("배번" in full_text and "성명" in full_text):
                continue
            if page_idx + 1 >= 266:  # 퓨처스 일정·상무·심판·외국인 일람 제외
                break

            img_objs = []
            for obj in page.get_objects(filter=[pdfium.FPDF_PAGEOBJ_IMAGE]):
                pw, ph = obj.get_px_size()
                if 70 <= pw <= 165 and 95 <= ph <= 210:
                    img_objs.append(obj.get_bounds())
            if not img_objs:
                continue

            anchors = []
            for m in _PROFILE_RE.finditer(full_text):
                person = records._normalize_person(m.group(2))
                inline_num = m.group(1) or ""
                try:
                    cl, cb, cr, ct = tp.get_charbox(m.start(2))
                    anchors.append((person, inline_num, (cl + cr) / 2.0, cb))
                except Exception:
                    continue
            if not anchors:
                continue

            pw_pt, ph_pt = page.get_size()
            rendered = page.render(scale=scale, rev_byteorder=True).to_numpy()[..., :3]
            rh, rw, _ = rendered.shape
            used_names = set()
            for left, bottom, right, top in sorted(img_objs, key=lambda b: (-b[3], b[0])):
                cx = (left + right) / 2.0
                # 가이드북 프로필에서 성명은 증명사진 바로 위(top + 8pt 부근, 같은 열 x)에 놓인다
                best_name, best_inline_num, best_dist = "", "", 1e9
                for person, inline_num, ax, abottom in anchors:
                    if person in used_names:
                        continue
                    dist = float(np.hypot(ax - cx, abottom - (top + 8.5)))
                    if dist < best_dist and dist < 65.0:
                        best_dist = dist
                        best_name = person
                        best_inline_num = inline_num
                x0 = max(0, min(rw - 1, int(round(left * scale))))
                x1 = max(x0 + 1, min(rw, int(round(right * scale))))
                y0 = max(0, min(rh - 1, int(round((ph_pt - top) * scale))))
                y1 = max(y0 + 1, min(rh, int(round((ph_pt - bottom) * scale))))
                crop = rendered[y0:y1, x0:x1].copy()
                if crop.shape[0] < 20 or crop.shape[1] < 20:
                    continue
                if best_name:
                    used_names.add(best_name)
                number, role = by_team_name.get((current_team, best_name), ("", ""))
                number = number or best_inline_num
                samples.append({
                    "team": current_team,
                    "name": best_name or f"{current_team}_선수",
                    "number": number,
                    "role": role,
                    "page": page_idx + 1,
                    "image": crop,
                })
    return samples


def _make_logreg(c_val: float = 10.0, max_iter: int = 1000):
    import inspect
    from sklearn.linear_model import LogisticRegression

    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return LogisticRegression(alpha=1.0 / c_val, max_iter=max_iter)
    return LogisticRegression(C=c_val, max_iter=max_iter)


def encode_backbone(images: list[np.ndarray], model_name: str = BACKBONE, batch_size: int = 32) -> np.ndarray:
    """Hugging Face 사전학습 비전 백본(ResNet-18 또는 ViT)으로 L2 정규화 특징 벡터를 뽑는다."""
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel

    cache_key = f"backbone:{model_name}"
    if cache_key not in _RUNTIME_CACHE:
        processor = AutoImageProcessor.from_pretrained(model_name)
        try:
            backbone = AutoModel.from_pretrained(model_name, add_pooling_layer=False)
        except TypeError:
            backbone = AutoModel.from_pretrained(model_name)
        backbone.eval()
        _RUNTIME_CACHE[cache_key] = (processor, backbone)
    processor, backbone = _RUNTIME_CACHE[cache_key]

    feats = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            pils = [Image.fromarray(np.asarray(img, dtype=np.uint8)[..., :3]) for img in images[start: start + batch_size]]
            inputs = processor(images=pils, return_tensors="pt")
            out = backbone(**inputs)
            if out.last_hidden_state.ndim == 3:
                pooled = out.last_hidden_state[:, 0]
            elif hasattr(out, "pooler_output") and out.pooler_output is not None:
                pooled = out.pooler_output.flatten(1)
            else:
                pooled = out.last_hidden_state.mean(dim=(-2, -1))
            pooled = F.normalize(pooled.float(), p=2, dim=1)
            feats.append(pooled.cpu().numpy())
    return np.vstack(feats) if feats else np.zeros((0, 512), dtype=np.float32)


def train_and_save(folder: Path = RULES_DIR, out_path: Path = MODEL_PATH) -> dict:
    """가이드북 사진에서 백본 임베딩 + 변형 증강 구단 로지스틱 분류기 + 등번호 DigitCNN을 학습해 저장한다."""
    samples = extract_guidebook_portraits(folder)
    if not samples:
        raise FileNotFoundError("2026_가이드북.pdf에서 선수 증명사진을 찾지 못했다.")
    clean_imgs = [s["image"] for s in samples]
    rng = np.random.default_rng(2026)
    pert_imgs = [perturb_image(img, rng) for img in clean_imgs]
    embeddings = encode_backbone(clean_imgs, model_name=BACKBONE)
    pert_embeddings = encode_backbone(pert_imgs, model_name=BACKBONE)
    teams = sorted(set(s["team"] for s in samples))
    team_to_idx = {t: i for i, t in enumerate(teams)}
    y = np.array([team_to_idx[s["team"]] for s in samples])

    clf = _make_logreg(c_val=10.0, max_iter=1000)
    clf.fit(np.vstack([embeddings, pert_embeddings]), np.concatenate([y, y]))
    digit_cnn, digit_acc = train_digit_cnn()

    meta = [{"team": s["team"], "name": s["name"], "number": s["number"], "role": s["role"], "page": s["page"]} for s in samples]
    payload = {
        "backbone": BACKBONE,
        "teams": teams,
        "coef": torch.tensor(clf.coef_, dtype=torch.float32),
        "intercept": torch.tensor(clf.intercept_, dtype=torch.float32),
        "embeddings": torch.tensor(embeddings, dtype=torch.float32),
        "meta": meta,
        "digit_state": digit_cnn.state_dict(),
        "digit_val_acc": digit_acc,
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    _RUNTIME_CACHE.pop(f"bundle:{out_path}", None)
    return {"portraits": len(samples), "teams": len(teams), "digit_val_acc": round(digit_acc, 4), "path": str(out_path)}


def _load_bundle(model_path: Path = MODEL_PATH) -> dict | None:
    key = f"bundle:{model_path}"
    if key not in _RUNTIME_CACHE:
        if not Path(model_path).exists():
            return None
        _RUNTIME_CACHE[key] = torch.load(model_path, map_location="cpu", weights_only=False)
    return _RUNTIME_CACHE[key]


def _player_card(name: str, processed_dir: Path = PROCESSED_DIR) -> dict:
    """식별된 선수가 YAIO 가치/FA 표에 있으면 최근 시즌 WAR과 FA 계약 판정을 붙여 돌려준다."""
    from . import tools

    old_dir = tools.DIR
    try:
        tools.DIR = Path(processed_dir)
        card = {}
        fa = tools.fa_contract(name)
        if "계약" in fa and fa["계약"]:
            latest = fa["계약"][0]
            card["최근 FA"] = {k: latest[k] for k in ("FA 시장", "결과", "계약", "판정", "적정 금액", "예상 계약", "다음 시즌 예측 WAR") if k in latest}
        val = tools.player_value(name)
        if "시즌별 가치" in val and val["시즌별 가치"]:
            card["최근 기록 가치"] = val["시즌별 가치"][-1]
        return card
    except Exception:
        return {}
    finally:
        tools.DIR = old_dir


def predict_digit_crop(rgb: np.ndarray, bundle: dict) -> list[dict]:
    """등번호 클로즈업 이미지에서 DigitCNN으로 상위 번호 3개를 추정한다."""
    from PIL import Image

    cnn = DigitCNN(100)
    cnn.load_state_dict(bundle["digit_state"])
    cnn.eval()
    gray = Image.fromarray(np.asarray(rgb, dtype=np.uint8)[..., :3]).convert("L").resize((32, 32), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    x = torch.tensor(arr[None, None, :, :], dtype=torch.float32)
    with torch.no_grad():
        probs = F.softmax(cnn(x)[0], dim=0).numpy()
    top_idx = (-probs).argsort()[:3]
    return [{"배번": str(int(idx)), "확률": f"{probs[idx]:.0%}"} for idx in top_idx]


def identify(image_input, back_number: str | None = None, team_hint: str | None = None,
             mode: str = "portrait", top: int = 5, model_path: Path = MODEL_PATH,
             processed_dir: Path = PROCESSED_DIR) -> dict:
    """업로드된 선수 사진(bytes / PIL / RGB ndarray)에서 구단 유니폼과 후보 선수를 식별한다."""
    from PIL import Image

    if isinstance(image_input, (bytes, bytearray)):
        rgb = np.asarray(Image.open(io.BytesIO(image_input)).convert("RGB"), dtype=np.uint8)
    elif isinstance(image_input, Image.Image):
        rgb = np.asarray(image_input.convert("RGB"), dtype=np.uint8)
    else:
        rgb = np.asarray(image_input, dtype=np.uint8)[..., :3]

    bundle = _load_bundle(model_path)
    if bundle is None:
        return {"결과": "학습된 비전 모델(vision_model.pt)이 없다. python -m yaio.vision --train을 먼저 실행한다."}

    vec = encode_backbone([rgb], model_name=bundle["backbone"])[0]
    logits = (bundle["coef"].numpy() @ vec) + bundle["intercept"].numpy()
    logits -= logits.max()
    team_probs = np.exp(logits) / np.exp(logits).sum()
    teams = bundle["teams"]
    prob_by_team = dict(zip(teams, team_probs.tolist()))

    hint_team = ""
    if team_hint and str(team_hint).strip():
        raw_t = str(team_hint).strip()
        hint_team = TEAM_ALIASES.get(raw_t, raw_t)

    digit_preds = []
    wanted_num = str(back_number).strip().rstrip("번") if back_number is not None and str(back_number).strip() != "" else ""
    if mode == "jersey" and not wanted_num:
        digit_preds = predict_digit_crop(rgb, bundle)
        if digit_preds:
            wanted_num = digit_preds[0]["배번"]

    sims = (bundle["embeddings"].numpy() @ vec)
    candidates = []
    for idx, meta in enumerate(bundle["meta"]):
        t_prob = prob_by_team.get(meta["team"], 0.1)
        if hint_team and meta["team"].upper() != hint_team.upper():
            continue
        if wanted_num and str(meta["number"]) != wanted_num:
            continue
        # 시각 코사인 유사도(0.75)와 구단 유니폼 확률(0.25)을 결합한다
        combined = 0.75 * float(sims[idx]) + 0.25 * float(t_prob)
        candidates.append({
            "구단": meta["team"],
            "배번": str(meta["number"]) or "-",
            "위치": meta["role"] or "-",
            "선수": meta["name"],
            "시각 유사도": f"{sims[idx]:.2f}",
            "종합 점수": round(combined, 4),
        })

    # 가이드북 증명사진 외의 배번부 선수(배번만 일치하는 경우)도 후보가 비면 채워 준다
    if not candidates and wanted_num:
        roster = records.extract_roster()
        hits = records.lookup_roster(roster, team=hint_team or None, number=wanted_num)
        for h in hits:
            t_prob = prob_by_team.get(h["구단"], 0.1)
            candidates.append({
                "구단": h["구단"], "배번": h["배번"], "위치": h["위치"], "선수": h["성명"],
                "시각 유사도": "-", "종합 점수": round(t_prob, 4),
            })

    candidates.sort(key=lambda r: -r["종합 점수"])
    top_candidates = []
    seen = set()
    for item in candidates:
        key = (item["구단"], item["선수"], item["배번"])
        if key in seen:
            continue
        seen.add(key)
        entry = {k: v for k, v in item.items() if k != "종합 점수"}
        entry["일치 점수"] = f"{item['종합 점수']:.2f}"
        top_candidates.append(entry)
        if len(top_candidates) >= top:
            break

    top_teams = [
        {"구단": teams[i], "확률": f"{team_probs[i]:.0%}"}
        for i in (-team_probs).argsort()[:3]
    ]
    linked_card = _player_card(top_candidates[0]["선수"], processed_dir=processed_dir) if top_candidates else {}
    backbone_tag = "ViT-Tiny" if "vit" in str(bundle.get("backbone", "")).lower() else "ResNet-18"
    out = {
        "출처": f"YAIO 선수·유니폼 비전 인식({backbone_tag} + 2026 가이드북 배번부)",
        "유니폼 구단 예측": top_teams,
        "후보 선수": top_candidates,
        "설명": "2026 가이드북의 정면 상반신 사진을 기준으로 유니폼·모자 특징과 시각 임베딩을 비교한 결과다. "
                "경기 중 원거리·측면 사진에서는 구단이나 등번호 힌트를 함께 주면 배번부 결합으로 정확도가 높아진다.",
    }
    if digit_preds:
        out["등번호 CNN 추정"] = digit_preds
    if linked_card:
        out["1순위 선수 YAIO 분석"] = linked_card
    return out


def main():
    parser = argparse.ArgumentParser(description="YAIO 선수·유니폼 비전 모델 학습 및 사진 식별")
    parser.add_argument("--train", action="store_true", help="2026 가이드북 사진으로 비전 모델을 학습해 저장")
    parser.add_argument("image", nargs="?", help="식별할 이미지 파일 경로")
    parser.add_argument("--number", default="", help="등번호 힌트(선택)")
    parser.add_argument("--team", default="", help="구단 힌트(선택)")
    args = parser.parse_args()
    if args.train:
        info = train_and_save()
        print(f"학습 완료: 선수 사진 {info['portraits']}장({info['teams']}개 구단) · 등번호 CNN 검증 정확도 {info['digit_val_acc']:.1%} → {info['path']}")
    if args.image:
        data = Path(args.image).read_bytes()
        print(identify(data, back_number=args.number or None, team_hint=args.team or None))


if __name__ == "__main__":
    main()
