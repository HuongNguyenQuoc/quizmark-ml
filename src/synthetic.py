"""Sinh dữ liệu GIẢ đúng định dạng app xuất ra.

Dùng để chạy thử notebook trước khi có dữ liệu thật và để kiểm thử code.
KHÔNG đưa model train từ dữ liệu giả vào app.
"""
from __future__ import annotations

import csv
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

from .data import LabelOverrides


def _line(img, p1, p2, tone, thickness=2):
    cv2.line(img, p1, p2, int(tone), thickness, cv2.LINE_AA)


def make_cell(
    kind: str,
    rng: np.random.Generator,
    w: int,
    h: int,
    shape: str | None = None,
    normalized_bg: bool = False,
) -> np.ndarray:
    """Một ô giả v2: hỗ trợ ô tròn / bầu dục / vuông + tô đậm & bút chì 2B nhạt + tẩy/gạch X thực tế."""
    bg = int(rng.integers(236, 250)) if normalized_bg else int(rng.integers(165, 248))
    img = np.full((h, w), bg, np.uint8)
    cx = int(round(w / 2 + rng.uniform(-1.5, 1.5)))
    cy = int(round(h / 2 + rng.uniform(-1.5, 1.5)))
    r = int(min(w, h) * 0.38)
    ring = int(max(0, bg - rng.uniform(65, 130)))

    if shape is None:
        shape = rng.choice(["circle", "circle", "circle", "oval", "square"])

    if shape == "square":
        cv2.rectangle(img, (cx - r, cy - r), (cx + r, cy + r), ring, 1, lineType=cv2.LINE_AA)
    elif shape == "oval":
        rx = max(3, int(r * rng.uniform(1.05, 1.22)))
        ry = max(3, int(r * rng.uniform(0.76, 0.92)))
        cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, ring, 1, lineType=cv2.LINE_AA)
    else:
        cv2.circle(img, (cx, cy), r, ring, 1, lineType=cv2.LINE_AA)

    if rng.random() < 0.72:  # chữ A/B/C/D hoặc chữ số 0-9 in mờ trong ô
        ch = "ABCD0123456789"[int(rng.integers(14))]
        cv2.putText(
            img,
            ch,
            (cx - r // 2, cy + r // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.28, r / 23.0),
            ring,
            1,
            cv2.LINE_AA,
        )

    if kind == "filled":
        # 40% mô phỏng bút chì 2B nhạt ngoài đời thật (độ tương phản chỉ 22..65 mức xám so với nền giấy),
        # 60% mô phỏng bút chì đậm / bút bi đen (độ tương phản 70..220 mức xám).
        if rng.random() < 0.40:
            delta = rng.uniform(22, 65)
            tone = int(max(30, bg - delta))
            fill_r = int(r * rng.uniform(0.76, 0.98))
            if shape == "square":
                cv2.rectangle(img, (cx - fill_r, cy - fill_r), (cx + fill_r, cy + fill_r), tone, -1, lineType=cv2.LINE_AA)
            else:
                cv2.circle(img, (cx, cy), fill_r, tone, -1, lineType=cv2.LINE_AA)
            # Thêm vân chì nhẹ dạng nét gạch song song bên trong ô
            for _ in range(int(rng.integers(4, 9))):
                ox1, oy1 = int(cx + rng.uniform(-fill_r, fill_r) * 0.7), int(cy + rng.uniform(-fill_r, fill_r) * 0.7)
                ox2, oy2 = int(cx + rng.uniform(-fill_r, fill_r) * 0.7), int(cy + rng.uniform(-fill_r, fill_r) * 0.7)
                _line(img, (ox1, oy1), (ox2, oy2), max(15, tone - rng.uniform(4, 18)), 1)
        else:
            tone = int(max(10, bg - rng.uniform(75, 225)))
            fill_r = int(r * rng.uniform(0.72, 1.0))
            if shape == "square":
                cv2.rectangle(img, (cx - fill_r, cy - fill_r), (cx + fill_r, cy + fill_r), tone, -1, lineType=cv2.LINE_AA)
            else:
                cv2.circle(img, (cx, cy), fill_r, tone, -1, lineType=cv2.LINE_AA)
    elif kind == "erased":
        mode = rng.random()
        if mode < 0.45:  # gạch chéo X sắc nét (rất phổ biến trên phiếu thật & bộ Afifi)
            d, tone = int(r * rng.uniform(0.85, 1.15)), int(max(15, bg - rng.uniform(80, 180)))
            thick = int(rng.integers(1, 3))
            _line(img, (cx - d, cy - d), (cx + d, cy + d), tone, thick)
            _line(img, (cx - d, cy + d), (cx + d, cy - d), tone, thick)
        elif mode < 0.80:  # tẩy cục tẩy: để lại viền nhòe lệch + vệt chà sáng giữa tâm
            smudge_tone = int(bg - rng.uniform(12, 32))
            cv2.ellipse(
                img,
                (cx + int(rng.integers(-2, 3)), cy + int(rng.integers(-2, 3))),
                (int(r * 1.15), int(r * 0.85)),
                float(rng.uniform(0, 180)),
                0,
                360,
                smudge_tone,
                -1,
                lineType=cv2.LINE_AA,
            )
            # Cục tẩy chà sáng phần giữa tâm ô
            cv2.circle(img, (cx, cy), max(2, int(r * rng.uniform(0.45, 0.72))), int(bg - rng.uniform(2, 10)), -1, lineType=cv2.LINE_AA)
            for _ in range(int(rng.integers(3, 6))):
                p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
                p2 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
                _line(img, p1, p2, bg - rng.uniform(0, 10), 2)
        else:  # gạch ngang 1 nét hoặc chấm lệch
            d, tone = int(r * 1.1), int(max(20, bg - rng.uniform(70, 160)))
            _line(img, (cx - d, cy), (cx + d, cy), tone, 2)

    out = img.astype(np.float32)
    if not normalized_bg:
        out += np.linspace(-1, 1, w)[None, :] * rng.uniform(-18, 18)  # ánh sáng không đều
    out += rng.normal(0, rng.uniform(1.0, 5.5), out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def _simulated_threshold_label(kind: str, rng: np.random.Generator) -> str:
    """Giả lập lỗi của ngưỡng 50% cũ: bỏ sót ô tô nhạt, nhận nhầm ô tẩy/gạch là tô."""
    if kind == "filled":
        return "empty" if rng.random() < 0.08 else "filled"
    if kind == "erased":
        return "filled" if rng.random() < 0.35 else "empty"
    return "filled" if rng.random() < 0.003 else "empty"


def make_synthetic_zip(out_dir, n_sheets: int = 16, seed: int = 0) -> dict[str, str]:
    """Tạo out_dir/bubble_dataset_synthetic.zip (đúng định dạng app) + synthetic_truth.csv.
    Trả về {tên file: nhãn đúng}."""
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    truth: dict[str, str] = {}

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "bubble_dataset"
        for label in ("empty", "filled"):
            (root / label).mkdir(parents=True)

        def save(sheet_id, template, region, position, option, kind, w, h):
            name = f"{sheet_id}_t{template}_{region}_{position}_{option}.png"
            auto = _simulated_threshold_label(kind, rng)
            cv2.imwrite(str(root / auto / name), make_cell(kind, rng, w, h))
            truth[name] = kind

        for s in range(n_sheets):
            sheet_id = f"991231-{s:06d}-syn{seed}"
            template = int(rng.integers(1, 6))
            w, h = int(rng.integers(28, 42)), int(rng.integers(28, 42))
            for col in range(6):  # SBD: 6 cột x 10 hàng, mỗi cột tô 1 ô
                digit = int(rng.integers(10))
                for row in range(10):
                    save(sheet_id, template, "sbd", f"c{col}", str(row), "filled" if row == digit else "empty", w, h)
            for q in range(1, int(rng.integers(20, 41)) + 1):
                chosen = int(rng.integers(4)) if rng.random() < 0.9 else -1  # 10% bỏ trống
                changed = int(rng.integers(4)) if rng.random() < 0.15 else -1  # đổi ý: tẩy/gạch 1 ô khác
                for c, opt in enumerate("ABCD"):
                    kind = "filled" if c == chosen else ("erased" if c == changed else "empty")
                    save(sheet_id, template, "ans", f"q{q}", opt, kind, w, h)

        zip_path = out_dir / "bubble_dataset_synthetic.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(root.rglob("*.png")):
                zf.write(f, f.relative_to(Path(tmp)).as_posix())

    with (out_dir / "synthetic_truth.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label"])
        writer.writerows(sorted(truth.items()))
    return truth


def apply_truth(overrides: LabelOverrides, truth: dict[str, str]) -> int:
    """Giả lập việc 'đã kiểm tra xong nhãn': ghi nhãn đúng của dữ liệu giả vào overrides."""
    by_label: dict[str, list[str]] = {}
    for name, label in truth.items():
        by_label.setdefault(label, []).append(name)
    return sum(overrides.set_many(names, label) for label, names in by_label.items())
