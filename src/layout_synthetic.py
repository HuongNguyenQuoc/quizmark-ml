"""Bộ sinh phiếu trắc nghiệm đa bố cục tự động (Procedural Multi-Layout Generator)
cho YOLO11n Layout Detector (4 lớp: sheet, answer_block, sbd_grid, exam_code_grid)
và đồng thời trích xuất ô cắt đã chuẩn hóa ánh sáng nền giấy cho BubbleNet v2.

Thiết kế bao phủ các bố cục ngoài 5 mẫu sẵn của app QuizMark:
- Số câu: 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 75, 80, 100
- Chia 1, 2, 3 hoặc 4 khối cột đáp án (answer_block)
- Hình dáng ô: tròn (circle), bầu dục (oval), vuông (square)
- Vùng thông tin đầu trang: lưới tô 0-9 (sbd_grid 4..8 cột + exam_code_grid 2..4 cột)
  HOẶC khung chữ in/viết tay (không sinh nhãn sbd_grid/exam_code_grid để tránh nhận nhầm)
- Mô phỏng chụp điện thoại ngoài đời thật: nền bàn tối/gỗ/sáng, xoay & méo phối cảnh 3D,
  ánh sáng yếu, bóng đổ chéo, tô bút chì 2B nhạt, tẩy nhòe, gạch chéo X, nhiễu cảm biến & JPEG.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .config import LAYOUT_CLASSES, LAYOUT_CLASS_TO_ID
from .data import normalize_illumination

QUESTION_COUNTS = (10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 75, 80, 100)


@dataclass
class BoxSpec:
    cls_id: int
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class CellSpec:
    cx: float
    cy: float
    radius: float
    label: str  # "empty" | "filled" | "erased"


def _draw_mark(
    canvas: np.ndarray,
    cx: int,
    cy: int,
    r: int,
    shape: str,
    kind: str,
    paper_tone: int,
    pencil_mode: str,
    rng: np.random.Generator,
    inner_text: str = "",
) -> None:
    ring_tone = int(max(15, paper_tone - rng.uniform(95, 165)))
    thick = 1 if r <= 12 else 2

    if shape == "square":
        cv2.rectangle(canvas, (cx - r, cy - r), (cx + r, cy + r), (ring_tone,) * 3, thick, cv2.LINE_AA)
    elif shape == "oval":
        cv2.ellipse(
            canvas,
            (cx, cy),
            (max(3, int(r * 1.15)), max(3, int(r * 0.80))),
            0,
            0,
            360,
            (ring_tone,) * 3,
            thick,
            cv2.LINE_AA,
        )
    else:
        cv2.circle(canvas, (cx, cy), r, (ring_tone,) * 3, thick, cv2.LINE_AA)

    if inner_text and r >= 8:
        font_scale = max(0.24, r / 26.0)
        text_tone = int(min(220, ring_tone + 35))
        cv2.putText(
            canvas,
            inner_text,
            (cx - int(r * 0.42), cy + int(r * 0.36)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (text_tone,) * 3,
            1,
            cv2.LINE_AA,
        )

    if kind == "filled":
        if pencil_mode == "faint_pencil":
            # Mô phỏng bút chì 2B tô nhạt giống ảnh chụp thực tế (độ tương phản 24..60 mức xám)
            delta = rng.uniform(24, 60)
            tone = int(max(35, paper_tone - delta))
            tint = (tone, tone + int(rng.integers(-3, 4)), tone + int(rng.integers(-3, 4)))
        elif pencil_mode == "blue_pen":
            # Bút bi xanh trên phiếu thực tế
            b = int(rng.uniform(110, 175))
            g = int(rng.uniform(45, 95))
            rr = int(rng.uniform(20, 65))
            tint = (b, g, rr)
        else:
            # Bút chì đậm hoặc bút mực đen
            tone = int(max(12, paper_tone - rng.uniform(100, 210)))
            tint = (tone, tone, tone)

        fill_r = max(2, int(r * rng.uniform(0.76, 0.96)))
        ox = int(rng.integers(-1, 2))
        oy = int(rng.integers(-1, 2))
        if shape == "square":
            cv2.rectangle(
                canvas,
                (cx + ox - fill_r, cy + oy - fill_r),
                (cx + ox + fill_r, cy + oy + fill_r),
                tint,
                -1,
                cv2.LINE_AA,
            )
        elif shape == "oval":
            cv2.ellipse(
                canvas,
                (cx + ox, cy + oy),
                (max(2, int(fill_r * 1.1)), max(2, int(fill_r * 0.78))),
                0,
                0,
                360,
                tint,
                -1,
                cv2.LINE_AA,
            )
        else:
            cv2.circle(canvas, (cx + ox, cy + oy), fill_r, tint, -1, cv2.LINE_AA)

    elif kind == "erased":
        if rng.random() < 0.50:
            # Gạch chéo X rõ
            d = max(3, int(r * rng.uniform(0.85, 1.12)))
            t = int(max(20, paper_tone - rng.uniform(90, 180)))
            cv2.line(canvas, (cx - d, cy - d), (cx + d, cy + d), (t,) * 3, max(1, thick), cv2.LINE_AA)
            cv2.line(canvas, (cx - d, cy + d), (cx + d, cy - d), (t,) * 3, max(1, thick), cv2.LINE_AA)
        else:
            # Tẩy cục tẩy: vệt xám loang + phần giữa sáng hơn
            smudge = int(paper_tone - rng.uniform(14, 34))
            cv2.ellipse(
                canvas,
                (cx + int(rng.integers(-2, 3)), cy + int(rng.integers(-2, 3))),
                (int(r * 1.15), int(r * 0.85)),
                float(rng.uniform(0, 180)),
                0,
                360,
                (smudge,) * 3,
                -1,
                cv2.LINE_AA,
            )
            center_bright = int(paper_tone - rng.uniform(2, 10))
            cv2.circle(canvas, (cx, cy), max(2, int(r * 0.58)), (center_bright,) * 3, -1, cv2.LINE_AA)


def _choose_block_split(q_count: int, rng: np.random.Generator) -> list[int]:
    """Chia q_count câu thành 1..4 cột ngẫu nhiên hợp lý."""
    if q_count <= 15:
        n_cols = int(rng.choice([1, 2]))
    elif q_count <= 35:
        n_cols = int(rng.choice([2, 2, 3]))
    elif q_count <= 60:
        n_cols = int(rng.choice([2, 3, 4]))
    else:
        n_cols = int(rng.choice([3, 4, 4]))

    base = math.ceil(q_count / n_cols)
    blocks = []
    rem = q_count
    while rem > 0:
        take = min(base, rem)
        blocks.append(take)
        rem -= take
    return blocks


def _make_background(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Nền bàn học: bàn tối, bàn gỗ nâu, bàn xám hoặc gạch sáng."""
    style = rng.choice(["dark_desk", "wood_desk", "gray_desk", "bright_desk"])
    if style == "dark_desk":
        base = rng.integers(22, 65, size=3)
    elif style == "wood_desk":
        base = np.array([rng.integers(55, 95), rng.integers(85, 130), rng.integers(120, 170)])
    elif style == "gray_desk":
        v = rng.integers(95, 165)
        base = np.array([v, v, v])
    else:
        v = rng.integers(175, 225)
        base = np.array([v, v, v])

    bg = np.full((h, w, 3), base, dtype=np.float32)
    # Thêm vân/nhiễu nền nhẹ
    grad = np.linspace(-18, 18, w, dtype=np.float32)[None, :, None]
    bg += grad * rng.uniform(-1.0, 1.0)
    noise = rng.normal(0, rng.uniform(3, 10), size=(h // 4, w // 4, 3)).astype(np.float32)
    bg += cv2.resize(noise, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(bg, 0, 255).astype(np.uint8)


def _transform_box(box: BoxSpec, H: np.ndarray, img_w: int, img_h: int) -> Optional[BoxSpec]:
    pts = np.array(
        [[box.x1, box.y1], [box.x2, box.y1], [box.x2, box.y2], [box.x1, box.y2]],
        dtype=np.float32,
    ).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
    x1 = float(np.clip(warped[:, 0].min(), 0, img_w - 1))
    y1 = float(np.clip(warped[:, 1].min(), 0, img_h - 1))
    x2 = float(np.clip(warped[:, 0].max(), 0, img_w - 1))
    y2 = float(np.clip(warped[:, 1].max(), 0, img_h - 1))
    if (x2 - x1) < 12 or (y2 - y1) < 12:
        return None
    return BoxSpec(box.cls_id, x1, y1, x2, y2)


def _transform_point(x: float, y: float, H: np.ndarray) -> tuple[float, float]:
    pt = np.array([[[x, y]]], dtype=np.float32)
    out = cv2.perspectiveTransform(pt, H)[0, 0]
    return float(out[0]), float(out[1])


def render_synthetic_sheet(
    rng: np.random.Generator,
    out_w: int = 960,
    out_h: int = 1280,
) -> tuple[np.ndarray, list[BoxSpec], list[CellSpec]]:
    """Sinh 1 ảnh phiếu đa bố cục + danh sách bounding box 4 lớp + danh sách tâm ô cắt."""
    paper_w, paper_h = 900, 1260
    paper_tone = int(rng.integers(212, 250))
    paper = np.full((paper_h, paper_w, 3), paper_tone, dtype=np.uint8)
    # Hơi ngả vàng/xanh giấy in thật
    paper[:, :, 0] = np.clip(paper[:, :, 0].astype(np.int32) + int(rng.integers(-6, 5)), 0, 255)
    paper[:, :, 2] = np.clip(paper[:, :, 2].astype(np.int32) + int(rng.integers(-4, 7)), 0, 255)

    shape = str(rng.choice(["circle", "circle", "circle", "oval", "square"]))
    pencil_mode = str(rng.choice(["faint_pencil", "faint_pencil", "dark_pencil", "dark_pencil", "blue_pen"]))
    show_inner_text = bool(rng.random() < 0.78)
    draw_block_border = bool(rng.random() < 0.60)
    draw_corner_markers = bool(rng.random() < 0.35)
    has_digit_grids = bool(rng.random() < 0.72)

    q_count = int(rng.choice(QUESTION_COUNTS))
    block_rows = _choose_block_split(q_count, rng)
    n_blocks = len(block_rows)
    max_rows = max(block_rows)

    ink = (int(max(15, paper_tone - 175)),) * 3
    if draw_corner_markers:
        ms = int(rng.integers(20, 34))
        for mx, my in [(28, 36), (paper_w - 28 - ms, 36), (28, paper_h - 36 - ms), (paper_w - 28 - ms, paper_h - 36 - ms)]:
            cv2.rectangle(paper, (mx, my), (mx + ms, my + ms), ink, -1)

    # Tiêu đề phiếu
    title = str(rng.choice([
        "PHIEU TRA LOI TRAC NGHIEM",
        "MULTIPLE CHOICE ANSWER SHEET",
        "BAI KIEM TRA TRAC NGHIEM",
        "OMR EXAM SHEET",
    ]))
    cv2.putText(paper, title, (170, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.95, ink, 2, cv2.LINE_AA)
    cv2.putText(paper, "Ho ten: ..........................   Lop: ........", (76, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.62, ink, 1, cv2.LINE_AA)

    boxes: list[BoxSpec] = [BoxSpec(LAYOUT_CLASS_TO_ID["sheet"], 0.0, 0.0, float(paper_w), float(paper_h))]
    cells: list[CellSpec] = []

    header_bottom_y = 140
    if has_digit_grids:
        # Sinh lưới tô 0-9 cho SBD (4..8 cột) và Mã đề (2..4 cột)
        sbd_cols = int(rng.integers(4, 9))
        code_cols = int(rng.integers(2, 5))
        grid_r = int(rng.integers(9, 13))
        dx = int(grid_r * rng.uniform(2.35, 2.85))
        dy = int(grid_r * rng.uniform(2.35, 2.75))

        sbd_w = sbd_cols * dx
        code_w = code_cols * dx
        gap = int(rng.integers(40, 95))
        total_top_w = sbd_w + gap + code_w
        start_x = max(70, (paper_w - total_top_w) // 2 + int(rng.integers(-35, 36)))
        top_y = int(rng.integers(145, 195))

        # SBD grid
        cv2.putText(paper, "SO BAO DANH", (start_x, top_y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.56, ink, 1, cv2.LINE_AA)
        sbd_y0 = top_y + 24
        for col in range(sbd_cols):
            cx = start_x + col * dx + dx // 2
            cv2.rectangle(paper, (cx - dx // 2 + 2, top_y), (cx + dx // 2 - 2, top_y + 20), ink, 1)
            chosen = int(rng.integers(0, 10))
            erased = int(rng.integers(0, 10)) if rng.random() < 0.08 else -1
            for row in range(10):
                cy = sbd_y0 + row * dy + dy // 2
                kind = "filled" if row == chosen else ("erased" if row == erased else "empty")
                _draw_mark(
                    paper, cx, cy, grid_r, shape, kind, paper_tone, pencil_mode, rng,
                    inner_text=str(row) if show_inner_text else "",
                )
                cells.append(CellSpec(float(cx), float(cy), float(grid_r), kind))
        sbd_x1 = start_x + 2
        sbd_y1 = sbd_y0 + 2
        sbd_x2 = start_x + sbd_cols * dx - 2
        sbd_y2 = sbd_y0 + 10 * dy - 2
        if draw_block_border:
            cv2.rectangle(paper, (sbd_x1 - 4, sbd_y1 - 4), (sbd_x2 + 4, sbd_y2 + 4), ink, 1)
        boxes.append(BoxSpec(LAYOUT_CLASS_TO_ID["sbd_grid"], float(sbd_x1), float(sbd_y1), float(sbd_x2), float(sbd_y2)))

        # Exam code grid
        code_x0 = start_x + sbd_w + gap
        cv2.putText(paper, "MA DE", (code_x0, top_y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.56, ink, 1, cv2.LINE_AA)
        for col in range(code_cols):
            cx = code_x0 + col * dx + dx // 2
            cv2.rectangle(paper, (cx - dx // 2 + 2, top_y), (cx + dx // 2 - 2, top_y + 20), ink, 1)
            chosen = int(rng.integers(0, 10))
            erased = int(rng.integers(0, 10)) if rng.random() < 0.08 else -1
            for row in range(10):
                cy = sbd_y0 + row * dy + dy // 2
                kind = "filled" if row == chosen else ("erased" if row == erased else "empty")
                _draw_mark(
                    paper, cx, cy, grid_r, shape, kind, paper_tone, pencil_mode, rng,
                    inner_text=str(row) if show_inner_text else "",
                )
                cells.append(CellSpec(float(cx), float(cy), float(grid_r), kind))
        code_x1 = code_x0 + 2
        code_y1 = sbd_y0 + 2
        code_x2 = code_x0 + code_cols * dx - 2
        code_y2 = sbd_y0 + 10 * dy - 2
        if draw_block_border:
            cv2.rectangle(paper, (code_x1 - 4, code_y1 - 4), (code_x2 + 4, code_y2 + 4), ink, 1)
        boxes.append(BoxSpec(LAYOUT_CLASS_TO_ID["exam_code_grid"], float(code_x1), float(code_y1), float(code_x2), float(code_y2)))
        header_bottom_y = code_y2 + int(rng.integers(32, 65))
    else:
        # Phiếu chỉ ghi chữ/số SBD & Mã đề (không có lưới 0-9)
        sbd_str = "".join(str(int(rng.integers(0, 10))) for _ in range(int(rng.integers(4, 7))))
        code_str = "".join(str(int(rng.integers(0, 10))) for _ in range(int(rng.integers(3, 4))))
        cv2.rectangle(paper, (76, 138), (paper_w - 76, 212), ink, 1)
        cv2.putText(paper, f"So bao danh (SBD): {sbd_str}", (96, 174), cv2.FONT_HERSHEY_SIMPLEX, 0.68, ink, 2, cv2.LINE_AA)
        cv2.putText(paper, f"Ma de: {code_str}", (560, 174), cv2.FONT_HERSHEY_SIMPLEX, 0.68, ink, 2, cv2.LINE_AA)
        header_bottom_y = int(rng.integers(235, 275))

    # Khu vực các khối đáp án (answer_block)
    avail_h = paper_h - header_bottom_y - 75
    avail_w = paper_w - 110
    col_gap = int(rng.integers(26, 52)) if n_blocks > 1 else 0
    num_label_w = 42 if n_blocks <= 3 else 32
    per_block_total_w = (avail_w - col_gap * (n_blocks - 1)) / n_blocks
    cell_dx = max(18.0, min(42.0, (per_block_total_w - num_label_w) / 4.0))
    cell_dy = max(18.0, min(42.0, (avail_h - 32.0) / max_rows))
    ans_r = max(6, int(min(cell_dx, cell_dy) * rng.uniform(0.32, 0.40)))

    total_grid_w = n_blocks * (num_label_w + 4 * cell_dx) + (n_blocks - 1) * col_gap
    grid_start_x = (paper_w - total_grid_w) / 2.0

    q_num = 1
    for b_idx, rows_in_block in enumerate(block_rows):
        bx0 = grid_start_x + b_idx * (num_label_w + 4 * cell_dx + col_gap)
        bubble_x0 = bx0 + num_label_w
        header_y = header_bottom_y
        # Vẽ tiêu đề A B C D
        for c_idx, opt in enumerate("ABCD"):
            cx = int(round(bubble_x0 + (c_idx + 0.5) * cell_dx))
            cv2.putText(paper, opt, (cx - 6, header_y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ink, 1, cv2.LINE_AA)

        rows_y0 = header_y + 26
        for r_idx in range(rows_in_block):
            cy = int(round(rows_y0 + (r_idx + 0.5) * cell_dy))
            cv2.putText(paper, f"{q_num:02d}", (int(bx0) + 4, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, ink, 1, cv2.LINE_AA)
            # Chọn 1 đáp án tô (88%), bỏ trống (7%), tô đúp (5%), và 12% có 1 ô bị tẩy/gạch
            roll = rng.random()
            if roll < 0.88:
                filled_set = {int(rng.integers(0, 4))}
            elif roll < 0.95:
                filled_set = set()
            else:
                filled_set = set(rng.choice(4, size=2, replace=False).tolist())

            erased_idx = -1
            if rng.random() < 0.14:
                candidates = [c for c in range(4) if c not in filled_set]
                if candidates:
                    erased_idx = int(rng.choice(candidates))

            for c_idx, opt in enumerate("ABCD"):
                cx = int(round(bubble_x0 + (c_idx + 0.5) * cell_dx))
                kind = "filled" if c_idx in filled_set else ("erased" if c_idx == erased_idx else "empty")
                _draw_mark(
                    paper, cx, cy, ans_r, shape, kind, paper_tone, pencil_mode, rng,
                    inner_text=opt if show_inner_text else "",
                )
                cells.append(CellSpec(float(cx), float(cy), float(ans_r), kind))
            q_num += 1

        # Bounding box của answer_block ôm khít 4 cột ô đáp án (loại số thứ tự câu & tiêu đề ABCD)
        ab_x1 = bubble_x0 + 1.0
        ab_y1 = rows_y0 + 1.0
        ab_x2 = bubble_x0 + 4.0 * cell_dx - 1.0
        ab_y2 = rows_y0 + rows_in_block * cell_dy - 1.0
        if draw_block_border:
            cv2.rectangle(
                paper,
                (int(bx0) - 2, header_y - 2),
                (int(ab_x2) + 6, int(ab_y2) + 6),
                ink,
                1,
            )
        boxes.append(BoxSpec(LAYOUT_CLASS_TO_ID["answer_block"], ab_x1, ab_y1, ab_x2, ab_y2))

    # Đặt tờ giấy lên nền bàn chụp điện thoại với góc nghiêng / phối cảnh 3D
    scene = _make_background(out_h, out_w, rng)
    scale = rng.uniform(0.60, 0.92) * min(out_w / paper_w, out_h / paper_h)
    sw, sh = paper_w * scale, paper_h * scale
    cx_dst = out_w * 0.5 + rng.uniform(-0.07, 0.07) * out_w
    cy_dst = out_h * 0.5 + rng.uniform(-0.08, 0.08) * out_h

    src_quad = np.array(
        [[0, 0], [paper_w, 0], [paper_w, paper_h], [0, paper_h]], dtype=np.float32
    )
    angle_rad = math.radians(float(rng.uniform(-9.0, 9.0)))
    cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)
    base_corners = np.array(
        [[-sw / 2, -sh / 2], [sw / 2, -sh / 2], [sw / 2, sh / 2], [-sw / 2, sh / 2]],
        dtype=np.float32,
    )
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)
    dst_quad = base_corners @ rot.T + np.array([cx_dst, cy_dst], dtype=np.float32)
    # Méo phối cảnh nhẹ (góc máy ảnh hơi nghiêng)
    jitter = np.array([sw, sh], dtype=np.float32) * 0.04
    dst_quad += rng.uniform(-1.0, 1.0, size=(4, 2)).astype(np.float32) * jitter

    H_mat = cv2.getPerspectiveTransform(src_quad, dst_quad)
    warped_paper = cv2.warpPerspective(paper, H_mat, (out_w, out_h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.full((paper_h, paper_w), 255, np.uint8), H_mat, (out_w, out_h))
    scene[mask > 127] = warped_paper[mask > 127]

    # Hiệu ứng ánh sáng phòng tối + bóng đổ chéo + mờ nhẹ + nén JPEG
    scene_f = scene.astype(np.float32)
    global_gain = rng.uniform(0.68, 1.05)
    scene_f *= global_gain
    if rng.random() < 0.65:
        gx = np.linspace(rng.uniform(0.76, 1.0), rng.uniform(0.85, 1.08), out_w, dtype=np.float32)[None, :, None]
        gy = np.linspace(rng.uniform(0.80, 1.05), rng.uniform(0.75, 1.05), out_h, dtype=np.float32)[:, None, None]
        scene_f *= gx * gy
    scene_f += rng.normal(0, rng.uniform(1.5, 5.5), size=scene_f.shape).astype(np.float32)
    scene = np.clip(scene_f, 0, 255).astype(np.uint8)
    if rng.random() < 0.35:
        scene = cv2.GaussianBlur(scene, (3, 3), 0)

    # Nén JPEG thật để mô phỏng ảnh từ camera Android
    q_jpeg = int(rng.integers(68, 94))
    ok, enc = cv2.imencode(".jpg", scene, [cv2.IMWRITE_JPEG_QUALITY, q_jpeg])
    if ok:
        scene = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    warped_boxes = []
    for b in boxes:
        wb = _transform_box(b, H_mat, out_w, out_h)
        if wb is not None:
            warped_boxes.append(wb)

    warped_cells = []
    for c in cells:
        nx, ny = _transform_point(c.cx, c.cy, H_mat)
        nr = c.radius * scale
        if 8 <= nx < out_w - 8 and 8 <= ny < out_h - 8 and nr >= 4.0:
            warped_cells.append(CellSpec(nx, ny, nr, c.label))

    return scene, warped_boxes, warped_cells


def generate_yolo_layout_dataset(
    out_dir,
    n_train: int = 4000,
    n_val: int = 500,
    n_test: int = 500,
    seed: int = 42,
    export_bubble_crops_dir: Optional[Path] = None,
    max_crops_per_class: int = 12000,
) -> Path:
    """Sinh trọn bộ dataset chuẩn YOLO (`images/{train,val,test}`, `labels/{train,val,test}`, `data.yaml`).
    Nếu truyền `export_bubble_crops_dir`, đồng thời trích xuất ô cắt (đã chuẩn hóa ánh sáng nền giấy)
    cho BubbleNet v2 theo cấu trúc `<dir>/<empty|filled|erased>/*.png`.
    """
    out = Path(out_dir)
    for split in ("train", "val", "test"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    crop_counts = {"empty": 0, "filled": 0, "erased": 0}
    if export_bubble_crops_dir is not None:
        export_bubble_crops_dir = Path(export_bubble_crops_dir)
        for cls in ("empty", "filled", "erased"):
            (export_bubble_crops_dir / cls).mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    splits = [("train", n_train), ("val", n_val), ("test", n_test)]
    global_idx = 0

    for split, count in splits:
        for i in range(count):
            img, boxes, cells = render_synthetic_sheet(rng)
            h, w = img.shape[:2]
            stem = f"syn_layout_{split}_{i:05d}"
            cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])

            lines = []
            for b in boxes:
                xc = ((b.x1 + b.x2) * 0.5) / w
                yc = ((b.y1 + b.y2) * 0.5) / h
                bw = (b.x2 - b.x1) / w
                bh = (b.y2 - b.y1) / h
                lines.append(f"{b.cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

            if export_bubble_crops_dir is not None and any(v < max_crops_per_class for v in crop_counts.values()):
                norm_gray = normalize_illumination(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
                for c_idx, cell in enumerate(cells):
                    if crop_counts[cell.label] >= max_crops_per_class:
                        continue
                    # Giảm tốc độ gom lớp empty để cân bằng hơn với filled & erased
                    if cell.label == "empty" and rng.random() > 0.25:
                        continue
                    half = max(7, int(round(cell.radius / 0.76)))
                    x0 = max(0, int(round(cell.cx)) - half)
                    y0 = max(0, int(round(cell.cy)) - half)
                    x1 = min(w, int(round(cell.cx)) + half)
                    y1 = min(h, int(round(cell.cy)) + half)
                    if (x1 - x0) >= 12 and (y1 - y0) >= 12:
                        crop = norm_gray[y0:y1, x0:x1]
                        crop_name = f"{stem}_c{c_idx:03d}.png"
                        cv2.imwrite(str(export_bubble_crops_dir / cell.label / crop_name), crop)
                        crop_counts[cell.label] += 1
            global_idx += 1

    yaml_text = (
        f"path: {out.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"nc: {len(LAYOUT_CLASSES)}\n"
        "names:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(LAYOUT_CLASSES))
    )
    yaml_path = out / "data.yaml"
    yaml_path.write_text(yaml_text, encoding="utf-8")
    return yaml_path
