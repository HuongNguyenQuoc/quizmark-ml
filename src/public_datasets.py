"""Tiện ích tải & chuẩn hóa các bộ dataset OMR công khai cho Google Colab Pro:
1. MC Answer Boxes Dataset (Mahmoud Afifi, IJDAR 2019 — 6 mẫu phiếu thật, 33.540 ô thật:
   confirmed -> filled, crossed-out -> erased, empty -> empty).
2. Kaggle Bubble Answer Dataset (Default -> empty, Filled -> filled, Crossed/Invalid -> erased).
3. Roboflow Universe (ánh xạ nhãn các bộ công khai như bayan/bubble-answer-sheet,
   ctu/multiple-choice-answer, math/omr-number về đúng 4 lớp chuẩn của QuizMark:
   0=sheet, 1=answer_block, 2=sbd_grid, 3=exam_code_grid).

Mọi nguồn công khai đều là tùy chọn sạch sẽ: nếu người dùng chưa đặt bộ công khai hoặc chưa có
API key Roboflow/Kaggle, pipeline vẫn chạy trọn vẹn mà không báo lỗi.
"""
from __future__ import annotations

import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Mapping

import cv2

from .config import LAYOUT_CLASS_TO_ID
from .data import normalize_cell_background

# Ánh xạ tên thư mục lớp phổ biến trên Afifi / Kaggle / cộng đồng về 3 lớp chuẩn của BubbleNet
BUBBLE_LABEL_ALIASES: dict[str, str] = {
    "empty": "empty",
    "default": "empty",
    "unmarked": "empty",
    "blank": "empty",
    "not_marked": "empty",
    "filled": "filled",
    "confirmed": "filled",
    "marked": "filled",
    "selected": "filled",
    "checked": "filled",
    "erased": "erased",
    "crossed": "erased",
    "crossedout": "erased",
    "crossed-out": "erased",
    "crossed_out": "erased",
    "canceled": "erased",
    "cancelled": "erased",
    "invalid": "erased",
    "mistake": "erased",
}

# Ánh xạ tên lớp trên Roboflow Universe về 4 lớp chuẩn YOLO Layout của QuizMark
ROBOFLOW_LAYOUT_ALIASES: dict[str, str] = {
    "sheet": "sheet",
    "paper": "sheet",
    "page": "sheet",
    "omr_sheet": "sheet",
    "exam_sheet": "sheet",
    "answer_block": "answer_block",
    "answers_area": "answer_block",
    "answer_area": "answer_block",
    "question_block": "answer_block",
    "answers": "answer_block",
    "mcq_block": "answer_block",
    "sbd_grid": "sbd_grid",
    "stuid_block": "sbd_grid",
    "student_id": "sbd_grid",
    "id_block": "sbd_grid",
    "roll_number": "sbd_grid",
    "omr-number": "sbd_grid",
    "exam_code_grid": "exam_code_grid",
    "exam_code": "exam_code_grid",
    "test_code": "exam_code_grid",
    "code_block": "exam_code_grid",
}


def import_public_bubble_folder(
    src_dir,
    dst_dir,
    source_tag: str,
    normalize_bg: bool = True,
    max_per_class: int = 15000,
) -> dict[str, int]:
    """Quét thư mục dataset công khai (Afifi / Kaggle) — hỗ trợ cả ảnh rời LẪN file `.zip` nén sẵn
    (ví dụ upload thẳng `confirmed.zip`, `crossedout.zip`, `empty.zip` lên Drive cho nhanh).
    Ảnh được giải nén ra ổ SSD tạm, chuyển grayscale, chuẩn hóa nền giấy ~245 và gom về `<dst_dir>/<empty|filled|erased>/`.
    """
    src = Path(src_dir)
    dst = Path(dst_dir)
    counts = {"empty": 0, "filled": 0, "erased": 0}
    if not src.exists():
        return counts

    for cls in counts:
        (dst / cls).mkdir(parents=True, exist_ok=True)

    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

    def _scan_root(scan_dir: Path) -> None:
        for path in sorted(scan_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in exts:
                continue
            if path.name.startswith("._") or "__MACOSX" in path.parts:
                continue
            mapped = None
            for parent in path.parents:
                key = parent.name.strip().lower().replace(" ", "_")
                if key in BUBBLE_LABEL_ALIASES:
                    mapped = BUBBLE_LABEL_ALIASES[key]
                    break
                if parent == scan_dir:
                    break
            if mapped is None or counts[mapped] >= max_per_class:
                continue

            gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if gray is None or min(gray.shape[:2]) < 10:
                continue
            if normalize_bg:
                gray = normalize_cell_background(gray)
            out_name = f"{source_tag}_{mapped}_{counts[mapped]:06d}.png"
            cv2.imwrite(str(dst / mapped / out_name), gray)
            counts[mapped] += 1

    # 1. Nếu người dùng upload nguyên các file .zip lên Drive -> giải nén ra ổ tạm siêu tốc rồi đọc
    zips = sorted(src.glob("*.zip"))
    if zips:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            for zpath in zips:
                target_sub = tmp_root / zpath.stem
                target_sub.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zpath) as zf:
                    zf.extractall(target_sub)
            _scan_root(tmp_root)

    # 2. Đồng thời vẫn hỗ trợ nếu người dùng đã giải nén sẵn ảnh rời trong thư mục
    _scan_root(src)
    return counts


def merge_roboflow_yolo_export(
    rf_dir,
    target_yolo_dir,
    source_tag: str,
    class_id_to_name: Mapping[int, str],
) -> dict[str, int]:
    """Gộp 1 bộ dataset đã tải ở định dạng YOLOv8/YOLOv11 từ Roboflow Universe vào bộ YOLO 4 lớp chuẩn."""
    rf = Path(rf_dir)
    target = Path(target_yolo_dir)
    stats = {"train": 0, "val": 0, "test": 0}
    if not rf.exists():
        return stats

    id_remap: dict[int, int] = {}
    for old_id, raw_name in class_id_to_name.items():
        norm_name = raw_name.strip().lower().replace(" ", "_")
        target_name = ROBOFLOW_LAYOUT_ALIASES.get(norm_name)
        if target_name is not None:
            id_remap[int(old_id)] = LAYOUT_CLASS_TO_ID[target_name]

    if not id_remap:
        return stats

    split_map = {"train": "train", "valid": "val", "val": "val", "test": "test"}
    for rf_split, dst_split in split_map.items():
        img_dir = rf / rf_split / "images"
        lbl_dir = rf / rf_split / "labels"
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            continue
        dst_img_dir = target / "images" / dst_split
        dst_lbl_dir = target / "labels" / dst_split
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_path in sorted(img_dir.glob("*")):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.is_file():
                continue
            remapped_lines = []
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                old_cls = int(float(parts[0]))
                if old_cls not in id_remap:
                    continue
                new_cls = id_remap[old_cls]
                remapped_lines.append(f"{new_cls} {' '.join(parts[1:5])}")
            if not remapped_lines:
                continue
            new_stem = f"{source_tag}_{rf_split}_{stats[dst_split]:05d}"
            shutil.copy2(img_path, dst_img_dir / f"{new_stem}{img_path.suffix.lower()}")
            (dst_lbl_dir / f"{new_stem}.txt").write_text("\n".join(remapped_lines) + "\n", encoding="utf-8")
            stats[dst_split] += 1

    return stats
