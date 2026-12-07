"""
person_measurement.py
---------------------
Modul deteksi manusia (OpenCV HOG Person Detector) dan pengukuran individu 3D
menggunakan Stereo Camera (jarak, tinggi, lebar, dan evaluasi panjang/ketebalan).

Teknologi deteksi yang digunakan:
- OpenCV HOG + Linear SVM (`cv2.HOGDescriptor_getDefaultPeopleDetector()`)
  tanpa model deep learning (YOLO/TensorFlow/PyTorch).

Catatan ilmiah keterbatasan pengukuran dari 1 sudut pandang kamera:
- Jarak (Z)     : diukur langsung dari median disparitas area inti tubuh (torso).
- Tinggi (Y)    : diukur dari rentang koordinat 3D vertikal segmen tubuh (atau proyeksi
                  kedalaman bounding box jika titik kaki/kepala minim tekstur).
- Lebar (X)     : diukur dari rentang koordinat 3D horizontal segmen tubuh pada kedalaman subjek.
- Panjang (Z)   : pada satu sudut pandang kamera stereo (misal tampak depan), sisi belakang
                  tubuh tertutup oleh tubuh sendiri (self-occlusion). Oleh karena itu,
                  ketebalan/panjang tubuh penuh arah depan-belakang TIDAK dapat diukur secara
                  akurat tanpa kamera sudut tambahan. Program ini TIDAK mengarang angka palsu
                  dan hanya melaporkan status keterbatasan beserta variasi kedalaman permukaan
                  depan yang terlihat.

Dapat dijalankan langsung: `python person_measurement.py`
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from calibration import DEFAULT_CALIBRATION_FILE
from camera import FPSCounter, StereoCamera, is_window_closed
from stereo_vision import StereoProcessor


@dataclass
class StereoPersonMeasurement:
    """Hasil pengukuran 3D satu individu yang terdeteksi oleh Stereo Camera."""

    bbox: tuple[int, int, int, int]
    score: float
    distance_m: float | None = None
    height_m: float | None = None
    width_m: float | None = None
    length_m: float | None = None
    visible_z_span_m: float | None = None
    height_method: str = "-"
    is_clipped: bool = False
    valid_points_count: int = 0
    notes: list[str] = field(default_factory=list)


def create_hog_person_detector() -> cv2.HOGDescriptor:
    """
    Membuat detektor manusia OpenCV HOG + Default People Detector.
    Memastikan kompatibilitas terhadap paket opencv-python yang terpasang.
    """
    if not hasattr(cv2, "HOGDescriptor") or not hasattr(
        cv2, "HOGDescriptor_getDefaultPeopleDetector"
    ):
        raise RuntimeError(
            "cv2.HOGDescriptor tidak tersedia pada versi OpenCV yang terpasang "
            f"(OpenCV {cv2.__version__}). OpenCV 5.0+ memindahkan HOGDescriptor ke luar "
            "paket utama. Aktifkan virtual environment proyek dan jalankan:\n"
            "    pip install -r requirements.txt\n"
            "(yang memasang opencv-python >= 4.10.0, < 5.0.0)."
        )

    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    return hog


def non_max_suppression_boxes(
    boxes: list[tuple[int, int, int, int]],
    scores: list[float],
    iou_threshold: float = 0.45,
) -> list[tuple[int, int, int, int, float]]:
    """
    Menghilangkan kotak deteksi HOG yang tumpang tindih (Non-Maximum Suppression)
    sehingga satu orang tidak terhitung berulang kali.
    """
    if not boxes:
        return []

    rects = np.array(boxes, dtype=np.float32)
    confs = np.array(scores, dtype=np.float32)

    x1 = rects[:, 0]
    y1 = rects[:, 1]
    x2 = rects[:, 0] + rects[:, 2]
    y2 = rects[:, 1] + rects[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    order = confs.argsort()[::-1]
    kept: list[tuple[int, int, int, int, float]] = []

    while order.size > 0:
        i = int(order[0])
        kept.append(
            (int(boxes[i][0]), int(boxes[i][1]), int(boxes[i][2]), int(boxes[i][3]), float(confs[i]))
        )
        if order.size == 1:
            break

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        inter_w = np.maximum(0.0, xx2 - xx1)
        inter_h = np.maximum(0.0, yy2 - yy1)
        inter_area = inter_w * inter_h

        union_area = areas[i] + areas[order[1:]] - inter_area
        iou = np.where(union_area > 0.0, inter_area / union_area, 0.0)

        remaining = np.where(iou <= iou_threshold)[0]
        order = order[remaining + 1]

    return kept


def detect_people_hog(
    frame: np.ndarray,
    hog: cv2.HOGDescriptor,
    detection_width: int = 640,
    min_score: float = 0.2,
) -> list[tuple[int, int, int, int, float]]:
    """
    Mendeteksi manusia pada citra BGR menggunakan OpenCV HOG Person Detector.
    Mengembalikan daftar (x, y, w, h, score) urut dari kotak terbesar/paling dekat.
    """
    img_h, img_w = frame.shape[:2]
    if img_w < 64 or img_h < 128:
        return []

    scale = 1.0
    proc_img = frame
    if detection_width > 0 and img_w > detection_width:
        scale = detection_width / float(img_w)
        new_h = max(128, int(round(img_h * scale)))
        proc_img = cv2.resize(frame, (detection_width, new_h), interpolation=cv2.INTER_AREA)

    rects, weights = hog.detectMultiScale(
        proc_img,
        winStride=(8, 8),
        padding=(8, 8),
        scale=1.05,
    )

    if len(rects) == 0:
        return []

    flat_weights = np.asarray(weights, dtype=np.float32).ravel()
    filtered_boxes: list[tuple[int, int, int, int]] = []
    filtered_scores: list[float] = []

    inv_scale = 1.0 / scale
    for idx, (rx, ry, rw, rh) in enumerate(rects):
        score = float(flat_weights[idx]) if idx < len(flat_weights) else 1.0
        if score < min_score:
            continue

        x = max(0, int(round(rx * inv_scale)))
        y = max(0, int(round(ry * inv_scale)))
        w = min(img_w - x, int(round(rw * inv_scale)))
        h = min(img_h - y, int(round(rh * inv_scale)))
        if w > 10 and h > 20:
            filtered_boxes.append((x, y, w, h))
            filtered_scores.append(score)

    detections = non_max_suppression_boxes(filtered_boxes, filtered_scores, iou_threshold=0.45)
    detections.sort(key=lambda item: item[2] * item[3], reverse=True)
    return detections


class StereoPersonMeasurer:
    """
    Menggabungkan OpenCV HOG Person Detector dan data 3D StereoProcessor untuk
    mengukur jarak, tinggi, lebar, serta status keterbatasan panjang/ketebalan.
    """

    def __init__(
        self,
        stereo_processor: StereoProcessor,
        depth_band_m: float = 0.45,
        detection_width: int = 640,
    ) -> None:
        self.processor = stereo_processor
        self.depth_band_m = float(depth_band_m)
        self.detection_width = int(detection_width)
        self.hog = create_hog_person_detector()

    def measure_box(
        self,
        bbox: tuple[int, int, int, int],
        score: float,
        disparity: np.ndarray,
        points_3d: np.ndarray,
    ) -> StereoPersonMeasurement:
        """Menghitung jarak dan dimensi 3D pada 1 bounding box deteksi manusia."""
        img_h, img_w = disparity.shape
        x, y, w, h = bbox
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(img_w, x + w)
        y2 = min(img_h, y + h)
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)

        is_clipped = (y1 <= 5) or (y2 >= img_h - 5)
        notes: list[str] = [
            "Panjang/tebal (Z) penuh tidak akurat dari 1 sudut kamera (oklusi belakang)."
        ]
        if is_clipped:
            notes.append("Sebagian tubuh terpotong tepi frame; tinggi terukur bisa lebih kecil.")

        min_depth = float(self.processor.config["min_valid_depth_m"])
        max_depth = float(self.processor.config["max_valid_depth_m"])

        cx1 = x1 + int(0.30 * bw)
        cx2 = x1 + int(0.70 * bw)
        cy1 = y1 + int(0.20 * bh)
        cy2 = y1 + int(0.65 * bh)

        disp_core = disparity[cy1:cy2, cx1:cx2]
        z_core = points_3d[cy1:cy2, cx1:cx2, 2]
        valid_core = (
            (disp_core > 1.0)
            & np.isfinite(z_core)
            & (z_core >= min_depth)
            & (z_core <= max_depth)
        )

        disp_box = disparity[y1:y2, x1:x2]
        pts_box = points_3d[y1:y2, x1:x2]
        z_box = pts_box[:, :, 2]
        valid_box = (
            (disp_box > 1.0)
            & np.isfinite(z_box)
            & (z_box >= min_depth)
            & (z_box <= max_depth)
        )

        if int(np.count_nonzero(valid_core)) >= 30:
            distance_m = float(np.median(z_core[valid_core]))
        elif int(np.count_nonzero(valid_box)) >= 40:
            distance_m = float(np.median(z_box[valid_box]))
            notes.append("Disparitas area torso minim; jarak diambil dari seluruh bbox.")
        else:
            return StereoPersonMeasurement(
                bbox=(x1, y1, bw, bh),
                score=score,
                distance_m=None,
                height_m=None,
                width_m=None,
                length_m=None,
                visible_z_span_m=None,
                height_method="tidak tersedia",
                is_clipped=is_clipped,
                valid_points_count=int(np.count_nonzero(valid_box)),
                notes=[
                    "Disparitas stereo tidak cukup (kurang tekstur/pencahayaan atau jarak terlalu dekat)."
                ],
            )

        fg_mask = valid_box & (np.abs(z_box - distance_m) <= self.depth_band_m)
        fg_count = int(np.count_nonzero(fg_mask))

        if fg_count < 30:
            height_est = float((bh * distance_m) / self.processor.fy)
            notes.append("Titik 3D segmen tubuh terlalu sedikit untuk mengukur lebar 3D.")
            return StereoPersonMeasurement(
                bbox=(x1, y1, bw, bh),
                score=score,
                distance_m=distance_m,
                height_m=height_est,
                width_m=None,
                length_m=None,
                visible_z_span_m=None,
                height_method="proyeksi Z pada tinggi bbox",
                is_clipped=is_clipped,
                valid_points_count=fg_count,
                notes=notes,
            )

        fg_points = pts_box[fg_mask]
        z_fg = fg_points[:, 2]

        row_counts = np.count_nonzero(fg_mask, axis=1)
        valid_rows = np.where(row_counts >= 3)[0]
        vertical_pixel_span = (
            int(valid_rows[-1] - valid_rows[0]) if valid_rows.size >= 2 else 0
        )
        if fg_count >= 80 and valid_rows.size >= 10 and vertical_pixel_span >= int(0.55 * bh):
            top_row = int(valid_rows[0])
            bot_row = int(valid_rows[-1])
            top_y = float(np.median(pts_box[top_row, fg_mask[top_row], 1]))
            bot_y = float(np.median(pts_box[bot_row, fg_mask[bot_row], 1]))
            height_m = abs(bot_y - top_y)
            height_method = "koordinat 3D segmen"
        else:
            # Fallback proyeksi bbox saat ujung kepala/kaki minim tekstur sehingga disparitas kosong
            height_m = float((bh * distance_m) / self.processor.fy)
            height_method = "proyeksi Z pada tinggi bbox"
            notes.append("Tekstur di ujung atas/bawah minim; tinggi memakai proyeksi Z bbox.")

        width_m: float | None = None
        col_counts = np.count_nonzero(fg_mask, axis=0)
        valid_cols = np.where(col_counts >= 5)[0]
        if fg_count >= 50 and valid_cols.size >= 5:
            left_col = int(valid_cols[0])
            right_col = int(valid_cols[-1])
            left_x = float(np.median(pts_box[fg_mask[:, left_col], left_col, 0]))
            right_x = float(np.median(pts_box[fg_mask[:, right_col], right_col, 0]))
            width_m = abs(right_x - left_x)
        elif fg_count >= 50:
            width_m = float(np.percentile(fg_points[:, 0], 98) - np.percentile(fg_points[:, 0], 2))
        else:
            notes.append("Titik 3D foreground belum cukup untuk mengukur lebar secara andal.")

        # Satu sudut kamera mengalami self-occlusion di sisi belakang; visible_z_span_m hanya variasi permukaan depan
        visible_z_span_m = (
            float(np.percentile(z_fg, 90) - np.percentile(z_fg, 10))
            if fg_count >= 50
            else None
        )

        return StereoPersonMeasurement(
            bbox=(x1, y1, bw, bh),
            score=score,
            distance_m=distance_m,
            height_m=height_m,
            width_m=width_m,
            length_m=None,
            visible_z_span_m=visible_z_span_m,
            height_method=height_method,
            is_clipped=is_clipped,
            valid_points_count=fg_count,
            notes=notes,
        )

    def detect_and_measure(
        self,
        rect_left: np.ndarray,
        disparity: np.ndarray,
        points_3d: np.ndarray,
    ) -> list[StereoPersonMeasurement]:
        """Mendeteksi seluruh orang di citra kiri terektifikasi lalu mengukur 3D-nya."""
        detections = detect_people_hog(
            rect_left,
            self.hog,
            detection_width=self.detection_width,
        )
        results: list[StereoPersonMeasurement] = []
        for x, y, w, h, score in detections:
            results.append(self.measure_box((x, y, w, h), score, disparity, points_3d))
        return results


def _draw_text_box(
    img: np.ndarray,
    lines: list[str],
    origin: tuple[int, int],
    text_color: tuple[int, int, int] = (255, 255, 255),
    bg_color: tuple[int, int, int] = (20, 20, 20),
    font_scale: float = 0.52,
) -> None:
    """Menggambar beberapa baris teks dengan latar gelap tipis agar mudah terbaca."""
    if not lines:
        return

    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    line_heights: list[int] = []
    max_width = 0

    for line in lines:
        (tw, th), baseline = cv2.getTextSize(line, font, font_scale, thickness)
        max_width = max(max_width, tw)
        line_heights.append(th + baseline + 6)

    ox, oy = origin
    pad = 6
    box_w = max_width + pad * 2
    box_h = sum(line_heights) + pad * 2

    img_h, img_w = img.shape[:2]
    ox = max(0, min(ox, max(0, img_w - box_w)))
    oy = max(0, min(oy, max(0, img_h - box_h)))

    overlay = img.copy()
    cv2.rectangle(overlay, (ox, oy), (ox + box_w, oy + box_h), bg_color, -1)
    cv2.addWeighted(overlay, 0.72, img, 0.28, 0, img)

    cur_y = oy + pad
    for idx, line in enumerate(lines):
        cur_y += line_heights[idx] - 4
        cv2.putText(img, line, (ox + pad, cur_y), font, font_scale, text_color, thickness, cv2.LINE_AA)


def draw_stereo_measurements(
    frame: np.ndarray,
    measurements: list[StereoPersonMeasurement],
    fps: float,
) -> np.ndarray:
    """Menampilkan bounding box, jarak, tinggi, lebar, keterbatasan panjang, dan FPS."""
    vis = frame.copy()

    header_lines = [
        f"Mode: STEREO CAMERA (HOG + SGBM) | FPS: {fps:.1f}",
        f"Orang terdeteksi: {len(measurements)}",
    ]
    _draw_text_box(vis, header_lines, (10, 10), text_color=(0, 255, 255))

    for idx, m in enumerate(measurements, start=1):
        x, y, w, h = m.bbox
        color = (0, 255, 0) if m.distance_m is not None else (0, 165, 255)
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)

        dist_str = f"{m.distance_m:.2f} m" if m.distance_m is not None else "N/A"
        height_str = f"{m.height_m:.2f} m" if m.height_m is not None else "N/A"
        if m.is_clipped and m.height_m is not None:
            height_str += " [Terpotong]"
        width_str = f"{m.width_m:.2f} m" if m.width_m is not None else "N/A"

        if m.visible_z_span_m is not None:
            len_str = f"N/A (Oklusi 1 sudut; tampak Z={m.visible_z_span_m:.2f}m)"
        else:
            len_str = "N/A (Oklusi 1 sudut)"

        info_lines = [
            f"Subjek #{idx} (HOG: {m.score:.2f})",
            f"Jarak (Z)  : {dist_str}",
            f"Tinggi (Y) : {height_str}",
            f"Lebar (X)  : {width_str}",
            f"Panjang(Z) : {len_str}",
        ]
        _draw_text_box(vis, info_lines, (x, max(65, y - 10)))

    if not measurements:
        _draw_text_box(
            vis,
            ["Berdiri tegak penuh di depan kamera agar terdeteksi HOG."],
            (10, vis.shape[0] - 42),
            text_color=(200, 200, 255),
        )
    else:
        _draw_text_box(
            vis,
            ["Catatan: Panjang/tebal tubuh (Z) tidak bisa diukur penuh dari 1 sudut | [q] Keluar"],
            (10, vis.shape[0] - 36),
            text_color=(220, 220, 220),
            font_scale=0.45,
        )

    return vis


def run_stereo_person_measurement(
    calib_path: str | Path = DEFAULT_CALIBRATION_FILE,
    camera_config: dict[str, Any] | None = None,
) -> None:
    """Menjalankan mode live pengukuran individu menggunakan Stereo Camera."""
    processor = StereoProcessor(calib_path)
    measurer = StereoPersonMeasurer(processor)
    fps_counter = FPSCounter()
    window_name = "Pengukuran Individu - Stereo Camera (Tekan [q] Keluar)"

    print("\nMenjalankan Pengukuran Individu (Stereo Camera)...")
    print("Tekan [q] atau [ESC] pada jendela kamera untuk berhenti.\n")

    with StereoCamera(camera_config) as cam:
        try:
            while True:
                ok, frame_l, frame_r = cam.read()
                if not ok or frame_l is None or frame_r is None:
                    break

                rect_l, _, disparity, points_3d = processor.process(frame_l, frame_r)
                measurements = measurer.detect_and_measure(rect_l, disparity, points_3d)
                fps = fps_counter.update()

                vis = draw_stereo_measurements(rect_l, measurements, fps)
                cv2.imshow(window_name, vis)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27) or is_window_closed(window_name):
                    break
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    print("=" * 60)
    print("PENGUKURAN INDIVIDU DENGAN STEREO CAMERA (HOG + 3D)")
    print("=" * 60)
    try:
        run_stereo_person_measurement()
    except Exception as exc:
        print(f"\n[ERROR] {exc}")
