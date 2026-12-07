"""
single_camera.py
----------------
Modul pengukuran individu menggunakan Single Camera (1 kamera / monokular)
dengan OpenCV HOG Person Detector dan model kamera lubang jarum (pinhole).

Perbedaan mendasar terhadap Stereo Camera:
- Single Camera hanya memiliki 1 sudut pandang (2D) sehingga mengalami ambiguitas
  skala (scale ambiguity). Untuk menghitung jarak (Z), kamera tunggal MEMERLUKAN
  asumsi tinggi badan nyata (misal 1.70 m):
      Z_single = (fy * tinggi_asumsi) / tinggi_bbox_piksel
- Karena tinggi badan diasumsikan, Single Camera tidak dapat mengukur tinggi dan
  jarak secara independen sekaligus, serta tidak memiliki peta kedalaman 3D
  untuk menghitung panjang/ketebalan tubuh (sumbu Z) maupun segmentasi kedalaman.

Dapat dijalankan langsung: `python single_camera.py`
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from calibration import DEFAULT_CALIBRATION_FILE, load_calibration
from camera import FPSCounter, StereoCamera, is_window_closed
from person_measurement import (
    _draw_text_box,
    create_hog_person_detector,
    detect_people_hog,
)


DEFAULT_ASSUMED_HEIGHT_M = 1.70


@dataclass
class SingleCameraMeasurement:
    """Hasil pengukuran satu individu menggunakan metode Single Camera."""

    bbox: tuple[int, int, int, int]
    score: float
    distance_m: float
    height_m: float
    width_m: float
    length_m: None = None
    is_calibrated: bool = True
    is_clipped: bool = False


class SingleCameraMeasurer:
    """
    Pendeteksi manusia (OpenCV HOG) dan estimator jarak/lebar berbasis
    model pinhole untuk kamera tunggal.
    """

    def __init__(
        self,
        calib_path: str | Path = DEFAULT_CALIBRATION_FILE,
        reference_height_m: float = DEFAULT_ASSUMED_HEIGHT_M,
        detection_width: int = 640,
        use_rectified_intrinsics: bool = False,
    ) -> None:
        if reference_height_m <= 0:
            raise ValueError("reference_height_m harus lebih besar dari 0.")

        self.reference_height_m = float(reference_height_m)
        self.detection_width = int(detection_width)
        self.hog = create_hog_person_detector()

        self.is_calibrated = False
        self.K: np.ndarray | None = None
        self.dist: np.ndarray | None = None
        self.calibrated_size: tuple[int, int] | None = None
        self.fx: float | None = None
        self.fy: float | None = None

        path = Path(calib_path)
        if path.exists():
            calib = load_calibration(path)
            self.K = calib["K_left"]
            self.dist = calib["dist_left"]
            img_w, img_h = [int(v) for v in calib["image_size"].ravel()[:2]]
            self.calibrated_size = (img_w, img_h)

            if use_rectified_intrinsics and "P1" in calib:
                self.fx = float(calib["P1"][0, 0])
                self.fy = float(calib["P1"][1, 1])
            else:
                self.fx = float(self.K[0, 0])
                self.fy = float(self.K[1, 1])
            self.is_calibrated = True
        else:
            print(
                "[PERINGATAN] File kalibrasi belum ditemukan. Mode Single Camera akan "
                "menggunakan estimasi panjang fokus kasar (~lebar frame). "
                "Lakukan kalibrasi checkerboard terlebih dahulu untuk hasil lebih akurat."
            )

    def _effective_focal_lengths(self, frame_width: int) -> tuple[float, float]:
        """Mengembalikan (fx, fy) terkalibrasi atau estimasi kasar jika belum kalibrasi."""
        if self.fx is not None and self.fy is not None:
            return self.fx, self.fy
        approx_f = float(max(frame_width, 320))
        return approx_f, approx_f

    def prepare_frame(self, frame: np.ndarray) -> np.ndarray:
        """Melakukan undistort bila parameter kalibrasi tersedia & resolusi cocok."""
        if (
            self.is_calibrated
            and self.K is not None
            and self.dist is not None
            and self.calibrated_size == (frame.shape[1], frame.shape[0])
        ):
            return cv2.undistort(frame, self.K, self.dist)
        return frame

    def measure_from_boxes(
        self,
        detections: list[tuple[int, int, int, int, float]],
        frame_shape: tuple[int, ...],
    ) -> list[SingleCameraMeasurement]:
        """
        Menghitung estimasi jarak dan lebar dari daftar bounding box HOG
        (x, y, w, h, score). Metode ini juga dipakai oleh mode perbandingan
        agar Stereo dan Single mengevaluasi subjek yang sama persis.
        """
        img_h, img_w = frame_shape[:2]
        fx, fy = self._effective_focal_lengths(img_w)
        results: list[SingleCameraMeasurement] = []

        for x, y, w, h, score in detections:
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(img_w, x + w)
            y2 = min(img_h, y + h)
            bw = max(1, x2 - x1)
            bh = max(1, y2 - y1)

            is_clipped = (y1 <= 5) or (y2 >= img_h - 5)

            distance_m = (fy * self.reference_height_m) / float(bh)
            width_m = (float(bw) * distance_m) / fx

            results.append(
                SingleCameraMeasurement(
                    bbox=(x1, y1, bw, bh),
                    score=score,
                    distance_m=distance_m,
                    height_m=self.reference_height_m,
                    width_m=width_m,
                    length_m=None,
                    is_calibrated=self.is_calibrated,
                    is_clipped=is_clipped,
                )
            )

        return results

    def detect_and_measure(
        self,
        frame: np.ndarray,
        apply_undistort: bool = True,
    ) -> tuple[np.ndarray, list[SingleCameraMeasurement]]:
        """Mendeteksi manusia pada 1 citra kamera dan mengestimasi ukurannya."""
        proc = self.prepare_frame(frame) if apply_undistort else frame
        detections = detect_people_hog(
            proc,
            self.hog,
            detection_width=self.detection_width,
        )
        measurements = self.measure_from_boxes(detections, proc.shape)
        return proc, measurements


def draw_single_measurements(
    frame: np.ndarray,
    measurements: list[SingleCameraMeasurement],
    fps: float,
    reference_height_m: float,
    is_calibrated: bool,
) -> np.ndarray:
    """Menampilkan hasil pengukuran Single Camera dan nilai FPS di layar OpenCV."""
    vis = frame.copy()
    calib_label = "Terkalibrasi" if is_calibrated else "Belum Kalibrasi (Estimasi)"

    header = [
        f"Mode: SINGLE CAMERA (HOG + Pinhole) | FPS: {fps:.1f}",
        f"Asumsi Tinggi: {reference_height_m:.2f} m | Status: {calib_label}",
    ]
    _draw_text_box(vis, header, (10, 10), text_color=(255, 220, 100))

    for idx, m in enumerate(measurements, start=1):
        x, y, w, h = m.bbox
        cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 180, 0), 2)

        dist_note = " [Terpotong]" if m.is_clipped else ""
        lines = [
            f"Subjek #{idx} (HOG: {m.score:.2f})",
            f"Jarak (est)   : {m.distance_m:.2f} m{dist_note}",
            f"Tinggi (asumsi): {m.height_m:.2f} m",
            f"Lebar (est)   : {m.width_m:.2f} m",
            "Panjang (Z)   : N/A (Tidak ada data 3D)",
        ]
        _draw_text_box(vis, lines, (x, max(65, y - 10)))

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
            ["Catatan: Single Camera memakai asumsi tinggi & tanpa kedalaman 3D | [q] Keluar"],
            (10, vis.shape[0] - 36),
            text_color=(220, 220, 220),
            font_scale=0.45,
        )

    return vis


def run_single_camera_measurement(
    calib_path: str | Path = DEFAULT_CALIBRATION_FILE,
    reference_height_m: float | None = None,
    camera_config: dict[str, Any] | None = None,
) -> None:
    """Menjalankan mode live pengukuran individu menggunakan Single Camera (lensa kiri)."""
    if reference_height_m is None:
        raw = input(
            f"Masukkan tinggi asumsi subjek dalam meter [default {DEFAULT_ASSUMED_HEIGHT_M:.2f}]: "
        ).strip()
        reference_height_m = (
            float(raw.replace(",", ".")) if raw else DEFAULT_ASSUMED_HEIGHT_M
        )

    measurer = SingleCameraMeasurer(calib_path=calib_path, reference_height_m=reference_height_m)
    fps_counter = FPSCounter()
    window_name = "Pengukuran Individu - Single Camera (Tekan [q] Keluar)"

    cam = StereoCamera(camera_config)
    cam.open(single_only=True)

    print("\nMenjalankan Pengukuran Individu (Single Camera)...")
    print("Tekan [q] atau [ESC] pada jendela kamera untuk berhenti.\n")

    try:
        while True:
            ok, frame_l = cam.read_single()
            if not ok or frame_l is None:
                break

            proc_frame, measurements = measurer.detect_and_measure(frame_l, apply_undistort=True)
            fps = fps_counter.update()

            vis = draw_single_measurements(
                proc_frame,
                measurements,
                fps,
                measurer.reference_height_m,
                measurer.is_calibrated,
            )
            cv2.imshow(window_name, vis)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or is_window_closed(window_name):
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    print("=" * 60)
    print("PENGUKURAN INDIVIDU DENGAN SINGLE CAMERA (MONOKULAR)")
    print("=" * 60)
    try:
        run_single_camera_measurement()
    except Exception as exc:
        print(f"\n[ERROR] {exc}")
