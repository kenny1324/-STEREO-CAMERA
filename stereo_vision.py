"""
stereo_vision.py
----------------
Modul pemrosesan Stereo Vision menggunakan parameter hasil kalibrasi:
1. Memuat parameter kalibrasi dari `calibration_data/stereo_calibration.npz`.
2. Melakukan rektifikasi citra kiri dan kanan agar sejajar pada garis epipolar.
3. Menghitung peta disparitas (Disparity Map) menggunakan algoritma StereoSGBM.
4. Merekonstruksi koordinat 3D (X, Y, Z) dalam satuan meter via matriks Q.

Rumus dasar kedalaman stereo:
    Z = (f * B) / d
dengan f = panjang fokus (piksel), B = baseline (meter), d = disparitas (piksel).

Dapat dijalankan langsung: `python stereo_vision.py`
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from calibration import DEFAULT_CALIBRATION_FILE, load_calibration
from camera import FPSCounter, StereoCamera, is_window_closed


STEREO_MATCHER_CONFIG: dict[str, Any] = {
    "min_disparity": 0,
    "num_disparities": 96,
    "block_size": 7,
    "uniqueness_ratio": 10,
    "speckle_window_size": 100,
    "speckle_range": 32,
    "disp12_max_diff": 1,
    "min_valid_depth_m": 0.35,
    "max_valid_depth_m": 20.0,
}


class StereoProcessor:
    """
    Memproses pasangan frame stereo menjadi citra terektifikasi, peta disparitas,
    dan peta koordinat 3D (X, Y, Z) dalam meter.
    """

    def __init__(
        self,
        calib_path: str | Path = DEFAULT_CALIBRATION_FILE,
        matcher_config: dict[str, Any] | None = None,
    ) -> None:
        self.calib_path = Path(calib_path)
        self.calib = load_calibration(self.calib_path)

        self.config: dict[str, Any] = dict(STEREO_MATCHER_CONFIG)
        if matcher_config:
            self.config.update(matcher_config)

        img_w, img_h = [int(v) for v in self.calib["image_size"].ravel()[:2]]
        self.image_size: tuple[int, int] = (img_w, img_h)

        self.K_left: np.ndarray = self.calib["K_left"]
        self.dist_left: np.ndarray = self.calib["dist_left"]
        self.K_right: np.ndarray = self.calib["K_right"]
        self.dist_right: np.ndarray = self.calib["dist_right"]
        self.R1: np.ndarray = self.calib["R1"]
        self.R2: np.ndarray = self.calib["R2"]
        self.P1: np.ndarray = self.calib["P1"]
        self.P2: np.ndarray = self.calib["P2"]
        self.Q: np.ndarray = self.calib["Q"]
        self.T: np.ndarray = self.calib["T"].ravel()
        self.baseline_m: float = float(np.asarray(self.calib["baseline_m"]).ravel()[0])

        self.fx: float = float(self.P1[0, 0])
        self.fy: float = float(self.P1[1, 1])
        self.cx: float = float(self.P1[0, 2])
        self.cy: float = float(self.P1[1, 2])

        if self.Q[3, 2] < 0:
            print(
                "[PERINGATAN] Matriks Q memiliki tanda negatif (kemungkinan kamera Kiri/Kanan "
                "tertukar saat kalibrasi). Cek `swap_left_right` di camera.py jika jarak tidak terbaca."
            )

        self._map1_l, self._map2_l = cv2.initUndistortRectifyMap(
            self.K_left,
            self.dist_left,
            self.R1,
            self.P1,
            self.image_size,
            cv2.CV_16SC2,
        )
        self._map1_r, self._map2_r = cv2.initUndistortRectifyMap(
            self.K_right,
            self.dist_right,
            self.R2,
            self.P2,
            self.image_size,
            cv2.CV_16SC2,
        )

        block_size = int(self.config["block_size"])
        if block_size % 2 == 0 or block_size < 3:
            raise ValueError("block_size StereoSGBM harus bilangan ganjil >= 3.")

        num_disp = int(self.config["num_disparities"])
        if num_disp <= 0 or num_disp % 16 != 0:
            raise ValueError("num_disparities StereoSGBM harus kelipatan 16 dan > 0.")

        p1 = 8 * 3 * (block_size ** 2)
        p2 = 32 * 3 * (block_size ** 2)

        self._matcher = cv2.StereoSGBM_create(
            minDisparity=int(self.config["min_disparity"]),
            numDisparities=num_disp,
            blockSize=block_size,
            P1=p1,
            P2=p2,
            disp12MaxDiff=int(self.config["disp12_max_diff"]),
            uniquenessRatio=int(self.config["uniqueness_ratio"]),
            speckleWindowSize=int(self.config["speckle_window_size"]),
            speckleRange=int(self.config["speckle_range"]),
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

    def validate_frame_sizes(self, frame_left: np.ndarray, frame_right: np.ndarray) -> None:
        """Memastikan ukuran frame kamera sesuai dengan resolusi saat kalibrasi."""
        size_l = (frame_left.shape[1], frame_left.shape[0])
        size_r = (frame_right.shape[1], frame_right.shape[0])
        if size_l != self.image_size or size_r != self.image_size:
            raise ValueError(
                f"Resolusi frame saat ini (Kiri={size_l}, Kanan={size_r}) tidak sesuai "
                f"dengan resolusi kalibrasi {self.image_size}. "
                "Samakan `frame_width`/`frame_height` di camera.py atau kalibrasi ulang."
            )

    def rectify(
        self,
        frame_left: np.ndarray,
        frame_right: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Meluruskan distorsi lensa dan mensejajarkan kedua citra stereo."""
        self.validate_frame_sizes(frame_left, frame_right)
        rect_l = cv2.remap(frame_left, self._map1_l, self._map2_l, cv2.INTER_LINEAR)
        rect_r = cv2.remap(frame_right, self._map1_r, self._map2_r, cv2.INTER_LINEAR)
        return rect_l, rect_r

    def compute_disparity(
        self,
        rect_left: np.ndarray,
        rect_right: np.ndarray,
    ) -> np.ndarray:
        """
        Menghitung peta disparitas (dalam satuan piksel float32).
        OpenCV StereoSGBM mengembalikan disparitas dikali 16 (fixed-point),
        sehingga harus dibagi 16.0.
        """
        gray_l = cv2.cvtColor(rect_left, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(rect_right, cv2.COLOR_BGR2GRAY)
        raw_disp = self._matcher.compute(gray_l, gray_r)
        return raw_disp.astype(np.float32) / 16.0

    def compute_points_3d(self, disparity: np.ndarray) -> np.ndarray:
        """Merekonstruksi koordinat 3D (X, Y, Z) dalam meter untuk setiap piksel."""
        return cv2.reprojectImageTo3D(disparity, self.Q)

    def process(
        self,
        frame_left: np.ndarray,
        frame_right: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Menjalankan rektifikasi, disparitas, dan rekonstruksi 3D sekaligus."""
        rect_l, rect_r = self.rectify(frame_left, frame_right)
        disparity = self.compute_disparity(rect_l, rect_r)
        points_3d = self.compute_points_3d(disparity)
        return rect_l, rect_r, disparity, points_3d

    def get_point_3d(
        self,
        points_3d: np.ndarray,
        disparity: np.ndarray,
        x: int,
        y: int,
        radius: int = 5,
    ) -> tuple[float, float, float] | None:
        """
        Mengambil median koordinat (X, Y, Z) di sekitar piksel (x, y) agar tahan noise.
        Mengembalikan None jika disparitas di area tersebut tidak valid.
        """
        h, w = disparity.shape
        x1 = max(0, x - radius)
        x2 = min(w, x + radius + 1)
        y1 = max(0, y - radius)
        y2 = min(h, y + radius + 1)

        disp_patch = disparity[y1:y2, x1:x2]
        pts_patch = points_3d[y1:y2, x1:x2]
        z_patch = pts_patch[:, :, 2]

        min_d = float(self.config["min_valid_depth_m"])
        max_d = float(self.config["max_valid_depth_m"])
        valid = (disp_patch > 1.0) & np.isfinite(z_patch) & (z_patch >= min_d) & (z_patch <= max_d)

        if not np.any(valid):
            return None

        valid_pts = pts_patch[valid]
        med = np.median(valid_pts, axis=0)
        return float(med[0]), float(med[1]), float(med[2])

    def visualize_disparity(self, disparity: np.ndarray) -> np.ndarray:
        """Mengubah peta disparitas menjadi gambar berwarna untuk ditampilkan."""
        num_disp = float(self.config["num_disparities"])
        min_disp = float(self.config["min_disparity"])

        valid_mask = disparity > min_disp
        clipped = np.clip((disparity - min_disp) / max(num_disp, 1.0), 0.0, 1.0)
        disp_u8 = (clipped * 255.0).astype(np.uint8)

        colormap = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
        colored = cv2.applyColorMap(disp_u8, colormap)
        colored[~valid_mask] = (0, 0, 0)
        return colored


def run_stereo_depth_preview(
    calib_path: str | Path = DEFAULT_CALIBRATION_FILE,
    camera_config: dict[str, Any] | None = None,
) -> None:
    """
    Menampilkan citra kiri terektifikasi berdampingan dengan peta disparitas
    serta pembacaan jarak 3D pada titik bidik tengah (atau klik mouse).
    """
    processor = StereoProcessor(calib_path)
    window_name = "Uji Stereo Vision (Rektifikasi Kiri | Peta Disparitas)"
    fps_counter = FPSCounter()

    probe_point = [processor.image_size[0] // 2, processor.image_size[1] // 2]

    def on_mouse(event: int, mx: int, my: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            probe_point[0] = mx % processor.image_size[0]
            probe_point[1] = min(max(0, my), processor.image_size[1] - 1)

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, on_mouse)

    with StereoCamera(camera_config) as cam:
        try:
            while True:
                ok, frame_l, frame_r = cam.read()
                if not ok or frame_l is None or frame_r is None:
                    break

                rect_l, _, disparity, points_3d = processor.process(frame_l, frame_r)
                disp_vis = processor.visualize_disparity(disparity)
                fps = fps_counter.update()

                px, py = probe_point
                pt3d = processor.get_point_3d(points_3d, disparity, px, py, radius=6)

                left_vis = rect_l.copy()
                cv2.drawMarker(left_vis, (px, py), (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
                cv2.drawMarker(disp_vis, (px, py), (255, 255, 255), cv2.MARKER_CROSS, 18, 2)

                if pt3d is not None:
                    x_m, y_m, z_m = pt3d
                    depth_label = f"Titik ({px},{py}): Z={z_m:.2f}m | X={x_m:+.2f}m Y={y_m:+.2f}m"
                else:
                    depth_label = f"Titik ({px},{py}): Kedalaman tidak terbaca"

                combined = np.hstack([left_vis, disp_vis])
                cv2.putText(
                    combined,
                    f"FPS: {fps:.1f} | Baseline: {processor.baseline_m * 100:.2f} cm",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.68,
                    (0, 255, 255),
                    2,
                )
                cv2.putText(
                    combined,
                    depth_label,
                    (12, 56),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    combined,
                    "Klik gambar untuk cek jarak titik | Tekan [q] Keluar",
                    (12, combined.shape[0] - 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    1,
                )

                cv2.imshow(window_name, combined)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27) or is_window_closed(window_name):
                    break
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    print("=" * 60)
    print("UJI PETA DISPARITAS & KEDALAMAN 3D STEREO VISION")
    print("=" * 60)
    try:
        run_stereo_depth_preview()
    except Exception as exc:
        print(f"\n[ERROR] {exc}")
