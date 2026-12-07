"""
camera.py
---------
Modul pengelolaan kamera Stereo Camera secara langsung (Live Camera).

Modul ini dirancang agar mudah disesuaikan dengan berbagai jenis Stereo Camera
yang tersedia di laboratorium setelah model kameranya diketahui:
1. "dual_index"   : Stereo Camera muncul sebagai 2 perangkat kamera terpisah di Windows.
2. "side_by_side" : Stereo Camera muncul sebagai 1 perangkat UVC dengan gambar kiri-kanan gabungan.
3. "top_bottom"   : Stereo Camera muncul sebagai 1 perangkat UVC dengan gambar atas-bawah gabungan.
4. "custom_sdk"   : Template untuk kamera yang wajib memakai SDK khusus pabrikan
                    (misalnya Intel RealSense, Stereolabs ZED, atau OAK-D).

File ini juga dapat dijalankan langsung (`python camera.py`) untuk memindai
indeks kamera yang terhubung dan menguji tampilan live kiri-kanan beserta FPS.
"""

from __future__ import annotations

from collections import deque
import time
from typing import Any

import cv2
import numpy as np


CAMERA_CONFIG: dict[str, Any] = {
    "mode": "dual_index",
    "left_index": 2,
    "right_index": 3,
    "single_device_index": 0,
    "swap_left_right": False,
    "frame_width": 640,
    "frame_height": 480,
    "fps": 30,
    "backend": "dshow",
    "warmup_frames": 5,
}


def resolve_backend(backend_name: str) -> int:
    """Mengubah nama backend string menjadi konstanta VideoCapture OpenCV."""
    mapping = {
        "dshow": cv2.CAP_DSHOW,
        "msmf": cv2.CAP_MSMF,
        "any": cv2.CAP_ANY,
    }
    return mapping.get(backend_name.lower(), cv2.CAP_ANY)


def is_window_closed(window_name: str) -> bool:
    """Memeriksa apakah jendela OpenCV sudah ditutup melalui tombol X."""
    try:
        return cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


class FPSCounter:
    """Penghitung FPS (Frame Per Second) real-time menggunakan jendela geser."""

    def __init__(self, window_size: int = 20) -> None:
        self._timestamps: deque[float] = deque(maxlen=max(2, window_size))
        self.fps: float = 0.0

    def update(self) -> float:
        """Catat timestamp frame saat ini dan kembalikan nilai FPS terbaru."""
        now = time.perf_counter()
        self._timestamps.append(now)
        if len(self._timestamps) >= 2:
            elapsed = self._timestamps[-1] - self._timestamps[0]
            if elapsed > 0.0:
                self.fps = (len(self._timestamps) - 1) / elapsed
        return self.fps


def scan_available_cameras(
    max_index: int = 5,
    backend: str = "dshow",
) -> list[dict[str, Any]]:
    """
    Memindai indeks kamera OpenCV dari 0 hingga `max_index` untuk membantu
    menemukan indeks kamera yang terhubung di komputer laboratorium.
    """
    api_pref = resolve_backend(backend)
    found: list[dict[str, Any]] = []

    for idx in range(max_index + 1):
        cap = cv2.VideoCapture(idx, api_pref)
        if not cap.isOpened():
            cap.release()
            continue

        ok, frame = cap.read()
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if ok and frame is not None:
            height, width = frame.shape[:2]

        found.append(
            {
                "index": idx,
                "readable": bool(ok and frame is not None),
                "width": width,
                "height": height,
            }
        )
        cap.release()

    return found


class StereoCamera:
    """
    Antarmuka terpadu untuk membaca frame dari Stereo Camera maupun Single Camera.

    Mendukung mode dual_index, side_by_side, top_bottom, serta menyediakan titik
    ekstensi untuk custom_sdk apabila kamera lab memakai SDK khusus pabrikan.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config: dict[str, Any] = dict(CAMERA_CONFIG)
        if config:
            self.config.update(config)

        self._cap_left: cv2.VideoCapture | None = None
        self._cap_right: cv2.VideoCapture | None = None
        self._cap_single: cv2.VideoCapture | None = None
        self._single_only: bool = False
        self._is_open: bool = False
        self._sdk_handle: Any = None

    @property
    def mode(self) -> str:
        return str(self.config["mode"]).lower()

    @property
    def swap_left_right(self) -> bool:
        return bool(self.config.get("swap_left_right", False))

    @swap_left_right.setter
    def swap_left_right(self, value: bool) -> None:
        self.config["swap_left_right"] = bool(value)

    def __enter__(self) -> "StereoCamera":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()

    def _configure_capture(self, cap: cv2.VideoCapture, width: int, height: int) -> None:
        """Mengatur resolusi dan target FPS pada objek VideoCapture OpenCV."""
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, int(self.config["fps"]))

    def open(self, single_only: bool = False) -> None:
        """
        Membuka koneksi ke kamera.

        Parameter:
            single_only: Jika True pada mode 'dual_index', hanya membuka kamera kiri
                         (berguna saat menguji Single Camera dengan 1 webcam saja).
        """
        if self._is_open:
            return

        self._single_only = single_only
        mode = self.mode
        backend_flag = resolve_backend(str(self.config["backend"]))
        req_w = int(self.config["frame_width"])
        req_h = int(self.config["frame_height"])

        if mode == "dual_index":
            left_idx = int(self.config["left_index"])
            right_idx = int(self.config["right_index"])

            if not single_only and left_idx == right_idx:
                raise ValueError(
                    "Konfigurasi 'dual_index' tidak valid: left_index dan right_index "
                    f"sama ({left_idx}). Gunakan 2 indeks berbeda atau ubah mode ke 'side_by_side'."
                )

            self._cap_left = cv2.VideoCapture(left_idx, backend_flag)
            if not self._cap_left.isOpened():
                self._cap_left.release()
                self._cap_left = None
                raise RuntimeError(
                    f"Gagal membuka kamera kiri pada indeks {left_idx}. "
                    "Pastikan kabel USB terpasang, tidak dipakai aplikasi lain, "
                    "dan cek indeks kamera dengan menjalankan `python camera.py`."
                )
            self._configure_capture(self._cap_left, req_w, req_h)

            if not single_only:
                self._cap_right = cv2.VideoCapture(right_idx, backend_flag)
                if not self._cap_right.isOpened():
                    self.release()
                    raise RuntimeError(
                        f"Gagal membuka kamera kanan pada indeks {right_idx}. "
                        "Jika Stereo Camera Anda hanya terbaca sebagai 1 perangkat USB, "
                        "ubah mode di camera.py ke 'side_by_side'."
                    )
                self._configure_capture(self._cap_right, req_w, req_h)

        elif mode in ("side_by_side", "top_bottom"):
            dev_idx = int(self.config["single_device_index"])
            self._cap_single = cv2.VideoCapture(dev_idx, backend_flag)
            if not self._cap_single.isOpened():
                self._cap_single.release()
                self._cap_single = None
                raise RuntimeError(
                    f"Gagal membuka Stereo Camera pada indeks {dev_idx} (mode '{mode}'). "
                    "Periksa koneksi USB dan jalankan `python camera.py` untuk memindai indeks."
                )

            if mode == "side_by_side":
                self._configure_capture(self._cap_single, req_w * 2, req_h)
            else:
                self._configure_capture(self._cap_single, req_w, req_h * 2)

        elif mode == "custom_sdk":
            self._init_custom_sdk()

        else:
            raise ValueError(
                f"Mode kamera tidak dikenal: '{mode}'. "
                "Pilihan yang didukung: 'dual_index', 'side_by_side', 'top_bottom', 'custom_sdk'."
            )

        self._is_open = True
        self._warmup()

    def _warmup(self) -> None:
        """Membaca beberapa frame awal agar eksposur dan buffer kamera stabil."""
        warmup_count = max(0, int(self.config.get("warmup_frames", 5)))
        for _ in range(warmup_count):
            if self._single_only:
                self.read_single()
            else:
                self.read()

    def read(self) -> tuple[bool, np.ndarray | None, np.ndarray | None]:
        """
        Membaca pasangan frame (frame_left, frame_right) secara langsung.

        Mengembalikan:
            (berhasil, frame_left, frame_right)
        """
        if not self._is_open:
            raise RuntimeError("Kamera belum dibuka. Panggil method open() terlebih dahulu.")

        if self._single_only and self.mode == "dual_index":
            raise RuntimeError(
                "Kamera dibuka dalam mode single_only; gunakan read_single() atau buka tanpa single_only."
            )

        mode = self.mode

        if mode == "dual_index":
            assert self._cap_left is not None and self._cap_right is not None
            # grab() berurutan sebelum retrieve() untuk meminimalkan jeda waktu antar kamera
            grab_l = self._cap_left.grab()
            grab_r = self._cap_right.grab()
            if not (grab_l and grab_r):
                return False, None, None

            ok_l, frame_l = self._cap_left.retrieve()
            ok_r, frame_r = self._cap_right.retrieve()
            if not (ok_l and ok_r) or frame_l is None or frame_r is None:
                return False, None, None

        elif mode == "side_by_side":
            assert self._cap_single is not None
            ok, combined = self._cap_single.read()
            if not ok or combined is None:
                return False, None, None
            mid_x = combined.shape[1] // 2
            frame_l = combined[:, :mid_x].copy()
            frame_r = combined[:, mid_x:].copy()

        elif mode == "top_bottom":
            assert self._cap_single is not None
            ok, combined = self._cap_single.read()
            if not ok or combined is None:
                return False, None, None
            mid_y = combined.shape[0] // 2
            frame_l = combined[:mid_y, :].copy()
            frame_r = combined[mid_y:, :].copy()

        elif mode == "custom_sdk":
            ok, frame_l, frame_r = self._read_custom_sdk()
            if not ok or frame_l is None or frame_r is None:
                return False, None, None

        else:
            return False, None, None

        if self.swap_left_right:
            frame_l, frame_r = frame_r, frame_l

        return True, frame_l, frame_r

    def read_single(self) -> tuple[bool, np.ndarray | None]:
        """
        Membaca 1 frame saja (lensa kiri) untuk mode Single Camera.
        """
        if not self._is_open:
            raise RuntimeError("Kamera belum dibuka. Panggil method open() terlebih dahulu.")

        if self.mode == "dual_index" and self._single_only:
            assert self._cap_left is not None
            ok, frame_l = self._cap_left.read()
            if not ok or frame_l is None:
                return False, None
            return True, frame_l

        ok, frame_l, _ = self.read()
        return ok, frame_l

    def release(self) -> None:
        """Menutup dan membebaskan semua resource kamera."""
        if self._cap_left is not None:
            self._cap_left.release()
            self._cap_left = None
        if self._cap_right is not None:
            self._cap_right.release()
            self._cap_right = None
        if self._cap_single is not None:
            self._cap_single.release()
            self._cap_single = None
        if self.mode == "custom_sdk" and self._is_open:
            self._release_custom_sdk()
        self._is_open = False

    def _init_custom_sdk(self) -> None:
        """
        [SESUAIKAN DI LAB JIKA PERLU]
        Inisialisasi SDK khusus pabrikan (misal pyrealsense2 / pyzed / depthai).
        Simpan objek pipeline/camera di `self._sdk_handle`.
        """
        raise NotImplementedError(
            "Mode 'custom_sdk' dipilih, tetapi metode _init_custom_sdk() belum diisi.\n"
            "Jika Stereo Camera laboratorium membutuhkan SDK khusus (misal RealSense, ZED, "
            "atau OAK-D), isi metode _init_custom_sdk(), _read_custom_sdk(), dan "
            "_release_custom_sdk() di file camera.py sesuai dokumentasi SDK kamera."
        )

    def _read_custom_sdk(self) -> tuple[bool, np.ndarray | None, np.ndarray | None]:
        """
        [SESUAIKAN DI LAB JIKA PERLU]
        Ambil frame BGR kiri dan kanan dari `self._sdk_handle` lalu kembalikan:
        (True, frame_left_bgr, frame_right_bgr).
        """
        raise NotImplementedError(
            "Metode _read_custom_sdk() di camera.py belum diimplementasikan."
        )

    def _release_custom_sdk(self) -> None:
        """
        [SESUAIKAN DI LAB JIKA PERLU]
        Hentikan stream / tutup kamera pada SDK khusus di sini.
        """
        self._sdk_handle = None


def run_camera_preview(custom_config: dict[str, Any] | None = None) -> None:
    """
    Menjalankan jendela preview langsung Stereo Camera (Kiri & Kanan) beserta FPS.
    Tekan 's' untuk menukar posisi kiri/kanan sementara, dan 'q' / ESC untuk keluar.
    """
    cam = StereoCamera(custom_config)
    print("\nMembuka Stereo Camera...")
    print(f"Konfigurasi aktif: mode={cam.mode}, swap_left_right={cam.swap_left_right}")

    cam.open(single_only=False)
    fps_counter = FPSCounter()
    window_name = "Preview Stereo Camera (Kiri | Kanan)"

    try:
        while True:
            ok, frame_l, frame_r = cam.read()
            if not ok or frame_l is None or frame_r is None:
                print("[PERINGATAN] Gagal membaca frame dari Stereo Camera.")
                break

            fps = fps_counter.update()

            if frame_l.shape[0] != frame_r.shape[0]:
                target_h = min(frame_l.shape[0], frame_r.shape[0])
                frame_l = cv2.resize(
                    frame_l,
                    (int(frame_l.shape[1] * target_h / frame_l.shape[0]), target_h),
                )
                frame_r = cv2.resize(
                    frame_r,
                    (int(frame_r.shape[1] * target_h / frame_r.shape[0]), target_h),
                )

            left_disp = frame_l.copy()
            right_disp = frame_r.copy()
            h_l, w_l = left_disp.shape[:2]
            h_r, w_r = right_disp.shape[:2]

            cv2.putText(
                left_disp,
                f"KIRI ({w_l}x{h_l}) | FPS: {fps:.1f}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                right_disp,
                f"KANAN ({w_r}x{h_r}) | Swap(s): {cam.swap_left_right}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )

            combined = np.hstack([left_disp, right_disp])
            cv2.putText(
                combined,
                "Tekan [s] Tukar Kiri/Kanan | [q] Keluar",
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
            if key == ord("s"):
                cam.swap_left_right = not cam.swap_left_right
                print(f"swap_left_right diubah sementara menjadi: {cam.swap_left_right}")
    finally:
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    print("=" * 60)
    print("PEMINDAIAN & UJI STEREO CAMERA")
    print("=" * 60)
    print("Memindai indeks kamera yang tersedia (0..5)...")
    detected = scan_available_cameras(max_index=5, backend=str(CAMERA_CONFIG["backend"]))
    if not detected:
        print("Tidak ada kamera OpenCV yang terdeteksi pada indeks 0..5.")
    else:
        for info in detected:
            status = "siap dibaca" if info["readable"] else "terbuka tapi belum ada frame"
            print(
                f"  - Indeks {info['index']}: {info['width']}x{info['height']} ({status})"
            )

    print("\nPilihan uji:")
    print("  1. Jalankan preview sesuai CAMERA_CONFIG di camera.py")
    print("  2. Masukkan mode & indeks uji sementara (untuk pengecekan di lab)")
    choice = input("Pilih [1/2, default 1]: ").strip()

    try:
        if choice == "2":
            mode_in = input("Mode [dual_index / side_by_side / top_bottom]: ").strip() or "dual_index"
            custom = dict(CAMERA_CONFIG)
            custom["mode"] = mode_in
            if mode_in == "dual_index":
                l_in = input(f"Indeks kamera KIRI [default {CAMERA_CONFIG['left_index']}]: ").strip()
                r_in = input(f"Indeks kamera KANAN [default {CAMERA_CONFIG['right_index']}]: ").strip()
                if l_in:
                    custom["left_index"] = int(l_in)
                if r_in:
                    custom["right_index"] = int(r_in)
            elif mode_in in ("side_by_side", "top_bottom"):
                s_in = input(
                    f"Indeks perangkat tunggal [default {CAMERA_CONFIG['single_device_index']}]: "
                ).strip()
                if s_in:
                    custom["single_device_index"] = int(s_in)
            run_camera_preview(custom)
        else:
            run_camera_preview()
    except Exception as exc:
        print(f"\n[ERROR] {exc}")
