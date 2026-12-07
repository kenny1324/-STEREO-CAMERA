"""
calibration.py
--------------
Modul kalibrasi Stereo Camera menggunakan pola papan catur (checkerboard).

Fitur:
1. Mendeteksi sudut dalam (inner corners) checkerboard pada kedua kamera secara real-time.
2. Menghitung parameter intrinsik masing-masing kamera (K_left, dist_left, K_right, dist_right).
3. Menghitung parameter ekstrinsik stereo (R, T, E, F) serta matriks rektifikasi
   (R1, R2, P1, P2, Q) dan baseline dalam meter.
4. Menyimpan hasil kalibrasi ke `calibration_data/stereo_calibration.npz` lalu
   memverifikasi bahwa file berhasil disimpan dan dapat dimuat kembali.
5. Menampilkan ringkasan hasil kalibrasi dan preview garis epipolar rektifikasi.

Dapat dijalankan langsung: `python calibration.py`
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from camera import FPSCounter, StereoCamera, is_window_closed


CALIBRATION_DIR = Path(__file__).resolve().parent / "calibration_data"
DEFAULT_CALIBRATION_FILE = CALIBRATION_DIR / "stereo_calibration.npz"

CALIBRATION_CONFIG: dict[str, Any] = {
    "pattern_size": (9, 6),
    "square_size_m": 0.025,
    "recommended_pairs": 15,
    "min_pairs": 10,
}

SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
STEREO_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)


def create_object_points(
    pattern_size: tuple[int, int],
    square_size_m: float,
) -> np.ndarray:
    """
    Membuat koordinat 3D nyata (X, Y, Z=0) sudut-sudut checkerboard dalam satuan meter.
    """
    cols, rows = pattern_size
    objp = np.zeros((rows * cols, 3), np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp[:, :2] = grid * float(square_size_m)
    return objp


def detect_checkerboard(
    gray: np.ndarray,
    pattern_size: tuple[int, int],
) -> tuple[bool, np.ndarray | None]:
    """
    Mendeteksi sudut dalam checkerboard pada citra grayscale dan memperhalus
    posisinya hingga tingkat sub-piksel.
    """
    flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
        | cv2.CALIB_CB_FAST_CHECK
    )
    found, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    if not found or corners is None:
        return False, None

    refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), SUBPIX_CRITERIA)
    return True, refined


def calibrate_stereo(
    objpoints: list[np.ndarray],
    imgpoints_left: list[np.ndarray],
    imgpoints_right: list[np.ndarray],
    image_size: tuple[int, int],
    pattern_size: tuple[int, int],
    square_size_m: float,
) -> dict[str, Any]:
    """
    Menjalankan kalibrasi intrinsik tiap kamera, kalibrasi ekstrinsik stereo,
    serta perhitungan matriks rektifikasi (R1, R2, P1, P2, Q).
    """
    if len(objpoints) < 3:
        raise ValueError("Jumlah pasangan checkerboard minimal 3 untuk kalibrasi.")

    # CALIB_FIX_K3 mencegah overfitting distorsi orde tinggi saat checkerboard tidak mengisi tepi frame
    intrinsic_flags = cv2.CALIB_FIX_K3

    rms_left, K_left, dist_left, _, _ = cv2.calibrateCamera(
        objpoints, imgpoints_left, image_size, None, None, flags=intrinsic_flags
    )

    rms_right, K_right, dist_right, _, _ = cv2.calibrateCamera(
        objpoints, imgpoints_right, image_size, None, None, flags=intrinsic_flags
    )

    rms_stereo, K_left, dist_left, K_right, dist_right, R, T, E, F = cv2.stereoCalibrate(
        objpoints,
        imgpoints_left,
        imgpoints_right,
        K_left,
        dist_left,
        K_right,
        dist_right,
        image_size,
        criteria=STEREO_CRITERIA,
        flags=cv2.CALIB_FIX_INTRINSIC,
    )

    # alpha=0 memangkas tepi hitam hasil distorsi agar deteksi HOG tidak terganggu
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K_left,
        dist_left,
        K_right,
        dist_right,
        image_size,
        R,
        T,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0,
    )

    baseline_m = float(np.linalg.norm(T))

    return {
        "K_left": K_left,
        "dist_left": dist_left,
        "K_right": K_right,
        "dist_right": dist_right,
        "R": R,
        "T": T,
        "E": E,
        "F": F,
        "R1": R1,
        "R2": R2,
        "P1": P1,
        "P2": P2,
        "Q": Q,
        "roi1": np.array(roi1, dtype=np.int32),
        "roi2": np.array(roi2, dtype=np.int32),
        "image_size": np.array(image_size, dtype=np.int32),
        "pattern_size": np.array(pattern_size, dtype=np.int32),
        "square_size_m": np.array([square_size_m], dtype=np.float64),
        "baseline_m": np.array([baseline_m], dtype=np.float64),
        "rms_left": np.array([rms_left], dtype=np.float64),
        "rms_right": np.array([rms_right], dtype=np.float64),
        "rms_stereo": np.array([rms_stereo], dtype=np.float64),
        "num_pairs": np.array([len(objpoints)], dtype=np.int32),
        "calibrated_at": np.array([datetime.now().isoformat(timespec="seconds")]),
    }


def save_calibration(
    calib_data: dict[str, Any],
    filepath: str | Path = DEFAULT_CALIBRATION_FILE,
) -> Path:
    """
    Menyimpan hasil kalibrasi ke file .npz lalu membaca ulang untuk memastikan
    data benar-benar tersimpan dan valid.
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **calib_data)

    loaded = load_calibration(path)
    required_keys = (
        "K_left",
        "dist_left",
        "K_right",
        "dist_right",
        "R",
        "T",
        "R1",
        "R2",
        "P1",
        "P2",
        "Q",
        "image_size",
        "baseline_m",
    )
    for key in required_keys:
        if key not in loaded or loaded[key].size == 0:
            raise IOError(f"Verifikasi penyimpanan kalibrasi gagal pada kunci '{key}'.")

    return path


def load_calibration(filepath: str | Path = DEFAULT_CALIBRATION_FILE) -> dict[str, Any]:
    """Memuat file kalibrasi stereo (.npz) yang tersimpan."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"File kalibrasi tidak ditemukan di: {path}\n"
            "Jalankan kalibrasi checkerboard terlebih dahulu (Menu 2 atau `python calibration.py`)."
        )

    with np.load(path, allow_pickle=False) as archive:
        data: dict[str, Any] = {key: archive[key] for key in archive.files}

    return data


def _scalar(value: Any) -> float:
    arr = np.asarray(value).ravel()
    return float(arr[0])


def print_calibration_summary(
    calib_data: dict[str, Any],
    filepath: str | Path = DEFAULT_CALIBRATION_FILE,
) -> None:
    """Menampilkan ringkasan parameter intrinsik, ekstrinsik, dan status penyimpanan."""
    K_l = calib_data["K_left"]
    K_r = calib_data["K_right"]
    dist_l = calib_data["dist_left"].ravel()
    dist_r = calib_data["dist_right"].ravel()
    R = calib_data["R"]
    T = calib_data["T"].ravel()

    rms_l = _scalar(calib_data["rms_left"])
    rms_r = _scalar(calib_data["rms_right"])
    rms_s = _scalar(calib_data["rms_stereo"])
    baseline_m = _scalar(calib_data["baseline_m"])
    img_w, img_h = [int(v) for v in calib_data["image_size"].ravel()[:2]]
    pat_c, pat_r = [int(v) for v in calib_data["pattern_size"].ravel()[:2]]
    sq_cm = _scalar(calib_data["square_size_m"]) * 100.0
    num_pairs = int(_scalar(calib_data["num_pairs"]))
    cal_time = str(calib_data["calibrated_at"].ravel()[0]) if "calibrated_at" in calib_data else "-"

    print("\n" + "=" * 64)
    print("HASIL KALIBRASI STEREO CAMERA")
    print("=" * 64)
    print(f"File tersimpan     : {Path(filepath)}")
    print(f"Waktu kalibrasi    : {cal_time}")
    print(f"Resolusi gambar    : {img_w} x {img_h} piksel")
    print(f"Checkerboard       : {pat_c} x {pat_r} sudut dalam (ukuran kotak {sq_cm:.2f} cm)")
    print(f"Pasangan gambar    : {num_pairs} pasang")
    print("-" * 64)
    print(f"RMS Error Kiri     : {rms_l:.4f} piksel")
    print(f"RMS Error Kanan    : {rms_r:.4f} piksel")
    print(f"RMS Error Stereo   : {rms_s:.4f} piksel  ", end="")
    if rms_s < 0.5:
        print("(Sangat Baik)")
    elif rms_s < 1.0:
        print("(Cukup Baik)")
    else:
        print("(Tinggi - disarankan kalibrasi ulang dengan posisi papan lebih variatif)")

    print("-" * 64)
    print("Parameter Intrinsik Kamera Kiri (K_left):")
    print(f"  fx = {K_l[0, 0]:.2f} px, fy = {K_l[1, 1]:.2f} px, cx = {K_l[0, 2]:.2f}, cy = {K_l[1, 2]:.2f}")
    print(f"  Distorsi (k1, k2, p1, p2, k3): {np.round(dist_l[:5], 5)}")

    print("Parameter Intrinsik Kamera Kanan (K_right):")
    print(f"  fx = {K_r[0, 0]:.2f} px, fy = {K_r[1, 1]:.2f} px, cx = {K_r[0, 2]:.2f}, cy = {K_r[1, 2]:.2f}")
    print(f"  Distorsi (k1, k2, p1, p2, k3): {np.round(dist_r[:5], 5)}")

    print("-" * 64)
    print("Parameter Ekstrinsik Stereo:")
    print(f"  Baseline (jarak antar lensa): {baseline_m:.4f} m ({baseline_m * 100.0:.2f} cm)")
    print(f"  Vektor Translasi T (meter)  : [{T[0]:.5f}, {T[1]:.5f}, {T[2]:.5f}]")
    print("  Matriks Rotasi R:")
    for row in R:
        print(f"    [{row[0]: .6f}  {row[1]: .6f}  {row[2]: .6f}]")

    if T[0] > 0:
        print("\n[PERINGATAN PENTING] Nilai T[0] bernilai POSITIF!")
        print(
            "Hal ini biasanya menandakan gambar kamera Kiri dan Kanan tertukar.\n"
            "Ubah `swap_left_right: True` di file camera.py lalu ulangi kalibrasi,\n"
            "karena perhitungan disparitas stereo membutuhkan kamera Kiri berada di sebelah kiri."
        )
    print("=" * 64)


def preview_rectified_epipolar(
    calib_data: dict[str, Any],
    camera_config: dict[str, Any] | None = None,
) -> None:
    """
    Menampilkan hasil rektifikasi kamera kiri dan kanan secara langsung lengkap
    dengan garis horizontal hijau (garis epipolar) untuk verifikasi visual.
    """
    img_w, img_h = [int(v) for v in calib_data["image_size"].ravel()[:2]]
    map1_l, map2_l = cv2.initUndistortRectifyMap(
        calib_data["K_left"],
        calib_data["dist_left"],
        calib_data["R1"],
        calib_data["P1"],
        (img_w, img_h),
        cv2.CV_16SC2,
    )
    map1_r, map2_r = cv2.initUndistortRectifyMap(
        calib_data["K_right"],
        calib_data["dist_right"],
        calib_data["R2"],
        calib_data["P2"],
        (img_w, img_h),
        cv2.CV_16SC2,
    )

    window_name = "Verifikasi Rektifikasi (Garis Epipolar) - Tekan [q] Keluar"
    fps_counter = FPSCounter()

    with StereoCamera(camera_config) as cam:
        while True:
            ok, frame_l, frame_r = cam.read()
            if not ok or frame_l is None or frame_r is None:
                break

            rect_l = cv2.remap(frame_l, map1_l, map2_l, cv2.INTER_LINEAR)
            rect_r = cv2.remap(frame_r, map1_r, map2_r, cv2.INTER_LINEAR)
            fps = fps_counter.update()

            combined = np.hstack([rect_l, rect_r])
            for y in range(40, combined.shape[0], 40):
                cv2.line(combined, (0, y), (combined.shape[1], y), (0, 220, 0), 1)

            cv2.putText(
                combined,
                f"Rektifikasi Epipolar | FPS: {fps:.1f} | Tekan [q] Keluar",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )
            cv2.imshow(window_name, combined)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or is_window_closed(window_name):
                break

    cv2.destroyAllWindows()


def _prompt_checkerboard_settings() -> tuple[tuple[int, int], float]:
    """Meminta konfirmasi ukuran checkerboard dari pengguna di terminal."""
    def_cols, def_rows = CALIBRATION_CONFIG["pattern_size"]
    def_sq_cm = float(CALIBRATION_CONFIG["square_size_m"]) * 100.0

    print("\nPengaturan Pola Checkerboard (tekan Enter untuk nilai default):")
    cols_str = input(f"  Jumlah sudut dalam HORIZONTAL (kolom) [default {def_cols}]: ").strip()
    rows_str = input(f"  Jumlah sudut dalam VERTIKAL (baris)   [default {def_rows}]: ").strip()
    sq_str = input(f"  Ukuran 1 sisi kotak dalam cm           [default {def_sq_cm:.1f}]: ").strip()

    cols = int(cols_str) if cols_str else def_cols
    rows = int(rows_str) if rows_str else def_rows
    sq_cm = float(sq_str.replace(",", ".")) if sq_str else def_sq_cm

    if cols < 2 or rows < 2 or sq_cm <= 0:
        raise ValueError("Ukuran checkerboard atau panjang kotak tidak valid.")

    return (cols, rows), sq_cm / 100.0


def run_interactive_calibration(
    save_path: str | Path = DEFAULT_CALIBRATION_FILE,
    camera_config: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """
    Menjalankan proses pengambilan gambar checkerboard secara live dan menghitung
    parameter kalibrasi Stereo Camera.
    """
    pattern_size, square_size_m = _prompt_checkerboard_settings()
    rec_pairs = int(CALIBRATION_CONFIG["recommended_pairs"])
    min_pairs = int(CALIBRATION_CONFIG["min_pairs"])

    objp = create_object_points(pattern_size, square_size_m)
    objpoints: list[np.ndarray] = []
    imgpoints_left: list[np.ndarray] = []
    imgpoints_right: list[np.ndarray] = []
    image_size: tuple[int, int] | None = None

    print("\nPetunjuk Kalibrasi:")
    print("  1. Arahkan papan checkerboard agar terlihat penuh oleh KEDUA kamera.")
    print("  2. Tekan [SPASI] saat garis sudut berwarna terdeteksi di kiri & kanan.")
    print(f"  3. Kumpulkan minimal {min_pairs} pasang (disarankan {rec_pairs}+) dengan")
    print("     posisi kiri/kanan/atas/bawah, dekat/jauh, dan sedikit miring.")
    print("  4. Tekan [c] untuk menghitung & menyimpan kalibrasi.")
    print("  5. Tekan [r] untuk reset sampel, [q] / [ESC] untuk batal.\n")

    window_name = "Kalibrasi Stereo Camera - Checkerboard"
    fps_counter = FPSCounter()
    flash_until = 0.0
    calib_result: dict[str, Any] | None = None

    with StereoCamera(camera_config) as cam:
        try:
            while True:
                ok, frame_l, frame_r = cam.read()
                if not ok or frame_l is None or frame_r is None:
                    print("[PERINGATAN] Frame kamera gagal dibaca.")
                    break

                if image_size is None:
                    image_size = (frame_l.shape[1], frame_l.shape[0])
                elif (frame_r.shape[1], frame_r.shape[0]) != image_size:
                    raise ValueError(
                        "Resolusi kamera Kiri dan Kanan tidak sama! "
                        f"Kiri={image_size}, Kanan={(frame_r.shape[1], frame_r.shape[0])}."
                    )

                gray_l = cv2.cvtColor(frame_l, cv2.COLOR_BGR2GRAY)
                gray_r = cv2.cvtColor(frame_r, cv2.COLOR_BGR2GRAY)

                found_l, corners_l = detect_checkerboard(gray_l, pattern_size)
                found_r, corners_r = detect_checkerboard(gray_r, pattern_size)
                both_found = found_l and found_r

                vis_l = frame_l.copy()
                vis_r = frame_r.copy()
                if found_l and corners_l is not None:
                    cv2.drawChessboardCorners(vis_l, pattern_size, corners_l, found_l)
                if found_r and corners_r is not None:
                    cv2.drawChessboardCorners(vis_r, pattern_size, corners_r, found_r)

                fps = fps_counter.update()
                combined = np.hstack([vis_l, vis_r])

                now = time.perf_counter()
                if now < flash_until:
                    cv2.rectangle(
                        combined,
                        (0, 0),
                        (combined.shape[1] - 1, combined.shape[0] - 1),
                        (0, 255, 0),
                        6,
                    )

                status_color = (0, 255, 0) if both_found else (0, 140, 255)
                status_text = (
                    "SIAP TANGKAP [SPASI]"
                    if both_found
                    else "Arahkan checkerboard ke kedua kamera"
                )

                cv2.putText(
                    combined,
                    f"Sampel: {len(objpoints)}/{rec_pairs} (min {min_pairs}) | FPS: {fps:.1f}",
                    (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2,
                )
                cv2.putText(
                    combined,
                    status_text,
                    (12, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    status_color,
                    2,
                )
                cv2.putText(
                    combined,
                    "[SPASI] Tangkap | [c] Kalibrasi & Simpan | [r] Reset | [q] Batal",
                    (12, combined.shape[0] - 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    1,
                )

                cv2.imshow(window_name, combined)
                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), 27) or is_window_closed(window_name):
                    print("Kalibrasi dibatalkan oleh pengguna.")
                    break

                if key == ord("r"):
                    objpoints.clear()
                    imgpoints_left.clear()
                    imgpoints_right.clear()
                    print("Daftar sampel gambar di-reset ke 0.")

                elif key == ord(" "):
                    if both_found and corners_l is not None and corners_r is not None:
                        objpoints.append(objp.copy())
                        imgpoints_left.append(corners_l)
                        imgpoints_right.append(corners_r)
                        flash_until = time.perf_counter() + 0.35
                        print(f"Pasangan ke-{len(objpoints)} tersimpan.")
                    else:
                        print(
                            "Checkerboard belum terdeteksi pada kedua kamera secara bersamaan."
                        )

                elif key == ord("c"):
                    if len(objpoints) < min_pairs:
                        print(
                            f"Sampel baru {len(objpoints)}. Kumpulkan minimal {min_pairs} "
                            "pasang gambar sebelum menjalankan kalibrasi."
                        )
                        continue

                    assert image_size is not None
                    print("\nMenghitung parameter kalibrasi stereo, mohon tunggu...")
                    calib_result = calibrate_stereo(
                        objpoints,
                        imgpoints_left,
                        imgpoints_right,
                        image_size,
                        pattern_size,
                        square_size_m,
                    )
                    saved_path = save_calibration(calib_result, save_path)
                    print(f"[SUKSES] Parameter kalibrasi berhasil disimpan dan diverifikasi di: {saved_path}")
                    print_calibration_summary(calib_result, saved_path)
                    break
        finally:
            cv2.destroyAllWindows()

    if calib_result is not None:
        lihat_epipolar = input(
            "\nTampilkan preview garis epipolar untuk memverifikasi hasil rektifikasi? (y/n): "
        ).strip().lower()
        if lihat_epipolar == "y":
            preview_rectified_epipolar(calib_result, camera_config)

    return calib_result


if __name__ == "__main__":
    print("=" * 60)
    print("MODUL KALIBRASI STEREO CAMERA (CHECKERBOARD)")
    print("=" * 60)
    print("  1. Jalankan kalibrasi baru dengan kamera live")
    print("  2. Periksa & tampilkan hasil kalibrasi yang sudah tersimpan")
    menu_choice = input("Pilih [1/2, default 1]: ").strip()

    try:
        if menu_choice == "2":
            loaded_data = load_calibration(DEFAULT_CALIBRATION_FILE)
            print_calibration_summary(loaded_data, DEFAULT_CALIBRATION_FILE)
        else:
            run_interactive_calibration(DEFAULT_CALIBRATION_FILE)
    except Exception as exc:
        print(f"\n[ERROR] {exc}")
