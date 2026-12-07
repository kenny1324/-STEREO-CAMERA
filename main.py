"""
main.py
-------
Program utama proyek praktikum Pengolahan Citra dan Visi Komputer (PCV):
STEREO CAMERA

Menyatukan empat persyaratan utama praktikum:
1. Kalibrasi Stereo Camera menggunakan checkerboard.
2. Pengukuran jarak, tinggi, panjang (beserta keterbatasannya), dan lebar seseorang.
3. Tampilan nilai FPS program secara langsung (real-time).
4. Perbandingan pengukuran Stereo Camera dengan Single Camera
   (mendukung pembanding pengukuran manual meteran serta grafik Matplotlib).

Jalankan dengan: `python main.py`
"""

from __future__ import annotations

import time
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np

from calibration import (
    DEFAULT_CALIBRATION_FILE,
    load_calibration,
    print_calibration_summary,
    run_interactive_calibration,
)
from camera import FPSCounter, StereoCamera, is_window_closed, run_camera_preview
from person_measurement import (
    StereoPersonMeasurer,
    StereoPersonMeasurement,
    _draw_text_box,
    run_stereo_person_measurement,
)
from single_camera import (
    DEFAULT_ASSUMED_HEIGHT_M,
    SingleCameraMeasurer,
    SingleCameraMeasurement,
    run_single_camera_measurement,
)
from stereo_vision import StereoProcessor, run_stereo_depth_preview


def _prompt_optional_float(prompt_text: str, default: float | None = None) -> float | None:
    """Membaca input angka float opsional dari pengguna (menerima koma maupun titik)."""
    while True:
        raw = input(prompt_text).strip()
        if not raw:
            return default
        try:
            value = float(raw.replace(",", "."))
            if value <= 0:
                print("  Nilai harus lebih besar dari 0. Silakan ulangi atau tekan Enter untuk melewati.")
                continue
            return value
        except ValueError:
            print("  Format angka tidak valid. Contoh yang benar: 2.50 atau 1.68")


def _draw_comparison_overlay(
    frame: np.ndarray,
    fps: float,
    samples_count: int,
    stereo_res: StereoPersonMeasurement | None,
    single_res: SingleCameraMeasurement | None,
    manual_ref: dict[str, float | None],
    flash_active: bool,
) -> np.ndarray:
    """Menggambar bounding box serta panel perbandingan Stereo vs Single Camera."""
    vis = frame.copy()

    if flash_active:
        cv2.rectangle(vis, (0, 0), (vis.shape[1] - 1, vis.shape[0] - 1), (0, 255, 0), 6)

    _draw_text_box(
        vis,
        [
            f"Mode: PERBANDINGAN STEREO vs SINGLE | FPS: {fps:.1f}",
            f"Sampel Tercatat: {samples_count} | [SPASI] Catat | [q] Selesai",
        ],
        (10, 10),
        text_color=(0, 255, 255),
        font_scale=0.53,
    )

    if stereo_res is None or single_res is None:
        _draw_text_box(
            vis,
            ["Belum ada subjek terdeteksi HOG. Berdiri tegak penuh menghadap kamera."],
            (10, vis.shape[0] - 42),
            text_color=(200, 200, 255),
        )
        return vis

    x, y, w, h = stereo_res.bbox
    box_color = (0, 255, 0) if stereo_res.distance_m is not None else (0, 165, 255)
    cv2.rectangle(vis, (x, y), (x + w, y + h), box_color, 2)

    s_dist = f"{stereo_res.distance_m:.2f}m" if stereo_res.distance_m is not None else "N/A"
    s_height = f"{stereo_res.height_m:.2f}m" if stereo_res.height_m is not None else "N/A"
    s_width = f"{stereo_res.width_m:.2f}m" if stereo_res.width_m is not None else "N/A"
    s_len = (
        f"N/A (Oklusi; Z tampak {stereo_res.visible_z_span_m:.2f}m)"
        if stereo_res.visible_z_span_m is not None
        else "N/A (Oklusi)"
    )

    m_dist = f"{single_res.distance_m:.2f}m"
    m_height = f"{single_res.height_m:.2f}m (asumsi)"
    m_width = f"{single_res.width_m:.2f}m"

    diff_dist = (
        f"{abs(stereo_res.distance_m - single_res.distance_m):.2f}m"
        if stereo_res.distance_m is not None
        else "-"
    )
    diff_height = (
        f"{abs(stereo_res.height_m - single_res.height_m):.2f}m"
        if stereo_res.height_m is not None
        else "-"
    )
    diff_width = (
        f"{abs(stereo_res.width_m - single_res.width_m):.2f}m"
        if stereo_res.width_m is not None
        else "-"
    )

    panel_lines = [
        f"STEREO -> Jarak: {s_dist} | Tinggi: {s_height} | Lebar: {s_width}",
        f"          Panjang(Z): {s_len}",
        f"SINGLE -> Jarak: {m_dist} | Tinggi: {m_height} | Lebar: {m_width}",
        "          Panjang(Z): N/A (Monokular)",
        f"SELISIH -> Jarak: {diff_dist} | Tinggi: {diff_height} | Lebar: {diff_width}",
    ]

    man_parts: list[str] = []
    if manual_ref["distance_m"] is not None:
        man_parts.append(f"Jarak: {manual_ref['distance_m']:.2f}m")
    if manual_ref["height_m"] is not None:
        man_parts.append(f"Tinggi: {manual_ref['height_m']:.2f}m")
    if manual_ref["width_m"] is not None:
        man_parts.append(f"Lebar: {manual_ref['width_m']:.2f}m")
    if man_parts:
        panel_lines.append("MANUAL (Meteran) -> " + " | ".join(man_parts))

    _draw_text_box(
        vis,
        panel_lines,
        (10, max(70, vis.shape[0] - (28 * len(panel_lines) + 20))),
        text_color=(255, 255, 255),
        font_scale=0.47,
    )
    return vis


def _print_comparison_report(
    samples: list[dict[str, Any]],
    manual_ref: dict[str, float | None],
) -> None:
    """Mencetak tabel hasil perbandingan Stereo vs Single Camera dan selisihnya."""
    print("\n" + "=" * 78)
    print("RINGKASAN PERBANDINGAN STEREO CAMERA vs SINGLE CAMERA")
    print("=" * 78)

    for idx, s in enumerate(samples, start=1):
        print(f"Sampel #{idx} (FPS saat tangkap: {s['fps']:.1f}):")
        print(
            f"  Jarak  -> Stereo: {s['stereo_distance_m']:.3f} m | "
            f"Single: {s['single_distance_m']:.3f} m | "
            f"Selisih: {abs(s['stereo_distance_m'] - s['single_distance_m']):.3f} m"
        )
        if s["stereo_height_m"] is not None:
            print(
                f"  Tinggi -> Stereo: {s['stereo_height_m']:.3f} m | "
                f"Single (asumsi): {s['single_height_m']:.3f} m | "
                f"Selisih: {abs(s['stereo_height_m'] - s['single_height_m']):.3f} m"
            )
        else:
            print(f"  Tinggi -> Stereo: N/A | Single (asumsi): {s['single_height_m']:.3f} m")

        if s["stereo_width_m"] is not None:
            print(
                f"  Lebar  -> Stereo: {s['stereo_width_m']:.3f} m | "
                f"Single: {s['single_width_m']:.3f} m | "
                f"Selisih: {abs(s['stereo_width_m'] - s['single_width_m']):.3f} m"
            )
        else:
            print(f"  Lebar  -> Stereo: N/A | Single: {s['single_width_m']:.3f} m")

        if s["visible_z_span_m"] is not None:
            print(
                f"  Panjang(Z) -> Stereo: N/A (oklusi 1 sudut; Z permukaan tampak {s['visible_z_span_m']:.3f} m) "
                "| Single: N/A (tidak ada data 3D)"
            )
        else:
            print("  Panjang(Z) -> Stereo: N/A (oklusi 1 sudut) | Single: N/A (tidak ada data 3D)")

    avg_st_d = float(np.mean([s["stereo_distance_m"] for s in samples]))
    avg_sg_d = float(np.mean([s["single_distance_m"] for s in samples]))

    st_heights = [s["stereo_height_m"] for s in samples if s["stereo_height_m"] is not None]
    avg_st_h = float(np.mean(st_heights)) if st_heights else None
    avg_sg_h = float(np.mean([s["single_height_m"] for s in samples]))

    st_widths = [s["stereo_width_m"] for s in samples if s["stereo_width_m"] is not None]
    avg_st_w = float(np.mean(st_widths)) if st_widths else None
    avg_sg_w = float(np.mean([s["single_width_m"] for s in samples]))

    print("-" * 78)
    print(f"RATA-RATA ({len(samples)} sampel):")
    print(
        f"  Jarak  -> Stereo: {avg_st_d:.3f} m | Single: {avg_sg_d:.3f} m | "
        f"|Stereo - Single|: {abs(avg_st_d - avg_sg_d):.3f} m"
    )
    if avg_st_h is not None:
        print(
            f"  Tinggi -> Stereo: {avg_st_h:.3f} m | Single: {avg_sg_h:.3f} m | "
            f"|Stereo - Single|: {abs(avg_st_h - avg_sg_h):.3f} m"
        )
    if avg_st_w is not None:
        print(
            f"  Lebar  -> Stereo: {avg_st_w:.3f} m | Single: {avg_sg_w:.3f} m | "
            f"|Stereo - Single|: {abs(avg_st_w - avg_sg_w):.3f} m"
        )

    if any(v is not None for v in manual_ref.values()):
        print("-" * 78)
        print("PERBANDINGAN TERHADAP PENGUKURAN MANUAL (METERAN):")
        if manual_ref["distance_m"] is not None:
            md = manual_ref["distance_m"]
            print(
                f"  Jarak  (Manual={md:.3f} m) -> Error Stereo: {abs(avg_st_d - md):.3f} m | "
                f"Error Single: {abs(avg_sg_d - md):.3f} m"
            )
        if manual_ref["height_m"] is not None and avg_st_h is not None:
            mh = manual_ref["height_m"]
            print(
                f"  Tinggi (Manual={mh:.3f} m) -> Error Stereo: {abs(avg_st_h - mh):.3f} m | "
                f"Error Single: {abs(avg_sg_h - mh):.3f} m"
            )
        if manual_ref["width_m"] is not None and avg_st_w is not None:
            mw = manual_ref["width_m"]
            print(
                f"  Lebar  (Manual={mw:.3f} m) -> Error Stereo: {abs(avg_st_w - mw):.3f} m | "
                f"Error Single: {abs(avg_sg_w - mw):.3f} m"
            )
    print("=" * 78)


def plot_comparison_chart(
    samples: list[dict[str, Any]],
    manual_ref: dict[str, float | None],
) -> None:
    """
    Menampilkan grafik batang sederhana perbandingan rata-rata pengukuran
    Stereo Camera, Single Camera, dan Manual (jika diisi).
    """
    metrics = ["Jarak (Z)", "Tinggi (Y)", "Lebar (X)"]
    stereo_vals = [
        float(np.mean([s["stereo_distance_m"] for s in samples])),
        float(np.mean([s["stereo_height_m"] for s in samples if s["stereo_height_m"] is not None]))
        if any(s["stereo_height_m"] is not None for s in samples)
        else 0.0,
        float(np.mean([s["stereo_width_m"] for s in samples if s["stereo_width_m"] is not None]))
        if any(s["stereo_width_m"] is not None for s in samples)
        else 0.0,
    ]
    single_vals = [
        float(np.mean([s["single_distance_m"] for s in samples])),
        float(np.mean([s["single_height_m"] for s in samples])),
        float(np.mean([s["single_width_m"] for s in samples])),
    ]

    x = np.arange(len(metrics))
    has_manual = any(v is not None for v in manual_ref.values())
    bar_width = 0.25 if has_manual else 0.35

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    bars_st = ax.bar(
        x - (bar_width if has_manual else bar_width / 2),
        stereo_vals,
        bar_width,
        label="Stereo Camera",
        color="#2a9d8f",
    )
    bars_sg = ax.bar(
        x + (0.0 if has_manual else bar_width / 2),
        single_vals,
        bar_width,
        label="Single Camera (Asumsi Tinggi)",
        color="#e9c46a",
    )

    all_bars = [bars_st, bars_sg]
    if has_manual:
        manual_vals = [
            manual_ref["distance_m"] or 0.0,
            manual_ref["height_m"] or 0.0,
            manual_ref["width_m"] or 0.0,
        ]
        bars_mn = ax.bar(
            x + bar_width,
            manual_vals,
            bar_width,
            label="Manual (Meteran)",
            color="#264653",
        )
        all_bars.append(bars_mn)

    for container in all_bars:
        for bar in container:
            h_val = bar.get_height()
            if h_val > 0:
                ax.annotate(
                    f"{h_val:.2f}m",
                    xy=(bar.get_x() + bar.get_width() / 2, h_val),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                )

    ax.set_ylabel("Ukuran (meter)")
    ax.set_title(
        f"Perbandingan Stereo Camera vs Single Camera ({len(samples)} Sampel Real-Time)\n"
        "Catatan: Panjang/Tebal tubuh (Z) tidak ditampilkan karena keterbatasan 1 sudut pandang"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.show()


def run_comparison_mode() -> None:
    """
    Menjalankan Stereo Camera dan Single Camera secara bersamaan pada feed live
    untuk membandingkan hasil pengukuran jarak, tinggi, dan lebar beserta selisihnya.
    """
    print("\n" + "-" * 60)
    print("MODE PERBANDINGAN STEREO CAMERA vs SINGLE CAMERA")
    print("-" * 60)

    processor = StereoProcessor(DEFAULT_CALIBRATION_FILE)
    stereo_measurer = StereoPersonMeasurer(processor)

    ref_height = _prompt_optional_float(
        f"Tinggi asumsi untuk Single Camera (meter) [default {DEFAULT_ASSUMED_HEIGHT_M:.2f}]: ",
        default=DEFAULT_ASSUMED_HEIGHT_M,
    )
    assert ref_height is not None

    single_measurer = SingleCameraMeasurer(
        calib_path=DEFAULT_CALIBRATION_FILE,
        reference_height_m=ref_height,
        use_rectified_intrinsics=True,
    )

    print("\nPengukuran Manual dengan Meteran (opsional, tekan Enter jika tidak ada):")
    manual_ref: dict[str, float | None] = {
        "distance_m": _prompt_optional_float("  Jarak manual dari kamera (meter): "),
        "height_m": _prompt_optional_float("  Tinggi badan manual (meter)     : "),
        "width_m": _prompt_optional_float("  Lebar bahu/tubuh manual (meter) : "),
    }

    print("\nMembuka jendela perbandingan...")
    print("  - Tekan [SPASI] untuk mencatat sampel perbandingan saat seseorang terdeteksi.")
    print("  - Tekan [q] atau [ESC] untuk menutup kamera dan melihat ringkasan.\n")

    fps_counter = FPSCounter()
    window_name = "Perbandingan Stereo Camera vs Single Camera"
    samples: list[dict[str, Any]] = []
    flash_until = 0.0

    with StereoCamera() as cam:
        try:
            while True:
                ok, frame_l, frame_r = cam.read()
                if not ok or frame_l is None or frame_r is None:
                    break

                rect_l, _, disparity, points_3d = processor.process(frame_l, frame_r)
                stereo_list = stereo_measurer.detect_and_measure(rect_l, disparity, points_3d)

                primary_stereo: StereoPersonMeasurement | None = (
                    stereo_list[0] if stereo_list else None
                )
                primary_single: SingleCameraMeasurement | None = None

                if primary_stereo is not None:
                    bx, by, bw, bh = primary_stereo.bbox
                    single_list = single_measurer.measure_from_boxes(
                        [(bx, by, bw, bh, primary_stereo.score)],
                        rect_l.shape,
                    )
                    primary_single = single_list[0]

                fps = fps_counter.update()
                now = time.perf_counter()

                vis = _draw_comparison_overlay(
                    rect_l,
                    fps,
                    len(samples),
                    primary_stereo,
                    primary_single,
                    manual_ref,
                    flash_active=(now < flash_until),
                )
                cv2.imshow(window_name, vis)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27) or is_window_closed(window_name):
                    break

                if key in (ord(" "), ord("s")):
                    if (
                        primary_stereo is not None
                        and primary_single is not None
                        and primary_stereo.distance_m is not None
                    ):
                        sample = {
                            "fps": fps,
                            "stereo_distance_m": primary_stereo.distance_m,
                            "stereo_height_m": primary_stereo.height_m,
                            "stereo_width_m": primary_stereo.width_m,
                            "visible_z_span_m": primary_stereo.visible_z_span_m,
                            "single_distance_m": primary_single.distance_m,
                            "single_height_m": primary_single.height_m,
                            "single_width_m": primary_single.width_m,
                        }
                        samples.append(sample)
                        flash_until = time.perf_counter() + 0.3
                        print(
                            f"[Sampel #{len(samples)}] "
                            f"Jarak Stereo={sample['stereo_distance_m']:.2f}m vs "
                            f"Single={sample['single_distance_m']:.2f}m"
                        )
                    else:
                        print("Subjek belum memiliki pengukuran stereo yang valid untuk dicatat.")
        finally:
            cv2.destroyAllWindows()

    if not samples:
        print("\nTidak ada sampel pengukuran yang dicatat selama sesi perbandingan.")
        return

    _print_comparison_report(samples, manual_ref)
    show_plot = input("\nTampilkan grafik perbandingan Matplotlib? (y/n): ").strip().lower()
    if show_plot == "y":
        plot_comparison_chart(samples, manual_ref)


def print_main_menu() -> None:
    """Menampilkan menu utama program praktikum Stereo Camera."""
    print("\n" + "=" * 60)
    print("STEREO CAMERA")
    print("=" * 60)
    print("  1. Cek & Preview Stereo Camera (Kiri/Kanan + FPS)")
    print("  2. Kalibrasi Stereo Camera (Checkerboard)")
    print("  3. Preview Peta Disparitas & Kedalaman 3D")
    print("  4. Pengukuran Seseorang — Mode Stereo Camera (+ FPS)")
    print("  5. Pengukuran Seseorang — Mode Single Camera (+ FPS)")
    print("  6. Perbandingan Stereo Camera vs Single Camera")
    print("  7. Lihat Ringkasan Kalibrasi Tersimpan")
    print("  0. Keluar")
    print("=" * 60)


def main() -> None:
    """Loop menu interaktif utama."""
    while True:
        print_main_menu()
        choice = input("Pilih menu [0-7]: ").strip()

        try:
            if choice == "1":
                run_camera_preview()
            elif choice == "2":
                run_interactive_calibration(DEFAULT_CALIBRATION_FILE)
            elif choice == "3":
                run_stereo_depth_preview(DEFAULT_CALIBRATION_FILE)
            elif choice == "4":
                run_stereo_person_measurement(DEFAULT_CALIBRATION_FILE)
            elif choice == "5":
                run_single_camera_measurement(DEFAULT_CALIBRATION_FILE)
            elif choice == "6":
                run_comparison_mode()
            elif choice == "7":
                calib = load_calibration(DEFAULT_CALIBRATION_FILE)
                print_calibration_summary(calib, DEFAULT_CALIBRATION_FILE)
            elif choice == "0":
                print("Program selesai.")
                break
            else:
                print("Pilihan tidak valid. Masukkan angka 0 sampai 7.")
        except KeyboardInterrupt:
            print("\nOperasi dihentikan oleh pengguna.")
        except Exception as exc:
            print(f"\n[ERROR] {exc}")


if __name__ == "__main__":
    main()
