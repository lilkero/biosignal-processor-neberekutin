"""Создать воспроизводимую синтетическую ЭКГ для проверки алгоритма."""

import sys
from pathlib import Path

import numpy as np

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from config import (
    DEFAULT_FS,
    SECONDS_PER_MINUTE,
    SYNTHETIC_BASELINE_AMPLITUDE,
    SYNTHETIC_BASELINE_FREQUENCY_HZ,
    SYNTHETIC_CYCLE_FACTOR,
    SYNTHETIC_FIRST_BEAT_SEC,
    SYNTHETIC_GAUSSIAN_DENOMINATOR,
    SYNTHETIC_HF_HRV_AMPLITUDE_SEC,
    SYNTHETIC_HF_HRV_FREQUENCY_HZ,
    SYNTHETIC_HEART_RATE_BPM,
    SYNTHETIC_LF_HRV_AMPLITUDE_SEC,
    SYNTHETIC_LF_HRV_FREQUENCY_HZ,
    SYNTHETIC_LINE_AMPLITUDE,
    SYNTHETIC_LINE_FREQUENCY_HZ,
    SYNTHETIC_NOISE_STD,
    SYNTHETIC_P_WAVE_AMPLITUDE,
    SYNTHETIC_P_WAVE_OFFSET_SEC,
    SYNTHETIC_P_WAVE_WIDTH_SEC,
    SYNTHETIC_PULSE_WINDOW_SEC,
    SYNTHETIC_QRS_AMPLITUDE,
    SYNTHETIC_QRS_OFFSET_SEC,
    SYNTHETIC_QRS_WIDTH_SEC,
    SYNTHETIC_RANDOM_MEAN,
    SYNTHETIC_RANDOM_HRV_STD_SEC,
    SYNTHETIC_RANDOM_SEED,
    SYNTHETIC_RECORDING_SEC,
    SYNTHETIC_T_WAVE_AMPLITUDE,
    SYNTHETIC_T_WAVE_OFFSET_SEC,
    SYNTHETIC_T_WAVE_WIDTH_SEC,
    SYNTHETIC_TEXT_PRECISION,
)


def _add_wave(
    signal: np.ndarray,
    time_axis: np.ndarray,
    beat_time: float,
    amplitude: float,
    offset_sec: float,
    width_sec: float,
    fs: float,
) -> None:
    """Добавить гауссову волну в ограниченном временном окне."""
    center = beat_time + offset_sec
    half_window = int(round(SYNTHETIC_PULSE_WINDOW_SEC * fs))
    center_index = int(round(center * fs))
    start = max(0, center_index - half_window)
    stop = min(signal.size, center_index + half_window + 1)
    local_time = time_axis[start:stop] - center
    signal[start:stop] += amplitude * np.exp(
        -np.square(local_time / width_sec)
        / SYNTHETIC_GAUSSIAN_DENOMINATOR
    )


def generate_ecg() -> Path:
    """Сформировать пятиминутную ЭКГ с вариабельностью и типичными помехами."""
    fs = DEFAULT_FS
    sample_count = int(round(SYNTHETIC_RECORDING_SEC * fs))
    time_axis = np.arange(sample_count, dtype=float) / fs
    random = np.random.default_rng(SYNTHETIC_RANDOM_SEED)

    baseline_rr = SECONDS_PER_MINUTE / SYNTHETIC_HEART_RATE_BPM
    beat_times = [SYNTHETIC_FIRST_BEAT_SEC]
    while beat_times[-1] < SYNTHETIC_RECORDING_SEC:
        current_time = beat_times[-1]
        rr = (
            baseline_rr
            + SYNTHETIC_LF_HRV_AMPLITUDE_SEC
            * np.sin(
                SYNTHETIC_CYCLE_FACTOR
                * np.pi
                * SYNTHETIC_LF_HRV_FREQUENCY_HZ
                * current_time
            )
            + SYNTHETIC_HF_HRV_AMPLITUDE_SEC
            * np.sin(
                SYNTHETIC_CYCLE_FACTOR
                * np.pi
                * SYNTHETIC_HF_HRV_FREQUENCY_HZ
                * current_time
            )
            + random.normal(
                SYNTHETIC_RANDOM_MEAN, SYNTHETIC_RANDOM_HRV_STD_SEC
            )
        )
        beat_times.append(current_time + rr)

    signal = (
        SYNTHETIC_BASELINE_AMPLITUDE
        * np.sin(
            SYNTHETIC_CYCLE_FACTOR
            * np.pi
            * SYNTHETIC_BASELINE_FREQUENCY_HZ
            * time_axis
        )
        + SYNTHETIC_LINE_AMPLITUDE
        * np.sin(
            SYNTHETIC_CYCLE_FACTOR
            * np.pi
            * SYNTHETIC_LINE_FREQUENCY_HZ
            * time_axis
        )
        + random.normal(
            SYNTHETIC_RANDOM_MEAN, SYNTHETIC_NOISE_STD, sample_count
        )
    )

    for beat_time in beat_times:
        _add_wave(
            signal,
            time_axis,
            beat_time,
            SYNTHETIC_P_WAVE_AMPLITUDE,
            SYNTHETIC_P_WAVE_OFFSET_SEC,
            SYNTHETIC_P_WAVE_WIDTH_SEC,
            fs,
        )
        _add_wave(
            signal,
            time_axis,
            beat_time,
            SYNTHETIC_QRS_AMPLITUDE,
            SYNTHETIC_QRS_OFFSET_SEC,
            SYNTHETIC_QRS_WIDTH_SEC,
            fs,
        )
        _add_wave(
            signal,
            time_axis,
            beat_time,
            SYNTHETIC_T_WAVE_AMPLITUDE,
            SYNTHETIC_T_WAVE_OFFSET_SEC,
            SYNTHETIC_T_WAVE_WIDTH_SEC,
            fs,
        )

    output_path = Path(__file__).with_name("raw_signal.txt")
    np.savetxt(
        output_path,
        signal,
        fmt=f"%.{SYNTHETIC_TEXT_PRECISION}f",
    )
    return output_path


if __name__ == "__main__":
    print(f"Синтетическая ЭКГ сохранена: {generate_ecg()}")
