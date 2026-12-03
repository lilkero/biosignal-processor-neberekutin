"""Алгоритмы фильтрации и анализа электрокардиографического сигнала."""

from typing import Any

import numpy as np
from scipy.integrate import trapezoid
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, periodogram, sosfiltfilt

from config import (
    ADAPTIVE_THRESHOLD_FACTOR,
    DEFAULT_FS,
    DERIVATIVE_SQUARE_POWER,
    EMPTY_COUNT,
    EXCLUSIVE_SLICE_OFFSET,
    FILTER_PAD_BASE_OFFSET,
    FILTER_PAD_SECTION_FACTOR,
    FILTER_ORDER,
    FILTER_PADLEN_MULTIPLIER,
    FILTER_SOS_A_COEFFICIENT_INDEX,
    FILTER_SOS_B_COEFFICIENT_INDEX,
    FIRST_SAMPLE_INDEX,
    HIGHCUT_HZ,
    HF_BAND,
    HRV_POWER_TO_MS2,
    LAST_SAMPLE_INDEX,
    LF_BAND,
    LOWCUT_HZ,
    MAX_RR_INTERVAL_SEC,
    MILLISECONDS_PER_SECOND,
    MIN_POSITIVE_POWER_MS2,
    MIN_PEAK_INDEX,
    MIN_PEAK_DISTANCE_SEC,
    MIN_POSITIVE_DURATION_SEC,
    MIN_POSITIVE_FS,
    MIN_RR_PEAK_COUNT,
    MIN_RECORDING_SEC,
    MIN_SIGNAL_SAMPLE_COUNT,
    MIN_SPECTRAL_BIN_COUNT,
    MIN_RR_INTERVALS,
    MIN_RR_INTERVAL_SEC,
    NYQUIST_DIVISOR,
    PEAK_REFINE_WINDOW_SEC,
    QRS_INTEGRATION_WINDOW_SEC,
    RR_INTERPOLATION_FS,
    RR_LOCAL_DEVIATION_RATIO,
    RR_LOCAL_MEDIAN_RADIUS,
    SECONDS_PER_MINUTE,
    SIGNAL_DIMENSIONS,
    SINGLE_ITEM_COUNT,
)


def filter_signal(signal: np.ndarray, fs: float = DEFAULT_FS) -> np.ndarray:
    """Отфильтровать сигнал полосовым фильтром Баттерворта.

    Порядок фильтра и частоты среза задаются константами
    ``FILTER_ORDER``, ``LOWCUT_HZ`` и ``HIGHCUT_HZ``. Для численной
    устойчивости коэффициенты строятся в форме SOS,
    а двунаправленная фильтрация выполняется через ``sosfiltfilt``.

    Raises:
        ValueError: Если частота дискретизации некорректна, верхняя частота
            среза не ниже частоты Найквиста, вход не является конечным
            одномерным сигналом или его длины недостаточно для фильтрации.
    """
    values = np.asarray(signal, dtype=float)
    if not np.isfinite(fs) or fs <= MIN_POSITIVE_FS:
        raise ValueError("Частота дискретизации fs должна быть больше нуля.")
    if HIGHCUT_HZ >= fs / NYQUIST_DIVISOR:
        raise ValueError(
            f"Верхняя частота среза {HIGHCUT_HZ} Гц должна быть ниже "
            f"частоты Найквиста ({fs / NYQUIST_DIVISOR} Гц)."
        )
    if values.ndim != SIGNAL_DIMENSIONS or values.size == EMPTY_COUNT:
        raise ValueError("Сигнал должен быть непустым одномерным массивом.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Сигнал содержит NaN или бесконечные значения.")

    sos = butter(
        FILTER_ORDER,
        (LOWCUT_HZ, HIGHCUT_HZ),
        btype="bandpass",
        fs=fs,
        output="sos",
    )
    zeros_at_origin = min(
        int(np.sum(sos[:, FILTER_SOS_B_COEFFICIENT_INDEX] == EMPTY_COUNT)),
        int(np.sum(sos[:, FILTER_SOS_A_COEFFICIENT_INDEX] == EMPTY_COUNT)),
    )
    padlen = FILTER_PADLEN_MULTIPLIER * (
        FILTER_PAD_SECTION_FACTOR * len(sos)
        + FILTER_PAD_BASE_OFFSET
        - zeros_at_origin
    )
    if values.size <= padlen:
        raise ValueError(
            "Сигнал слишком короткий для двунаправленной фильтрации: "
            f"нужно более {padlen} отсчётов, получено {values.size}."
        )

    return sosfiltfilt(sos, values)


def _keep_normal_rr_peaks(
    peaks: np.ndarray, fs: float
) -> list[int]:
    """Оставить пики, принадлежащие интервалам с нормальной регулярностью."""
    if peaks.size < MIN_RR_PEAK_COUNT:
        return [int(peak) for peak in peaks]

    rr_intervals = np.diff(peaks).astype(float) / fs
    valid_intervals = (
        (rr_intervals >= MIN_RR_INTERVAL_SEC)
        & (rr_intervals <= MAX_RR_INTERVAL_SEC)
    )
    radius = RR_LOCAL_MEDIAN_RADIUS
    for index, interval in enumerate(rr_intervals):
        start = max(MIN_PEAK_INDEX, index - radius)
        stop = min(
            rr_intervals.size,
            index + radius + EXCLUSIVE_SLICE_OFFSET,
        )
        neighbors = np.concatenate(
            (
                rr_intervals[start:index],
                rr_intervals[index + EXCLUSIVE_SLICE_OFFSET : stop],
            )
        )
        if neighbors.size == EMPTY_COUNT:
            neighbors = rr_intervals
        local_median = float(np.median(neighbors))
        if local_median <= MIN_POSITIVE_DURATION_SEC or (
            abs(interval - local_median)
            > RR_LOCAL_DEVIATION_RATIO * local_median
        ):
            valid_intervals[index] = False

    valid_indices = np.flatnonzero(valid_intervals)
    if valid_indices.size == EMPTY_COUNT:
        return []

    best_start = int(valid_indices[FIRST_SAMPLE_INDEX])
    best_length = SINGLE_ITEM_COUNT
    run_start = best_start
    run_length = SINGLE_ITEM_COUNT
    for interval_index in valid_indices[SINGLE_ITEM_COUNT:]:
        interval_index = int(interval_index)
        if interval_index == run_start + run_length:
            run_length += SINGLE_ITEM_COUNT
        else:
            if run_length > best_length:
                best_start = run_start
                best_length = run_length
            run_start = interval_index
            run_length = SINGLE_ITEM_COUNT
    if run_length > best_length:
        best_start = run_start
        best_length = run_length

    return [
        int(peak)
        for peak in peaks[
            best_start : best_start + best_length + EXCLUSIVE_SLICE_OFFSET
        ]
    ]


def detect_events(
    filtered_signal: np.ndarray, fs: float = DEFAULT_FS
) -> list[int]:
    """Найти индексы R-пиков нормальных сердечных сокращений.

    Сначала вычисляется производная сигнала, её значения возводятся в квадрат,
    а затем усредняются скользящим окном ``QRS_INTEGRATION_WINDOW_SEC``.
    По огибающей энергии ``find_peaks`` отбирает кандидатов с минимальным
    расстоянием ``MIN_PEAK_DISTANCE_SEC`` и адаптивным порогом. Каждый кандидат
    уточняется как максимум отфильтрованного сигнала в окне
    ±``PEAK_REFINE_WINDOW_SEC``.

    После уточнения исключаются пики, RR-интервалы которых выходят за
    диапазон ``MIN_RR_INTERVAL_SEC``–``MAX_RR_INTERVAL_SEC`` или отклоняются
    более чем на ``RR_LOCAL_DEVIATION_RATIO`` от локальной медианы соседних
    интервалов. Возвращаемые значения — целочисленные
    индексы отсчётов исходного отфильтрованного сигнала.
    """
    values = np.asarray(filtered_signal, dtype=float)
    if not np.isfinite(fs) or fs <= MIN_POSITIVE_FS:
        raise ValueError("Частота дискретизации fs должна быть больше нуля.")
    if values.ndim != SIGNAL_DIMENSIONS or values.size == EMPTY_COUNT:
        raise ValueError("Сигнал должен быть непустым одномерным массивом.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Сигнал содержит NaN или бесконечные значения.")
    if values.size < MIN_SIGNAL_SAMPLE_COUNT:
        return []

    derivative = np.diff(values, prepend=values[FIRST_SAMPLE_INDEX])
    energy = derivative**DERIVATIVE_SQUARE_POWER
    integration_window = max(
        SINGLE_ITEM_COUNT, int(round(QRS_INTEGRATION_WINDOW_SEC * fs))
    )
    moving_average = uniform_filter1d(
        energy, size=integration_window, mode="nearest"
    )
    median_energy = float(np.median(moving_average))
    maximum_energy = float(np.max(moving_average))
    threshold = median_energy + ADAPTIVE_THRESHOLD_FACTOR * (
        maximum_energy - median_energy
    )
    min_distance = max(
        SINGLE_ITEM_COUNT, int(round(MIN_PEAK_DISTANCE_SEC * fs))
    )
    candidates, _ = find_peaks(
        moving_average,
        height=threshold,
        distance=min_distance,
    )
    if candidates.size == EMPTY_COUNT:
        return []

    refine_radius = int(round(PEAK_REFINE_WINDOW_SEC * fs))
    refined = []
    for candidate in candidates:
        start = max(MIN_PEAK_INDEX, int(candidate) - refine_radius)
        stop = min(
            values.size,
            int(candidate) + refine_radius + EXCLUSIVE_SLICE_OFFSET,
        )
        refined.append(start + int(np.argmax(values[start:stop])))
    refined_peaks = np.unique(np.asarray(refined, dtype=int))
    return _keep_normal_rr_peaks(refined_peaks, fs)


def extract_features(
    signal: np.ndarray,
    detected_events: list[int],
    fs: float = DEFAULT_FS,
) -> dict[str, float | int | str | None]:
    """Вычислить амплитудные, временные и частотные признаки ЭКГ.

    Для R-пиков вычисляются средняя ЧСС, число RR-интервалов и их средняя
    длительность. При достаточной длительности записи и не менее
    ``MIN_RR_INTERVALS`` интервалах RR строится равномерный ряд с частотой
    ``RR_INTERPOLATION_FS`` линейной
    интерполяцией; после вычитания среднего периодограмма даёт спектральную
    плотность, интегрируемую в диапазонах LF и HF. Мощности LF и HF выражены
    в мс², отношение LF/HF безразмерное. При недостаточных данных
    спектральные признаки возвращаются как ``None``, а поле ``warning``
    объясняет ограничение.
    """
    values = np.asarray(signal, dtype=float)
    if values.ndim != SIGNAL_DIMENSIONS or values.size == EMPTY_COUNT:
        raise ValueError("Сигнал должен быть непустым одномерным массивом.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Сигнал содержит NaN или бесконечные значения.")
    if not np.isfinite(fs) or fs <= MIN_POSITIVE_FS:
        raise ValueError("Частота дискретизации fs должна быть больше нуля.")

    peaks = np.asarray(detected_events, dtype=int)
    if peaks.size and (
        np.any(peaks < MIN_PEAK_INDEX) or np.any(peaks >= values.size)
    ):
        raise ValueError("Индекс R-пика находится вне границ сигнала.")
    peaks = np.unique(peaks)
    rr_seconds = np.diff(peaks).astype(float) / fs
    rr_count = int(rr_seconds.size)

    if rr_count:
        mean_rr_sec = float(np.mean(rr_seconds))
        heart_rate_bpm: float | None = (
            SECONDS_PER_MINUTE / mean_rr_sec
            if mean_rr_sec > MIN_POSITIVE_DURATION_SEC
            else None
        )
        mean_rr_ms: float | None = (
            mean_rr_sec * MILLISECONDS_PER_SECOND
        )
    else:
        heart_rate_bpm = None
        mean_rr_ms = None

    duration_sec = values.size / fs
    warning = None
    lf_power: float | None = None
    hf_power: float | None = None
    lf_hf_ratio: float | None = None
    if duration_sec < MIN_RECORDING_SEC:
        warning = (
            "Частотные признаки не рассчитаны: длительность записи меньше "
            f"{MIN_RECORDING_SEC} секунд."
        )
    elif rr_count < MIN_RR_INTERVALS:
        warning = (
            "Частотные признаки не рассчитаны: найдено меньше "
            f"{MIN_RR_INTERVALS} RR-интервалов."
        )
    else:
        rr_time = np.cumsum(rr_seconds)
        grid_step = SINGLE_ITEM_COUNT / RR_INTERPOLATION_FS
        uniform_time = np.arange(
            rr_time[FIRST_SAMPLE_INDEX],
            rr_time[LAST_SAMPLE_INDEX],
            grid_step,
            dtype=float,
        )
        if uniform_time.size < MIN_SIGNAL_SAMPLE_COUNT:
            warning = "Частотные признаки не рассчитаны: недостаточно данных RR."
        else:
            uniform_rr = np.interp(uniform_time, rr_time, rr_seconds)
            uniform_rr -= np.mean(uniform_rr)
            frequencies, power = periodogram(
                uniform_rr,
                fs=RR_INTERPOLATION_FS,
                detrend=False,
                scaling="density",
            )
            lf_mask = (
                frequencies >= LF_BAND[FIRST_SAMPLE_INDEX]
            ) & (
                frequencies <= LF_BAND[EXCLUSIVE_SLICE_OFFSET]
            )
            hf_mask = (
                frequencies >= HF_BAND[FIRST_SAMPLE_INDEX]
            ) & (
                frequencies <= HF_BAND[EXCLUSIVE_SLICE_OFFSET]
            )
            if (
                np.count_nonzero(lf_mask) >= MIN_SPECTRAL_BIN_COUNT
                and np.count_nonzero(hf_mask) >= MIN_SPECTRAL_BIN_COUNT
            ):
                lf_power = float(
                    trapezoid(power[lf_mask], frequencies[lf_mask])
                    * HRV_POWER_TO_MS2
                )
                hf_power = float(
                    trapezoid(power[hf_mask], frequencies[hf_mask])
                    * HRV_POWER_TO_MS2
                )
                if hf_power > MIN_POSITIVE_POWER_MS2:
                    lf_hf_ratio = float(lf_power / hf_power)
                else:
                    warning = (
                        "Отношение LF/HF не рассчитано: мощность HF равна нулю."
                    )
            else:
                warning = (
                    "Частотные признаки не рассчитаны: недостаточно частотных "
                    "отсчётов в диапазонах LF/HF."
                )

    return {
        "mean_amplitude": float(np.mean(values)),
        "std_amplitude": float(np.std(values)),
        "heart_rate_bpm": (
            float(heart_rate_bpm) if heart_rate_bpm is not None else None
        ),
        "rr_count": rr_count,
        "mean_rr_ms": float(mean_rr_ms) if mean_rr_ms is not None else None,
        "lf_power": lf_power,
        "hf_power": hf_power,
        "lf_hf_ratio": lf_hf_ratio,
        "warning": warning,
    }


def process_biosignal(
    signal: list[float] | np.ndarray, fs: float = DEFAULT_FS
) -> dict[str, Any]:
    """Вернуть JSON-совместимые данные сигнала, события и признаки."""
    raw = np.asarray(signal, dtype=float)
    filtered = filter_signal(raw, fs)
    events = detect_events(filtered, fs)
    features = extract_features(filtered, events, fs)
    return {
        "raw_signal": raw.tolist(),
        "filtered_signal": filtered.tolist(),
        "calculated_features": features,
        "detected_events": [int(event) for event in events],
    }
