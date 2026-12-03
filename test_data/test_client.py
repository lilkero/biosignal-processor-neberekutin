"""Проверка API и построение графиков по результатам анализа ЭКГ."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path = [str(PROJECT_ROOT), *sys.path]

from config import (
    API_ANALYZE_PATH,
    API_HOST,
    API_PORT,
    DEFAULT_FS,
    MIN_PEAK_INDEX,
    MIN_POSITIVE_FS,
    SIGNAL_DIMENSIONS,
    TEST_CLIENT_ERROR_EXIT_CODE,
    TEST_CLIENT_SUCCESS_EXIT_CODE,
    TEST_CLIENT_TIMEOUT_SEC,
    TEST_FEATURE_DECIMAL_PLACES,
    TEST_PLOT_COLUMNS,
    TEST_PLOT_DURATION_SEC,
    TEST_PLOT_FIGURE_HEIGHT,
    TEST_PLOT_FIGURE_WIDTH,
    TEST_PLOT_ROWS,
    TEST_PLOT_START_SEC,
)

API_URL = f"http://{API_HOST}:{API_PORT}{API_ANALYZE_PATH}"


def _format_value(value: object, unit: str = "") -> str:
    """Вернуть значение признака для консольного отчёта."""
    if value is None:
        return "не рассчитано"
    if isinstance(value, (int, float)):
        return f"{value:.{TEST_FEATURE_DECIMAL_PLACES}f}{unit}"
    return str(value)


def main() -> int:
    """Отправить тестовую ЭКГ в API и сохранить график ответа."""
    try:
        import matplotlib.pyplot as plt
        import numpy as np
        import requests
    except ImportError as error:
        print(
            "Не удалось запустить тестовый клиент: "
            f"не установлена необходимая библиотека ({error.name})."
        )
        return TEST_CLIENT_ERROR_EXIT_CODE

    signal_path = Path(__file__).resolve().with_name("raw_signal.txt")
    result_path = Path(__file__).resolve().with_name("result.png")
    if not signal_path.is_file():
        print(f"Файл тестового сигнала не найден: {signal_path}")
        return TEST_CLIENT_ERROR_EXIT_CODE

    try:
        with signal_path.open("rb") as signal_file:
            response = requests.post(
                API_URL,
                params={"fs": DEFAULT_FS},
                files={
                    "file": (
                        signal_path.name,
                        signal_file,
                        "text/plain",
                    )
                },
                timeout=TEST_CLIENT_TIMEOUT_SEC,
            )
    except requests.RequestException as error:
        print(
            "Не удалось связаться с API. Проверьте, что сервер запущен "
            f"по адресу {API_URL}. Подробности: {error}"
        )
        return TEST_CLIENT_ERROR_EXIT_CODE
    except OSError as error:
        print(f"Не удалось прочитать файл ЭКГ: {error}")
        return TEST_CLIENT_ERROR_EXIT_CODE

    if not response.ok:
        try:
            error_response = response.json()
            error_detail = (
                error_response.get("detail", response.text)
                if isinstance(error_response, dict)
                else response.text
            )
        except ValueError:
            error_detail = response.text
        print(
            f"Сервер вернул ошибку HTTP {response.status_code}: "
            f"{error_detail}"
        )
        return TEST_CLIENT_ERROR_EXIT_CODE

    try:
        result = response.json()
    except ValueError:
        print("Сервер вернул некорректный JSON.")
        return TEST_CLIENT_ERROR_EXIT_CODE

    required_fields = {
        "status",
        "fs",
        "raw_signal",
        "filtered_signal",
        "calculated_features",
        "detected_events",
    }
    if not isinstance(result, dict) or not required_fields.issubset(result):
        print("Ответ API не соответствует ожидаемому формату.")
        return TEST_CLIENT_ERROR_EXIT_CODE
    if result["status"] != "success":
        print(f"Анализ завершился с ошибкой: {result['status']}")
        return TEST_CLIENT_ERROR_EXIT_CODE

    try:
        fs = float(result["fs"])
        raw_signal = np.asarray(result["raw_signal"], dtype=float)
        filtered_signal = np.asarray(result["filtered_signal"], dtype=float)
        detected_events = np.asarray(result["detected_events"], dtype=int)
        features = result["calculated_features"]
        if (
            not isinstance(features, dict)
            or raw_signal.ndim != SIGNAL_DIMENSIONS
            or filtered_signal.ndim != SIGNAL_DIMENSIONS
            or raw_signal.size != filtered_signal.size
            or not np.all(np.isfinite(raw_signal))
            or not np.all(np.isfinite(filtered_signal))
            or detected_events.ndim != SIGNAL_DIMENSIONS
            or np.any(detected_events < MIN_PEAK_INDEX)
            or np.any(detected_events >= filtered_signal.size)
            or not np.isfinite(fs)
            or fs <= MIN_POSITIVE_FS
        ):
            raise ValueError("Некорректные данные сигнала или признаков.")
    except (TypeError, ValueError, KeyError) as error:
        print(f"Ответ API содержит некорректные данные: {error}")
        return TEST_CLIENT_ERROR_EXIT_CODE

    print("Рассчитанные признаки:")
    print(
        "  ЧСС: "
        f"{_format_value(features.get('heart_rate_bpm'), ' уд/мин')}"
    )
    print(f"  Число RR-интервалов: {_format_value(features.get('rr_count'))}")
    print(f"  Средний RR: {_format_value(features.get('mean_rr_ms'), ' мс')}")
    print(f"  LF: {_format_value(features.get('lf_power'), ' мс²')}")
    print(f"  HF: {_format_value(features.get('hf_power'), ' мс²')}")
    print(f"  LF/HF: {_format_value(features.get('lf_hf_ratio'))}")
    if features.get("warning"):
        print(f"  Предупреждение: {features['warning']}")

    start_index = int(round(TEST_PLOT_START_SEC * fs))
    end_index = min(
        raw_signal.size,
        int(round((TEST_PLOT_START_SEC + TEST_PLOT_DURATION_SEC) * fs)),
    )
    if start_index >= end_index:
        print(
            "Запись короче выбранного фрагмента для графика "
            f"(начало: {TEST_PLOT_START_SEC} с)."
        )
        return TEST_CLIENT_ERROR_EXIT_CODE

    sample_indices = np.arange(start_index, end_index)
    time_axis = sample_indices / fs
    fragment_events = detected_events[
        (detected_events >= start_index) & (detected_events < end_index)
    ]

    figure, axes = plt.subplots(
        TEST_PLOT_ROWS,
        TEST_PLOT_COLUMNS,
        figsize=(TEST_PLOT_FIGURE_WIDTH, TEST_PLOT_FIGURE_HEIGHT),
        sharex=True,
    )
    raw_axes, filtered_axes = axes
    raw_axes.plot(time_axis, raw_signal[start_index:end_index])
    raw_axes.scatter(
        fragment_events / fs,
        raw_signal[fragment_events],
        color="red",
        marker="x",
        label="R-пики",
    )
    raw_axes.set_title("Исходный сигнал ЭКГ")
    raw_axes.set_ylabel("Амплитуда, усл. ед.")
    raw_axes.legend()
    raw_axes.grid(True)

    filtered_axes.plot(
        time_axis,
        filtered_signal[start_index:end_index],
        label="Очищенный сигнал",
    )
    filtered_axes.scatter(
        fragment_events / fs,
        filtered_signal[fragment_events],
        color="red",
        marker="x",
        label="R-пики",
    )
    filtered_axes.set_title("Очищенный сигнал и обнаруженные R-пики")
    filtered_axes.set_xlabel("Время, с")
    filtered_axes.set_ylabel("Амплитуда, усл. ед.")
    filtered_axes.legend()
    filtered_axes.grid(True)
    figure.tight_layout()

    try:
        figure.savefig(result_path)
    except OSError as error:
        plt.close(figure)
        print(f"Не удалось сохранить график {result_path}: {error}")
        return TEST_CLIENT_ERROR_EXIT_CODE

    print(f"График сохранён: {result_path}")
    plt.show()
    return TEST_CLIENT_SUCCESS_EXIT_CODE


if __name__ == "__main__":
    raise SystemExit(main())
