"""HTTP API для анализа загружаемых биосигналов."""

import re
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from config import ALLOWED_EXTENSIONS, DEFAULT_COLUMN, DEFAULT_FS
from signal_processor import process_biosignal

app = FastAPI(title="biosignal-processor")


def _parse_signal(
    text: str, column: int, comma_is_delimiter: bool
) -> np.ndarray:
    """Разобрать текстовые строки и извлечь выбранный столбец сигнала."""
    parsed_values: list[float] = []

    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue

        if ";" in line:
            fields = line.split(";")
        elif "\t" in line:
            fields = line.split("\t")
        elif re.search(r"\s", line):
            fields = re.split(r"\s+", line)
        elif (
            "," in line
            and column == 0
            and not comma_is_delimiter
            and re.fullmatch(
                r"[+-]?\d+,\d+(?:[eE][+-]?\d+)?", line
            )
        ):
            fields = [line.replace(",", ".")]
        else:
            fields = line.split(",")

        if column >= len(fields):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"В строке {line_number} нет столбца с индексом {column}."
                ),
            )

        value_text = fields[column].strip()
        if not value_text:
            raise HTTPException(
                status_code=400,
                detail=f"Пустое значение в строке {line_number}.",
            )
        try:
            parsed_values.append(float(value_text.replace(",", ".")))
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Некорректное число в строке {line_number}.",
            ) from exc

    if not parsed_values:
        raise HTTPException(status_code=400, detail="Сигнал пуст.")

    signal = np.asarray(parsed_values, dtype=float)
    if not np.all(np.isfinite(signal)):
        raise HTTPException(
            status_code=400,
            detail="Данные сигнала содержат NaN или бесконечные значения.",
        )
    return signal


@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
    fs: float = DEFAULT_FS,
    column: int = Query(DEFAULT_COLUMN, ge=0),
) -> dict[str, object]:
    """Принять текстовый сигнал и вернуть результаты его обработки."""
    filename = file.filename or ""
    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Допустимы только файлы .txt и .csv.",
        )

    if not np.isfinite(fs) or fs <= 0:
        raise HTTPException(
            status_code=400,
            detail="Частота дискретизации fs должна быть конечным числом больше нуля.",
        )

    try:
        text = (await file.read()).decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=400,
            detail="Файл должен содержать текст в кодировке UTF-8.",
        ) from exc

    raw_signal = _parse_signal(
        text, column, comma_is_delimiter=extension == ".csv" or column > 0
    )
    try:
        result = process_biosignal(raw_signal, fs)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Не удалось обработать биосигнал: {exc}",
        ) from exc

    return {
        "status": "success",
        "fs": fs,
        "raw_signal": raw_signal.tolist(),
        "filtered_signal": np.asarray(result["filtered_signal"]).tolist(),
        "calculated_features": result["calculated_features"],
        "detected_events": result["detected_events"],
    }


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
