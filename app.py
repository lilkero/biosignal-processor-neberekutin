"""HTTP API для анализа загружаемых биосигналов."""

import re
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import RedirectResponse

from config import (
    ALLOWED_EXTENSIONS,
    API_ANALYZE_PATH,
    API_HOST,
    API_PORT,
    DEFAULT_COLUMN,
    DEFAULT_FS,
    FIRST_LINE_NUMBER,
    HTTP_BAD_REQUEST_STATUS,
    HTTP_INTERNAL_SERVER_ERROR_STATUS,
    MIN_COLUMN_INDEX,
    MIN_POSITIVE_FS,
)
from signal_processor import process_biosignal

app = FastAPI(title="biosignal-processor")


@app.get("/", include_in_schema=False)
async def redirect_to_docs() -> RedirectResponse:
    """Перенаправить корневой адрес приложения к документации Swagger."""
    return RedirectResponse(url="/docs")


def _parse_signal(
    text: str, column: int, comma_is_delimiter: bool
) -> np.ndarray:
    """Разобрать текстовые строки и извлечь выбранный столбец сигнала."""
    parsed_values: list[float] = []

    for line_number, raw_line in enumerate(
        text.splitlines(), start=FIRST_LINE_NUMBER
    ):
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
            and column == DEFAULT_COLUMN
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
                status_code=HTTP_BAD_REQUEST_STATUS,
                detail=(
                    f"В строке {line_number} нет столбца с индексом {column}."
                ),
            )

        value_text = fields[column].strip()
        if not value_text:
            raise HTTPException(
                status_code=HTTP_BAD_REQUEST_STATUS,
                detail=f"Пустое значение в строке {line_number}.",
            )
        try:
            parsed_values.append(float(value_text.replace(",", ".")))
        except ValueError as exc:
            raise HTTPException(
                status_code=HTTP_BAD_REQUEST_STATUS,
                detail=f"Некорректное число в строке {line_number}.",
            ) from exc

    if not parsed_values:
        raise HTTPException(
            status_code=HTTP_BAD_REQUEST_STATUS, detail="Сигнал пуст."
        )

    signal = np.asarray(parsed_values, dtype=float)
    if not np.all(np.isfinite(signal)):
        raise HTTPException(
            status_code=HTTP_BAD_REQUEST_STATUS,
            detail="Данные сигнала содержат NaN или бесконечные значения.",
        )
    return signal


@app.post(API_ANALYZE_PATH)
async def analyze(
    file: UploadFile = File(...),
    fs: float = DEFAULT_FS,
    column: int = Query(DEFAULT_COLUMN, ge=MIN_COLUMN_INDEX),
    include_signals: bool = Query(
        True,
        description="Включить исходный и отфильтрованный сигналы в ответ.",
    ),
) -> dict[str, object]:
    """Принять текстовый сигнал и вернуть результаты его обработки."""
    filename = file.filename or ""
    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=HTTP_BAD_REQUEST_STATUS,
            detail="Допустимы только файлы .txt и .csv.",
        )

    if not np.isfinite(fs) or fs <= MIN_POSITIVE_FS:
        raise HTTPException(
            status_code=HTTP_BAD_REQUEST_STATUS,
            detail="Частота дискретизации fs должна быть конечным числом больше нуля.",
        )

    try:
        text = (await file.read()).decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=HTTP_BAD_REQUEST_STATUS,
            detail="Файл должен содержать текст в кодировке UTF-8.",
        ) from exc

    raw_signal = _parse_signal(
        text,
        column,
        comma_is_delimiter=(
            extension == ".csv" or column > MIN_COLUMN_INDEX
        ),
    )
    try:
        result = process_biosignal(raw_signal, fs)
    except Exception as exc:
        raise HTTPException(
            status_code=HTTP_INTERNAL_SERVER_ERROR_STATUS,
            detail=f"Не удалось обработать биосигнал: {exc}",
        ) from exc

    response = {
        "status": "success",
        "fs": fs,
        "calculated_features": result["calculated_features"],
        "detected_events": result["detected_events"],
    }
    if include_signals:
        response["raw_signal"] = result["raw_signal"]
        response["filtered_signal"] = result["filtered_signal"]
    return response


if __name__ == "__main__":
    uvicorn.run(
        "app:app", host=API_HOST, port=API_PORT, reload=True
    )
