"""ЛР7: расширяем сервис ЛР6 параллельным пакетным прогнозом."""
from __future__ import annotations

import hashlib
import math
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
from fastapi import HTTPException
from joblib import Parallel, delayed, parallel_config
from pydantic import BaseModel, ConfigDict, Field, model_validator
from threadpoolctl import threadpool_limits

import model_service as base
from validator_model import DataValidator

# Добавляем новый адрес к приложению модели из ЛР6.
# app — тот же объект FastAPI, что и в model_service, поэтому
# /health, /predict, /promote и т.п. продолжают работать без изменений.
app = base.app


class BatchRequest(BaseModel):
    """Проверяем весь пакет до начала вычислений."""

    # extra="forbid" — лишние поля в JSON дают 422, а не молча игнорируются.
    model_config = ConfigDict(extra="forbid")

    # Каждый элемент — уже существующая схема одиночного запроса ЛР6:
    # те же 20 признаков, тот же request_id и те же ограничения.
    items: list[base.PredictRequest] = Field(
        min_length=1,
        max_length=2000,
    )

    workers: int = Field(
        ge=1,
        le=64,
        strict=True,  # не разрешаем приводить "4" -> 4
    )

    @model_validator(mode="after")
    def check_batch(self):
        """Число исполнителей и идентификаторы должны быть корректны."""
        # Нельзя запустить больше процессов, чем есть ядер.
        if self.workers > joblib.cpu_count():
            raise ValueError(
                "workers превышает доступные ядра: "
                f"{joblib.cpu_count()}"
            )

        ids = [
            item.request_id
            for item in self.items
        ]

        # Дубли request_id внутри пакета делают ответы неоднозначными
        # (непонятно, какой результат к какому запросу относится).
        if len(ids) != len(set(ids)):
            raise ValueError(
                "request_id внутри пакета должны быть уникальны"
            )

        return self


class BatchResponse(BaseModel):
    version: str      # одна версия на весь пакет (зафиксирована в начале)
    workers: int      # сколько исполнителей реально запрошено
    results: list[base.PredictResponse]  # в порядке body.items


@lru_cache(maxsize=4)
def worker_assets(
    version,
    path,
    digest,
    kind,
    dl_path,
    dl_digest,
    params_digest,
):
    """Загружаем модель и валидатор в процессе исполнителя.

    Функция выполняется В КАЖДОМ процессе-воркере joblib (loky).
    lru_cache живёт в памяти этого процесса, поэтому модель и валидатор
    грузятся один раз на воркер, а не на каждый элемент пакета.
    Ключ кэша включает все хеши — при смене версии/файлов кэш промахнётся.
    """
    # Повторная проверка целостности уже внутри воркера:
    # файл могли подменить между стартом сервиса и вызовом.
    if hashlib.sha256(
        Path(dl_path).read_bytes()
    ).hexdigest() != dl_digest:
        raise ValueError(
            "Хеш DL для валидатора изменился"
        )

    params = Path(
        "reports/LAB4/validator_params.npz"
    )

    if hashlib.sha256(
        params.read_bytes()
    ).hexdigest() != params_digest:
        raise ValueError(
            "Параметры валидатора изменились во время запуска"
        )

    # base.load_verified сам сверяет SHA-256 модели и загружает её.
    model = base.load_verified(
        {
            "path": path,
            "sha256": digest,
            "kind": kind,
        }
    )

    cfg = SimpleNamespace(
        working_model_path=dl_path,
        features=[
            f"feature_{i:02d}"
            for i in range(20)
        ],
        conf_threshold=0.65,
    )

    validator = DataValidator(cfg).load(params)

    return model, validator


def predict_one(item, assets):
    """Одна задача: предупреждение валидатора и прогноз модели."""
    (
        version,
        path,
        digest,
        kind,
        dl_path,
        dl_digest,
        params_digest,
    ) = assets

    # Не создаём дополнительные потоки внутри каждого процесса.
    # Без этого BLAS/OpenMP в каждом воркере подняли бы свои пулы,
    # и суммарно потоков стало бы workers * N (oversubscription).
    # Параллелизм у нас на уровне процессов (loky), внутри — 1 поток.
    with threadpool_limits(limits=1):
        model, validator = worker_assets(
            version,
            path,
            digest,
            kind,
            dl_path,
            dl_digest,
            params_digest,
        )

        # validator.decide ожидает 2D-массив: (n_samples, n_features).
        rejected, scores = validator.decide(
            np.asarray(
                [item["features"]],
                dtype=np.float64,
            )
        )

        score = float(scores[0])

        probability = base.predict(
            model,
            item["features"],
        )

    # Защита от NaN/Inf: такие значения нельзя отдавать наружу.
    if not math.isfinite(score) or not math.isfinite(probability):
        raise ValueError(
            "Модель или валидатор вернули неконечное значение"
        )

    # Формируем dict, совместимый с base.PredictResponse:
    # FastAPI затем провалидирует его через response_model=BatchResponse.
    return {
        "request_id": item["request_id"],
        "version": version,
        "prediction": int(probability >= 0.5),
        "probability": probability,
        "validation": {
            "suspicious": bool(rejected[0]),
            "score": score,
        },
    }


@app.post(
    "/predict/batch",
    response_model=BatchResponse,
)
def predict_batch(body: BatchRequest):
    """Обрабатываем пакет через joblib и сохраняем порядок."""
    # Все строки одного пакета используют одну версию модели.
    # Версия фиксируется один раз в начале: даже если во время обработки
    # кто-то сделает /promote, весь пакет будет посчитан одной моделью.
    version, _ = base.registry.snapshot()
    registry = base.registry.describe()

    entry = registry["versions"][version]
    dl = registry["versions"]["dl-v1"]

    params_path = Path(
        "reports/LAB4/validator_params.npz"
    )

    # Хеш параметров валидатора фиксируем сейчас, чтобы воркеры
    # проверили именно эти байты (защита от подмены «на лету»).
    params_hash = hashlib.sha256(
        params_path.read_bytes()
    ).hexdigest()

    # assets — маленький неизменяемый кортеж: уходит в каждый воркер
    # как аргумент задачи. Сами файлы воркеры читают по путям.
    assets = (
        version,
        entry["path"],
        entry["sha256"],
        entry["kind"],
        dl["path"],
        dl["sha256"],
        params_hash,
    )

    try:
        # parallel_config:
        #   backend="loky"          — процессы, а не потоки (обходим GIL);
        #   inner_max_num_threads=1 — то же ограничение, что и threadpool_limits,
        #                             но на уровне самого loky-воркера.
        with parallel_config(
            backend="loky",
            inner_max_num_threads=1,
        ):
            # Parallel сохраняет порядок входных задач в результатах,
            # поэтому results соответствуют body.items по индексу.
            results = Parallel(
                n_jobs=body.workers
            )(
                delayed(predict_one)(
                    item.model_dump(),  # pydantic -> обычный dict для воркера
                    assets,
                )
                for item in body.items
            )

    except Exception as exc:
        # Любая ошибка в воркере (включая падение процесса) превращается
        # в 503: пакет не обработан целиком, частичных ответов не отдаём.
        raise HTTPException(
            status_code=503,
            detail=(
                f"Пакет не обработан: "
                f"{type(exc).__name__}: {exc}"
            ),
        ) from exc

    # Учитываем только полностью обработанный пакет.
    # Метрики обновляем под state_lock ЛР6, чтобы не разъехаться с /predict.
    with base.state_lock:
        base.stats["predictions"] += len(results)

        base.stats["warnings"] += sum(
            item["validation"]["suspicious"]
            for item in results
        )

    return {
        "version": version,
        "workers": body.workers,
        "results": results,
    }
