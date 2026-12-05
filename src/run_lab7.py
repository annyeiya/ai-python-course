"""ЛР7: запускаем сервис, выполняем измерения и пишем отчёт."""
from __future__ import annotations

import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import httpx
import joblib
import numpy as np
import pandas as pd
import psutil
from scipy.stats import ks_2samp
from sklearn.model_selection import train_test_split

from generator_model import GeneratorConfig, SyntheticGenerator

OUT = Path("reports/LAB7")

# 20 признаков — та же схема, что у модели и валидатора.
FEATURES = [
    f"feature_{i:02d}"
    for i in range(20)
]

# Настройки объявлены до запуска эксперимента.
# Всё, что зависит от них, читает эти константы — менять в одном месте.
WINDOW = 300          # размер окна наблюдения
STEP = 100            # шаг окна (окна перекрываются)
CHANGE = 450          # индекс строки, где в потоке начинается дрейф
DEADLINE = 300        # допустимая задержка обнаружения в строках

PSI_LIMIT = 0.30      # порог PSI (Evidently)
KS_LIMIT = 0.20       # порог KS-статистики (scipy)
CSI_LIMIT = 0.20      # порог CSI по доле предсказаний
MIN_FEATURES = 3      # сколько сдвинутых признаков даёт тревогу


def request_data(frame, workers, prefix):
    """Готовим JSON для одного вызова /predict/batch."""
    # request_id уникален внутри пакета: prefix + индекс строки.
    items = [
        {
            "request_id": f"{prefix}-{i}",
            "features": row.tolist(),
        }
        for i, row in enumerate(
            frame[FEATURES].to_numpy(dtype=float)
        )
    ]

    return {
        "workers": workers,
        "items": items,
    }


def predict(url, frame, workers, prefix):
    """Получаем реальные ответы сервиса и проверяем порядок."""
    outputs = []

    # Сервис ограничивает пакет 2000 элементами, поэтому шлём кусками по 300:
    # так ответы приходят быстрее и проще отладить, если что-то не так.
    for offset in range(0, len(frame), 300):
        body = request_data(
            frame.iloc[offset:offset + 300],
            workers,
            f"{prefix}-{offset}",
        )

        response = httpx.post(
            url + "/predict/batch",
            json=body,
            timeout=180,
        )

        response.raise_for_status()  # 4xx/5xx -> исключение
        data = response.json()

        returned_ids = [
            item["request_id"]
            for item in data["results"]
        ]

        sent_ids = [
            item["request_id"]
            for item in body["items"]
        ]

        # Проверяем три вещи, на которых легко «молча» ошибиться:
        #  1) сервис вернул ожидаемую версию модели;
        #  2) число строк совпадает с отправленным;
        #  3) порядок результатов совпадает с порядком items.
        if (
            data["version"] != "ml-v1"
            or returned_ids != sent_ids
        ):
            raise ValueError(
                "Сервис вернул неверную версию, "
                "число строк или порядок"
            )

        outputs.extend(data["results"])

    return outputs


@contextmanager
def service(registry_path):
    """Запускаем один процесс FastAPI и затем останавливаем его."""
    # Выбираем свободный локальный порт.
    # bind на порт 0 -> ОС сама выдаёт свободный номер.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    url = f"http://127.0.0.1:{port}"

    # Окружение: PYTHONPATH, чтобы uvicorn нашёл batch_service,
    # отдельный реестр ЛР6 и по одному потоку в BLAS/OpenMP,
    # чтобы замеры бенчмарка были сопоставимы.
    env = {
        **os.environ,
        "PYTHONPATH": str(Path("src").resolve()),
        "LAB6_REGISTRY": str(registry_path),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }

    # Лог временный: отдельный файл в reports не создаётся.
    with tempfile.TemporaryFile(
        mode="w+",
        encoding="utf-8",
    ) as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "batch_service:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--workers",
                "1",
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )

        try:
            # Ждём готовности /health не дольше 60 секунд.
            end = time.monotonic() + 60

            while True:
                # Процесс упал или время вышло — показываем хвост лога,
                # иначе диагностировать падение при старте очень сложно.
                if (
                    process.poll() is not None
                    or time.monotonic() > end
                ):
                    log.seek(0)

                    raise RuntimeError(
                        "Сервис не запустился: "
                        + log.read()[-4000:]
                    )

                try:
                    response = httpx.get(
                        url + "/health",
                        timeout=1,
                    )

                    if response.status_code == 200:
                        break

                except httpx.HTTPError:
                    pass  # сервис ещё поднимается — ждём дальше

                time.sleep(0.2)

            yield url, process

        finally:
            # Аккуратное завершение: сначала SIGTERM, затем SIGKILL,
            # если процесс не успел остановиться за 15 секунд.
            process.terminate()

            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=15)


def benchmark(url, frame):
    """Прогрев и три замера с одним и двумя исполнителями."""
    rows = []
    answers = {}

    # (1, 2) — сравнение одного и двух воркеров;
    # repeat=0 — прогрев (не учитываем в выводах, но пишем в rows).
    for workers in (1, 2):
        for repeat in range(4):
            start = time.perf_counter()

            answer = predict(
                url,
                frame,
                workers,
                f"bench-{workers}-{repeat}",
            )

            elapsed = (
                time.perf_counter() - start
            )

            rows.append(
                {
                    "workers": workers,
                    "phase": (
                        "warmup"
                        if repeat == 0
                        else "measurement"
                    ),
                    "repeat": repeat,
                    "rows": len(frame),
                    "seconds": elapsed,
                    "rows_per_second": (
                        len(frame) / elapsed
                    ),
                }
            )

            # Сохраняем ответы для проверки детерминизма.
            answers[workers] = [
                (
                    row["prediction"],
                    row["probability"],
                )
                for row in answer
            ]

    # Результаты при одном и двух исполнителях должны совпадать:
    # иначе параллелизм влияет на результат — это баг.
    for one, two in zip(
        answers[1],
        answers[2],
        strict=True,
    ):
        if (
            one[0] != two[0]
            or abs(one[1] - two[1]) > 1e-6
        ):
            raise ValueError(
                "Ответы одного и двух исполнителей различаются"
            )

    return rows


def worker_control(url, process, frame):
    """Останавливаем процесс loky без дополнительного HTTP-адреса."""
    # Находим дочерние процессы сервиса (рекурсивно, т.к. loky плодит
    # воркеров через менеджер).
    children = psutil.Process(
        process.pid
    ).children(recursive=True)

    workers = []

    # Ищем только дочерние процессы loky запущенного сервиса.
    # Фильтр по "LokyProcess" в cmdline не задевает чужие процессы.
    for child in children:
        try:
            command = " ".join(child.cmdline())

            if "LokyProcess" in command:
                workers.append(child)

        except (
            psutil.NoSuchProcess,
            psutil.AccessDenied,
        ):
            pass  # процесс мог завершиться или недоступен

    if not workers:
        return {
            "passed": False,
            "detail": (
                "Процессы loky не найдены; "
                "контроль не выполнен"
            ),
        }

    # Большой пакет нужен, чтобы остановить работника
    # во время выполнения запроса.
    sample = pd.concat(
        [frame] * 6,
        ignore_index=True,
    ).head(1200)

    body = request_data(
        sample,
        2,
        "fault",
    )

    # Отправляем запрос в отдельном потоке, чтобы иметь возможность
    # убить воркер именно во время его выполнения.
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(
            httpx.post,
            url + "/predict/batch",
            json=body,
            timeout=180,
        )

        time.sleep(0.05)

        if future.done():
            # Пакет успел завершиться до kill — тест не валиден.
            return {
                "passed": False,
                "detail": (
                    "Пакет завершился до остановки исполнителя"
                ),
            }

        worker_pid = workers[0].pid

        # Завершаем один процесс пула.
        workers[0].kill()

        try:
            # Ожидаем, что сервис вернёт 503 с TerminatedWorkerError.
            interrupted = future.result(timeout=180)

            status = interrupted.status_code
            detail = interrupted.text

        except (
            httpx.HTTPError,
            TimeoutError,
        ) as exc:
            status = None
            detail = str(exc)

    # После инцидента сервис должен остаться живым и уметь считать.
    health = httpx.get(
        url + "/health",
        timeout=10,
    ).status_code

    recovered = predict(
        url,
        frame.head(5),
        2,
        "recovery",
    )

    # Контроль пройден, только если:
    #  1) пакет вернул 503;
    #  2) в теле ошибки виден TerminatedWorkerError;
    #  3) /health отвечает 200;
    #  4) восстановленный запрос дал все 5 строк.
    passed = (
        status == 503
        and "TerminatedWorkerError" in detail
        and health == 200
        and len(recovered) == 5
    )

    return {
        "passed": passed,
        "worker_pid": worker_pid,
        "batch_status": status,
        "detail": detail,
        "health_status": health,
        "recovery_count": len(recovered),
    }


def generate(source, seed, count, drift):
    """Создаём поток существующим генератором ЛР5."""
    cfg = GeneratorConfig(
        mode="similar",
        n_rows=count,
        seed=seed,
        features=FEATURES,
        drift=drift,
    )

    return SyntheticGenerator(
        cfg,
        source,
    ).generate()


def csi(reference, current):
    """CSI по долям предсказанных классов."""
    # minlength=2 — чтобы вектор долей всегда был длины 2
    # даже если один класс полностью отсутствует.
    r = np.bincount(
        np.asarray(reference, dtype=int),
        minlength=2,
    ).astype(float)

    c = np.bincount(
        np.asarray(current, dtype=int),
        minlength=2,
    ).astype(float)

    # Псевдосчётчик 0.5 защищает от деления на ноль
    # и от log(0) при пустом классе.
    r = (r + 0.5) / (r.sum() + 1)
    c = (c + 0.5) / (c.sum() + 1)

    return float(
        np.sum((c - r) * np.log(c / r))
    )


def observe(reference, streams):
    """Считаем PSI, KS и CSI для каждого окна каждого потока."""
    # Импортируем Evidently после остановки сервиса.
    # Тяжёлый импорт не должен влиять на замеры бенчмарка.
    from evidently import Report
    from evidently.presets import DataDriftPreset

    records = []      # плоские строки (окно, признак) для таблицы
    snapshots = []    # исходные JSON Evidently по каждому окну
    summaries = []    # сводка по сценарию

    # Референс — эталонное распределение; predicted_class делаем
    # категориальным (строкой), как того ждёт DataDriftPreset.
    ref = reference[FEATURES].copy()

    ref["predicted_class"] = (
        reference["prediction"].astype(str)
    )

    for scenario, frame in streams.items():
        first = None
        false_alerts = 0

        for start in range(
            0,
            len(frame) - WINDOW + 1,
            STEP,
        ):
            end = start + WINDOW
            current = frame.iloc[start:end]

            curr = current[FEATURES].copy()

            curr["predicted_class"] = (
                current["prediction"].astype(str)
            )

            snapshot = Report(
                [
                    DataDriftPreset(
                        columns=FEATURES + ["predicted_class"],
                        method="psi",
                        threshold=PSI_LIMIT,
                    )
                ]
            ).run(
                reference_data=ref,
                current_data=curr,
            )

            # Исходный JSON Evidently для этого окна.
            # json.loads(snapshot.json()) — приводим строку к dict,
            # чтобы потом записать все окна одним JSON-файлом.
            original = json.loads(
                snapshot.json()
            )

            snapshots.append(
                {
                    "scenario": scenario,
                    "window_start": start,
                    "window_end": end,
                    "report": original,
                }
            )

            # Достаём только ValueDrift-метрики по конкретным столбцам.
            psi = {
                metric["config"]["column"]: float(
                    metric["value"]
                )
                for metric in original["metrics"]
                if (
                    metric["config"].get(
                        "type",
                        "",
                    ).endswith("ValueDrift")
                    and "column" in metric["config"]
                )
            }

            expected = set(
                FEATURES + ["predicted_class"]
            )

            # Строгая проверка: должны быть PSI по каждому ожидаемому
            # столбцу, и все они должны быть конечными числами.
            if (
                set(psi) != expected
                or not all(
                    np.isfinite(value)
                    for value in psi.values()
                )
            ):
                raise ValueError(
                    "Evidently не вернул конечный PSI "
                    "по каждому столбцу"
                )

            # KS-статистика (не p-value): при больших окнах p-value
            # почти всегда «значим», поэтому порог ставим по statistic.
            ks = {
                feature: float(
                    ks_2samp(
                        reference[feature],
                        current[feature],
                        method="asymp",
                    ).statistic
                )
                for feature in FEATURES
            }

            value_csi = csi(
                reference["prediction"],
                current["prediction"],
            )

            # Признак сдвинут, только если превышены ОБА порога.
            count = sum(
                psi[feature] >= PSI_LIMIT
                and ks[feature] >= KS_LIMIT
                for feature in FEATURES
            )

            alert = bool(
                count >= MIN_FEATURES
                or value_csi >= CSI_LIMIT
            )

            # На clean считаем все тревоги ложными.
            # В остальных потоках — только до изменения.
            # Окно, пересекающее CHANGE, уже содержит дрейф,
            # поэтому проверяем end <= CHANGE.
            if alert and (
                scenario == "clean"
                or end <= CHANGE
            ):
                false_alerts += 1

            # Первое обнаружение после изменения — отсюда задержка
            # в строках (delay_rows).
            if (
                scenario != "clean"
                and end > CHANGE
                and alert
                and first is None
            ):
                first = {
                    "window_start": start,
                    "window_end": end,
                    "delay_rows": end - CHANGE,
                }

            # Одна строка на (окно, признак): удобно агрегировать в pandas.
            for feature in FEATURES:
                records.append(
                    {
                        "scenario": scenario,
                        "window_start": start,
                        "window_end": end,
                        "feature": feature,
                        "psi": psi[feature],
                        "ks": ks[feature],
                        "prediction_csi": value_csi,
                        "evidently_prediction_psi": (
                            psi["predicted_class"]
                        ),
                        "drifted_features": count,
                        "alert": alert,
                    }
                )

        # Сводка по сценарию: первое обнаружение, ложные тревоги,
        # средняя доля target и средняя доля предсказаний после CHANGE.
        summaries.append(
            {
                "scenario": scenario,
                "first_alert": first,
                "false_alerts": false_alerts,
                "target_share": float(
                    frame.target.iloc[CHANGE:].mean()
                ),
                "prediction_share": float(
                    frame.prediction.iloc[CHANGE:].mean()
                ),
            }
        )

    return records, snapshots, summaries


def make_report(
    example,
    benches,
    control,
    records,
    summaries,
    error,
):
    """Пишем отчёт по фактически полученным результатам."""
    lines = [
        "# ЛР7. Параллельный прогноз и дрейф",
        "",
        "Дата: 05.12.26",
        "",
        "Коммит кода: ",
        "",
        "## 1. Метод /predict/batch",
        "",
        (
            "Сервис принимает пакет и число исполнителей; "
            "joblib сохраняет порядок ответов. На каждую "
            "строку возвращаются прогноз и предупреждение "
            "валидатора ЛР4."
        ),
    ]

    if example:
        lines += [
            "",
            "Реальный вход:",
            "```json",
            json.dumps(
                example[0],
                ensure_ascii=False,
                indent=2,
            ),
            "```",
            "Реальный ответ:",
            "```json",
            json.dumps(
                example[1],
                ensure_ascii=False,
                indent=2,
            ),
            "```",
        ]

    else:
        lines.append(
            "Пример не получен."
        )

    lines += [
        "",
        "## 2. Измерения скорости",
        "",
        (
            "Один пакет по 200 строк; прогрев и три повтора "
            "на каждый режим. Время включает HTTP; "
            "пропускная способность = строки / секунды."
        ),
        "",
        (
            "| Исполнители | Этап | Повтор | Строк | "
            "Время, с | Строк/с |"
        ),
        "|---:|---|---:|---:|---:|---:|",
    ]

    for row in benches:
        lines.append(
            f"| {row['workers']} | "
            f"{row['phase']} | "
            f"{row['repeat']} | "
            f"{row['rows']} | "
            f"{row['seconds']:.6f} | "
            f"{row['rows_per_second']:.2f} |"
        )

    if not benches:
        lines.append(
            "| — | нет данных | — | — | — | — |"
        )

    measured = [
        row
        for row in benches
        if row["phase"] == "measurement"
    ]

    if {
        row["workers"]
        for row in measured
    } == {1, 2}:
        one = statistics.median(
            row["seconds"]
            for row in measured
            if row["workers"] == 1
        )

        two = statistics.median(
            row["seconds"]
            for row in measured
            if row["workers"] == 2
        )

        speedup = one / two

        if 1 < speedup < 2:
            conclusion = (
                "Ускорение сублинейное: "
                "оно меньше числа исполнителей."
            )
        elif speedup <= 1:
            conclusion = "Ускорения нет."
        else:
            conclusion = (
                "Ускорение не является сублинейным."
            )

        lines += [
            "",
            (
                f"Медианное ускорение: {speedup:.3f}x. "
                f"{conclusion} Накладные расходы: HTTP, "
                "передача задач процессам и конкуренция "
                "за ресурсы."
            ),
        ]

    lines += [
        "",
        "## 3. Оконный мониторинг",
        "",
        (
            "Окно 300 строк, шаг 100; референс — до 1000 "
            "строк test-части, генератор использует train. "
            "Evidently считает PSI по 20 признакам и "
            "предсказанному классу; scipy считает KS "
            "по признакам; CSI рассчитан по долям "
            "предсказанных классов со сглаживанием 0.5. "
            "Дрейф не измеряет accuracy."
        ),
        "",
        "## 4. Пороги и дриллы",
        "",
        (
            "Тревога: хотя бы 3 признака одновременно "
            "PSI >= 0.30 и KS >= 0.20 либо CSI >= 0.20. "
            "Изменение начинается с индекса 450, "
            "объявленный срок — 300 строк. Задержка = "
            "конец первого тревожного окна минус 450. "
            "Для clean ложные тревоги считаются на всех "
            "окнах, для дриллов — только на окнах, "
            "завершившихся до изменения."
        ),
        "",
        (
            "| Сценарий | Окно срабатывания | "
            "Задержка, строк | Ложных тревог | "
            "target=1 | prediction=1 |"
        ),
        "|---|---|---:|---:|---:|---:|",
    ]

    for row in summaries:
        first = row["first_alert"]

        if first:
            window = (
                f"[{first['window_start']}, "
                f"{first['window_end']})"
            )
            delay = first["delay_rows"]
        else:
            window = "нет"
            delay = "—"

        lines.append(
            f"| {row['scenario']} | "
            f"{window} | "
            f"{delay} | "
            f"{row['false_alerts']} | "
            f"{row['target_share']:.4f} | "
            f"{row['prediction_share']:.4f} |"
        )

    if not summaries:
        lines.append(
            "| нет данных | — | — | — | — | — |"
        )

    lines += [
        "",
        (
            "clean — без искусственного изменения; "
            "mean_shift — сдвиг средних генератора на 3; "
            "class_share — задана доля истинного класса 1, "
            "равная 0.97. Истинные метки target не равны "
            "прогнозам; изменение target не гарантирует "
            "тревогу CSI."
        ),
        "",
        "## 5. Метрики и отчёт Evidently",
        "",
        (
            "drift_metrics.csv содержит показатели для "
            "каждого признака и окна; evidently_report.json "
            "содержит исходные отчёты Evidently по каждому "
            "окну. Ниже показаны все оконные метрики; "
            "PSI/KS записаны парами по каждому признаку."
        ),
    ]

    scenarios = dict.fromkeys(
        row["scenario"]
        for row in records
    )

    for scenario in scenarios:
        lines += [
            "",
            f"### {scenario}",
        ]

        starts = sorted(
            {
                row["window_start"]
                for row in records
                if row["scenario"] == scenario
            }
        )

        for start in starts:
            group = [
                row
                for row in records
                if (
                    row["scenario"] == scenario
                    and row["window_start"] == start
                )
            ]

            first = group[0]

            pairs = ", ".join(
                (
                    f"{row['feature']}="
                    f"{row['psi']:.4f}/"
                    f"{row['ks']:.4f}"
                )
                for row in group
            )

            lines.append(
                f"- [{start}, {first['window_end']}): "
                f"тревога={first['alert']}; "
                "признаков по порогу="
                f"{first['drifted_features']}; "
                f"CSI={first['prediction_csi']:.6f}; "
                "PSI предсказанного класса="
                f"{first['evidently_prediction_psi']:.6f}; "
                f"PSI/KS: {pairs}"
            )

    lines += [
        "",
        "## Остановка исполнителя",
        "",
        "```json",
        json.dumps(
            control,
            ensure_ascii=False,
            indent=2,
        ),
        "```",
        (
            "Остановка проверяется снаружи процесса сервиса "
            "без специального HTTP-адреса. Это не гарантирует "
            "сохранение прерванного пакета."
        ),
        "",
        "## Вывод",
        "",
    ]

    clean = next(
        (
            row
            for row in summaries
            if row["scenario"] == "clean"
        ),
        None,
    )

    if clean:
        lines.append(
            f"Чистый поток: ложных тревог "
            f"{clean['false_alerts']}. "
        )

    for row in summaries:
        if row["scenario"] != "clean":
            first = row["first_alert"]

            passed = bool(
                first
                and first["delay_rows"] <= DEADLINE
                and row["false_alerts"] <= 1
            )

            result = (
                "обнаружен в срок"
                if passed
                else "критерий не выполнен"
            )

            lines.append(
                f"{row['scenario']}: {result}."
            )

    if error:
        lines += [
            "",
            f"Ошибка выполнения: {error}",
        ]

    return "\n".join(lines) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # Убираем только результаты текущего запуска.
    for name in (
        "parallel_benchmark.csv",
        "drift_metrics.csv",
        "evidently_report.json",
        "lab7_report.md",
    ):
        (OUT / name).unlink(missing_ok=True)

    example = None
    benches = []
    control = None
    records = []
    summaries = []
    error = None

    try:
        if joblib.cpu_count() < 2:
            raise RuntimeError(
                "Нужно не менее двух доступных CPU "
                "для сравнения и проверки остановки"
            )

        data = pd.read_csv(
            "data/raw/dataset.csv"
        )

        if list(data.columns) != FEATURES + ["target"]:
            raise ValueError(
                "Ожидаются 20 признаков и target"
            )

        # Используем разбиение с seed предыдущих работ.
        train_val, test = train_test_split(
            np.arange(len(data)),
            test_size=0.15,
            stratify=data.target,
            random_state=511,
        )

        train, _ = train_test_split(
            train_val,
            test_size=0.15 / 0.85,
            stratify=data.target.iloc[train_val],
            random_state=511,
        )

        source = (
            data.iloc[train]
            .reset_index(drop=True)
        )

        reference = (
            data.iloc[test]
            .head(1000)
            .reset_index(drop=True)
        )

        if len(reference) < 200:
            raise ValueError(
                "Для бенчмарка требуется минимум "
                "200 строк референса"
            )

        registry = json.loads(
            Path(
                "reports/LAB6/registry.json"
            ).read_text(encoding="utf-8")
        )

        # Для эксперимента фиксируем ML-модель.
        registry["active"] = "ml-v1"
        registry["previous"] = None

        for name in registry["versions"]:
            registry["versions"][name]["status"] = (
                "рабочая"
                if name == "ml-v1"
                else "пробная"
            )

        # Основной реестр ЛР6 не изменяем.
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "registry.json"

            path.write_text(
                json.dumps(
                    registry,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            # Первый запуск: скорость и остановка исполнителя.
            with service(path) as (url, process):
                body = request_data(
                    reference.head(1),
                    1,
                    "example",
                )

                response = httpx.post(
                    url + "/predict/batch",
                    json=body,
                    timeout=180,
                )

                response.raise_for_status()

                example = (
                    body,
                    response.json(),
                )

                benches = benchmark(
                    url,
                    reference.head(200),
                )

                pd.DataFrame(benches).to_csv(
                    OUT / "parallel_benchmark.csv",
                    index=False,
                )

                try:
                    control = worker_control(
                        url,
                        process,
                        reference.head(200),
                    )

                except Exception as exc:  # noqa: BLE001
                    # Записываем сбой контроля и продолжаем дриллы.
                    control = {
                        "passed": False,
                        "detail": (
                            f"{type(exc).__name__}: {exc}"
                        ),
                    }

            # Второй запуск: получаем прогнозы потоков.
            streams = {}

            with service(path) as (url, _):
                ref_output = predict(
                    url,
                    reference,
                    1,
                    "ref",
                )

                reference["prediction"] = [
                    row["prediction"]
                    for row in ref_output
                ]

                scenarios = [
                    ("clean", {}),
                    (
                        "mean_shift",
                        {"mean_shift": 3.0},
                    ),
                    (
                        "class_share",
                        {"class_one_share": 0.97},
                    ),
                ]

                for scenario, drift in scenarios:
                    prefix = generate(
                        source,
                        1201,
                        CHANGE,
                        {},
                    )

                    suffix = generate(
                        source,
                        1202,
                        900 - CHANGE,
                        drift,
                    )

                    frame = pd.concat(
                        [prefix, suffix],
                        ignore_index=True,
                    )

                    output = predict(
                        url,
                        frame,
                        1,
                        scenario,
                    )

                    frame["prediction"] = [
                        row["prediction"]
                        for row in output
                    ]

                    streams[scenario] = frame

        # Сервис остановлен: теперь рассчитываем окна.
        records, snapshots, summaries = observe(
            reference,
            streams,
        )

        pd.DataFrame(records).to_csv(
            OUT / "drift_metrics.csv",
            index=False,
        )

        (OUT / "evidently_report.json").write_text(
            json.dumps(
                snapshots,
                ensure_ascii=False,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

    except Exception as exc:  # noqa: BLE001
        # Даже при ошибке сохраняем доступную часть отчёта.
        error = f"{type(exc).__name__}: {exc}"

    report = make_report(
        example,
        benches,
        control,
        records,
        summaries,
        error,
    )

    (OUT / "lab7_report.md").write_text(
        report,
        encoding="utf-8",
    )

    print(report)

    clean = next(
        (
            row
            for row in summaries
            if row["scenario"] == "clean"
        ),
        None,
    )

    drift_ok = all(
        row["first_alert"]
        and row["first_alert"]["delay_rows"] <= DEADLINE
        and row["false_alerts"] <= 1
        for row in summaries
        if row["scenario"] != "clean"
    )

    ok = (
        not error
        and bool(control and control["passed"])
        and bool(clean and clean["false_alerts"] <= 1)
        and len(summaries) == 3
        and drift_ok
    )

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
