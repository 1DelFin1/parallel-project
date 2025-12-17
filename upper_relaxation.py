import numpy as np
import time
from multiprocessing import Pool
from functools import partial


def f(x: float, y: float) -> float:
    return 4.0 + 2.0 * x ** 2 - 2.0 * x + 2.0 * y ** 2 - 2.0 * y


def worker_function(args, omega, h, n, max_iter, tolerance):
    proc_id, num_procs = args

    # Локальные массивы для этого процесса
    local_u = np.zeros((n, n))  # Точное
    local_f = np.zeros((n, n))  # Правое

    # Определяем диапазон строк для этого процесса
    chunk_size = (n - 2) // num_procs
    i_start = 1 + proc_id * chunk_size
    i_end = min(i_start + chunk_size, n - 1)

    # Инициализация локальных данных
    for i in range(i_start, i_end):
        x = i * h
        for j in range(1, n - 1):
            y = j * h
            local_f[i, j] = f(x, y)

    # Инициализация граничных условий (только для крайних процессов)
    if proc_id == 0:
        for j in range(n):
            y = j * h
            local_u[0, j] = y * y - y + 1.0
            local_u[n - 1, j] = y * y - y + 1.0
    if proc_id == num_procs - 1 or i_end >= n - 1:
        for j in range(n):
            y = j * h
            local_u[n - 1, j] = y * y - y + 1.0

    # Общие граничные условия по y
    for i in range(i_start, i_end):
        x = i * h
        local_u[i, 0] = x * x - x + 1.0
        local_u[i, n - 1] = x * x - x + 1.0

    # Локальный итерационный процесс
    local_max_change = 0.0

    for iteration in range(max_iter):
        max_change = 0.0

        # Красные точки
        for i in range(i_start, i_end):
            j_start = 1 if (i % 2 == 0) else 2
            for j in range(j_start, n - 1, 2):
                old = local_u[i, j]
                gs = 0.25 * (local_u[i - 1, j] + local_u[i + 1, j] +
                             local_u[i, j - 1] + local_u[i, j + 1] - h * h * local_f[i, j])

                local_u[i, j] = (1.0 - omega) * old + omega * gs
                change = abs(local_u[i, j] - old)
                if change > max_change:
                    max_change = change

        # Черные точки
        for i in range(i_start, i_end):
            j_start = 1 if (i % 2 == 1) else 2
            for j in range(j_start, n - 1, 2):
                old = local_u[i, j]
                gs = 0.25 * (local_u[i - 1, j] + local_u[i + 1, j] +
                             local_u[i, j - 1] + local_u[i, j + 1] - h * h * local_f[i, j])

                local_u[i, j] = (1.0 - omega) * old + omega * gs
                change = abs(local_u[i, j] - old)
                if change > max_change:
                    max_change = change

        local_max_change = max(local_max_change, max_change)

        if max_change < tolerance:
            break

    return proc_id, local_u[i_start:i_end, :], local_max_change


def main_simple_parallel():
    num_processes = 8
    n = 256
    omega = 1.89
    h = 1.0 / (n - 1)
    max_iter = 20000
    tolerance = 1e-3

    start_time = time.time()

    with Pool(processes=num_processes) as pool:
        # Подготавливаем аргументы для каждого процесса
        args_list = [(i, num_processes) for i in range(num_processes)]

        worker_func = partial(worker_function,
                              omega=omega, h=h, n=n,
                              max_iter=max_iter, tolerance=tolerance)

        results = pool.map(worker_func, args_list)

    # Собираем результаты
    full_u = np.zeros((n, n))
    max_change_global = 0.0

    for proc_id, local_u, local_max_change in results:
        chunk_size = (n - 2) // num_processes
        i_start = 1 + proc_id * chunk_size
        i_end = min(i_start + chunk_size, n - 1)

        full_u[i_start:i_end, :] = local_u
        max_change_global = max(max_change_global, local_max_change)

    # Добавляем граничные условия
    for j in range(n):
        y = j * h
        full_u[0, j] = y * y - y + 1.0
        full_u[n - 1, j] = y * y - y + 1.0

    for i in range(n):
        x = i * h
        full_u[i, 0] = x * x - x + 1.0
        full_u[i, n - 1] = x * x - x + 1.0

        elapsed_time = time.time() - start_time

        # Вычисление ошибки
        final_error = 0.0
        for i in range(n):
            x = i * h
            for j in range(n):
                y = j * h
                exact = (x * x - x + 1.0) * (y * y - y + 1.0)
                err = abs(full_u[i, j] - exact)
                if err > final_error:
                    final_error = err

        print(f"Использовано процессов: {num_processes}")
        print(f"Потрачено времени: {elapsed_time:.2f} сек")
        print(f"Максимальная ошибка: {final_error:.6e}")

        return full_u


if __name__ == "__main__":
    main_simple_parallel()
