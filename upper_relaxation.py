import numpy as np
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import cpu_count
import os


def f(x: float, y: float) -> float:
    """Правая часть уравнения Пуассона"""
    return 2.0 * (x * x - x + 1.0) + 2.0 * (y * y - y + 1.0)


def compare_offense(object_vector: np.ndarray, compare_vec: np.ndarray) -> float:
    """Вычисление максимальной разницы между двумя матрицами"""
    return np.max(np.abs(compare_vec - object_vector))


def update_chunk(args):
    """Обновление чанка матрицы (красных или черных точек)"""
    i_start, i_end, vec, vec_copy, is_red, omega, u_val, h_val, n = args
    result_chunk = vec_copy[i_start:i_end].copy()

    for i in range(max(1, i_start), min(i_end, n - 1)):
        row = result_chunk[i - i_start]
        for j in range(1, n - 1):
            # Проверка: красные точки - четная сумма, черные - нечетная
            if ((i + j) % 2 == 0) == is_red:
                x = i / u_val
                y = j / u_val
                row[j] = (omega / 4.0) * (
                        vec[i - 1][j] +
                        vec[i + 1][j] +
                        vec[i][j - 1] +
                        vec[i][j + 1] -
                        h_val * h_val * f(x, y)
                ) + (1.0 - omega) * vec[i][j]

    return i_start, result_chunk


def main():
    # Настройка количества потоков
    if len(sys.argv) > 1:
        num_threads = int(sys.argv[1])
    else:
        num_threads = cpu_count()

    print(f"Using {num_threads} threads")

    start_time = time.time()

    # Параметры метода
    omega = 1.99  # Параметр релаксации (почти оптимальный для метода SOR)
    n = 1024
    u_val = n - 1
    h = 1.0 / u_val
    steps = 500000

    # Инициализация массивов
    vec = np.zeros((n, n), dtype=np.float32)
    p_vec = np.zeros((n, n), dtype=np.float32)

    # Задание граничных условий
    x_vals = np.linspace(0, 1, n)
    boundary_vals = x_vals ** 2 - x_vals + 1.0

    vec[:, 0] = boundary_vals
    vec[:, n - 1] = boundary_vals
    vec[0, :] = boundary_vals
    vec[n - 1, :] = boundary_vals

    # Вычисление точного решения
    X, Y = np.meshgrid(x_vals, x_vals, indexing='ij')
    p_vec = (X ** 2 - X + 1.0) * (Y ** 2 - Y + 1.0)

    vec_copy = vec.copy()

    # Подготовка чанков для параллельной обработки
    chunk_size = max(1, n // num_threads)

    counts = 0
    converged = False

    for step in range(steps):
        counts += 1

        # Обновление красных точек (четные i+j)
        red_chunks = []
        for i in range(0, n, chunk_size):
            red_chunks.append((i, min(i + chunk_size, n), vec, vec_copy, True, omega, u_val, h, n))

        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = [executor.submit(update_chunk, chunk) for chunk in red_chunks]

            for future in as_completed(futures):
                i_start, updated_chunk = future.result()
                vec_copy[i_start:i_start + len(updated_chunk)] = updated_chunk

        vec = vec_copy.copy()

        # Обновление черных точек (нечетные i+j)
        black_chunks = []
        for i in range(0, n, chunk_size):
            black_chunks.append((i, min(i + chunk_size, n), vec, vec_copy, False, omega, u_val, h, n))

        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = [executor.submit(update_chunk, chunk) for chunk in black_chunks]

            for future in as_completed(futures):
                i_start, updated_chunk = future.result()
                vec_copy[i_start:i_start + len(updated_chunk)] = updated_chunk

        vec = vec_copy.copy()

        # Проверка сходимости каждые 500 итераций
        if counts % 500 == 0:
            difference = compare_offense(p_vec, vec_copy)
            print(f"{counts} iteration, max difference between real and close result is: {difference}")

            if difference <= 0.001:
                converged = True
                break

    # Сохранение результатов
    np.savetxt("u_result.txt",
               np.column_stack([X.flatten(), Y.flatten(), vec_copy.flatten()]),
               header="x\ty\tu(x,y)",
               fmt="%.5f\t%.5f\t%.8f",
               comments='')

    elapsed_time = time.time() - start_time
    print(f"Time elapsed in main loop: {elapsed_time:.2f} seconds")
    print(f"Converged: {converged}, Iterations: {counts}")
    print("done")


if __name__ == "__main__":
    main()