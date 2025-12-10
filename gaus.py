import numpy as np
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import cpu_count


def f(x: float, y: float) -> float:
    return 2.0 * (x * x - x + 1.0) + 2.0 * (y * y - y + 1.0)


def compare_offense(object_vector: np.ndarray, compare_vec: np.ndarray) -> float:
    return np.max(np.abs(compare_vec - object_vector))


def make_vec(red_vec: np.ndarray, black_vec: np.ndarray) -> np.ndarray:
    n = red_vec.shape[0]
    result = np.zeros((n, n))

    # Используем маски для ускорения
    mask_even = np.fromfunction(lambda i, j: (i + j) % 2 == 0, (n, n), dtype=int)
    mask_odd = np.fromfunction(lambda i, j: (i + j) % 2 == 1, (n, n), dtype=int)

    result[mask_even] = red_vec[mask_even]
    result[mask_odd] = black_vec[mask_odd]

    return result


def update_red_chunk(args):
    i_start, i_end, red_vec, black_vec, u, h, n = args
    for i in range(i_start, min(i_end, n)):
        if i == 0 or i == n - 1:
            continue

        for j in range(1, n - 1):
            if (i + j) % 2 == 0:
                x = i / u
                y = j / u
                red_vec[i, j] = 0.25 * (
                        black_vec[i - 1, j] +
                        black_vec[i + 1, j] +
                        black_vec[i, j - 1] +
                        black_vec[i, j + 1] -
                        h * h * f(x, y)
                )
    return (i_start, i_end, red_vec)


def update_black_chunk(args):
    i_start, i_end, black_vec, red_vec, u, h, n = args
    for i in range(i_start, min(i_end, n)):
        if i == 0 or i == n - 1:
            continue

        for j in range(1, n - 1):
            if (i + j) % 2 == 1:
                x = i / u
                y = j / u
                black_vec[i, j] = 0.25 * (
                        red_vec[i - 1, j] +
                        red_vec[i + 1, j] +
                        red_vec[i, j - 1] +
                        red_vec[i, j + 1] -
                        h * h * f(x, y)
                )
    return (i_start, i_end, black_vec)


def main():
    # Настройка количества потоков
    if len(sys.argv) > 1:
        num_threads = int(sys.argv[1])
    else:
        num_threads = cpu_count()

    print(f"Using {num_threads} threads")

    start_time = time.time()

    # Параметры
    n = 512
    u = n - 1
    h = 1.0 / u
    steps = 500000

    # Инициализация массивов
    vec = np.zeros((n, n))
    p_vec = np.zeros((n, n))

    # Задание граничных условий
    x_vals = np.linspace(0, 1, n)
    y_vals = np.linspace(0, 1, n)
    boundary_vals = x_vals ** 2 - x_vals + 1.0

    vec[:, 0] = boundary_vals
    vec[:, n - 1] = boundary_vals
    vec[0, :] = boundary_vals
    vec[n - 1, :] = boundary_vals

    # Вычисление точного решения
    for i in range(n):
        for j in range(n):
            x = i / u
            y = j / u
            p_vec[i, j] = (x * x - x + 1.0) * (y * y - y + 1.0)

    red_vec = vec.copy()
    black_vec = vec.copy()
    vec_copy = vec.copy()

    # Разделение на чанки для параллельной обработки
    chunk_size = max(1, n // num_threads)
    red_chunks = []
    black_chunks = []

    for i in range(0, n, chunk_size):
        red_chunks.append((i, i + chunk_size, red_vec, black_vec, u, h, n))
        black_chunks.append((i, i + chunk_size, black_vec, red_vec, u, h, n))

    counts = 0
    converged = False

    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        for step in range(steps):
            counts += 1

            # Обновление красных точек
            futures = [executor.submit(update_red_chunk, chunk) for chunk in red_chunks]
            for future in futures:
                i_start, i_end, updated_red = future.result()
                red_vec[i_start:i_end, :] = updated_red[i_start:i_end, :]

            # Обновление черных точек
            futures = [executor.submit(update_black_chunk, chunk) for chunk in black_chunks]
            for future in futures:
                i_start, i_end, updated_black = future.result()
                black_vec[i_start:i_end, :] = updated_black[i_start:i_end, :]

            # Проверка сходимости
            if counts % 2000 == 0:
                vec_copy = make_vec(red_vec, black_vec)
                difference = compare_offense(p_vec, vec_copy)
                print(f"{counts} iteration, max difference between real and close result is: {difference}")

                if difference <= 0.001:
                    print("gol")
                    converged = True
                    break

    # Сохранение результатов
    with open("u_result.txt", "w") as f:
        f.write("x\ty\tu(x,y)\n")
        for i in range(n):
            for j in range(n):
                x = i / u
                y = j / u
                f.write(f"{x:.5f}\t{y:.5f}\t{vec_copy[i, j]:.8f}\n")

    elapsed_time = time.time() - start_time
    print(f"Time elapsed in main loop: {elapsed_time:.2f} seconds")
    print(f"Converged: {converged}, Iterations: {counts}")
    print("done")


if __name__ == "__main__":
    main()
