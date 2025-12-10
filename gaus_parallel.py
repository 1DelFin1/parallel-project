import numpy as np
import time
from multiprocessing import Process, Array, Barrier, cpu_count


# Точное аналитическое решение уравнения Пуассона
def u_exact(x, y):
    return (x ** 2 - x + 1) * (y ** 2 - y + 1)


# Правая часть уравнения Пуассона: f(x, y) = -Δu
def f_rhs(x, y):
    return 4.0 - 2.0 * x ** 2 - 2.0 * y ** 2


# Рабочая функция для каждого процесса, реализующая метод Гаусса-Зейделя с красно-черным упорядочением
def gauss_seidel_rb_worker(N, h, F_flat, U_flat, start_row, end_row, tol, max_iter, barrier, converged_flag, changes):
    # Преобразование разделяемых массивов обратно в numpy массивы
    U = np.frombuffer(U_flat.get_obj()).reshape((N + 1, N + 1))
    F = np.frombuffer(F_flat.get_obj()).reshape((N + 1, N + 1))

    # Основной итерационный цикл
    for k in range(max_iter):
        max_diff = 0.0  # Максимальное изменение в текущем процессе на этой итерации

        # Обновление КРАСНЫХ точек (четная сумма индексов i+j)
        for i in range(start_row, end_row):
            for j in range(1, N):  # j от 1 до N-1 (внутренние точки по вертикали)
                if (i + j) % 2 == 0:  # Проверка на красную точку
                    # Формула метода Гаусса-Зейделя для уравнения Пуассона
                    new_val = 0.25 * (U[i + 1, j] + U[i - 1, j] + U[i, j + 1] + U[i, j - 1] - h * h * F[i, j])
                    diff = abs(new_val - U[i, j])  # Изменение значения
                    if diff > max_diff:
                        max_diff = diff
                    U[i, j] = new_val  # Немедленное обновление (в отличие от метода Якоби)
        barrier.wait()  # Ожидание завершения обновления красных точек всеми процессами

        # Обновление ЧЕРНЫХ точек (нечетная сумма индексов i+j)
        for i in range(start_row, end_row):
            for j in range(1, N):
                if (i + j) % 2 == 1:  # Проверка на черную точку
                    new_val = 0.25 * (U[i + 1, j] + U[i - 1, j] + U[i, j + 1] + U[i, j - 1] - h * h * F[i, j])
                    diff = abs(new_val - U[i, j])
                    if diff > max_diff:
                        max_diff = diff
                    U[i, j] = new_val  # Немедленное обновление
        barrier.wait()  # Ожидание завершения обновления черных точек всеми процессами

        # Каждый процесс записывает свое максимальное изменение в общий массив
        changes[start_row // (N // len(changes))] = max_diff
        barrier.wait()  # Ожидание, пока все процессы запишут свои изменения

        # Процесс 0 (обрабатывающий строки начиная с 1) проверяет сходимость
        if start_row == 1:
            if max(changes) < tol:  # Если максимальное изменение по всем процессам меньше допуска
                converged_flag[0] = 1  # Устанавливаем флаг сходимости
        barrier.wait()  # Ожидание завершения проверки сходимости

        # Если достигнута сходимость, прерываем итерации
        if converged_flag[0]:
            break


# Основная функция для параллельного решения уравнения Пуассона методом Гаусса-Зейделя с красно-черным упорядочением
def gauss_seidel_rb_parallel(N=256, tol=1e-6, max_iter=5000, num_procs=4):
    # Проверка корректности количества процессов
    if num_procs < 1 or num_procs > cpu_count():
        num_procs = 1

    h = 1.0 / N  # Шаг сетки
    x = np.linspace(0, 1, N + 1)  # Координаты по оси x (включая границы)
    y = np.linspace(0, 1, N + 1)  # Координаты по оси y (включая границы)
    X, Y = np.meshgrid(x, y, indexing='ij')  # Создание сетки координат

    # Создание разделяемых массивов для межпроцессного взаимодействия
    U_flat = Array('d', (N + 1) * (N + 1))  # 'd' - double, массив для численного решения
    F_flat = Array('d', (N + 1) * (N + 1))  # Массив для правой части уравнения
    converged_flag = Array('i', [0])  # 'i' - integer, флаг сходимости (0/1)
    changes = Array('d', num_procs)  # Массив для хранения максимальных изменений от каждого процесса

    # Преобразование плоских массивов обратно в 2D numpy массивы для удобства
    U = np.frombuffer(U_flat.get_obj()).reshape((N + 1, N + 1))
    F = np.frombuffer(F_flat.get_obj()).reshape((N + 1, N + 1))

    # Инициализация массивов
    F[:, :] = f_rhs(X, Y)  # Вычисление правой части во всех точках сетки
    U[:, :] = 0.0  # Начальное приближение (нули везде)

    # Задание граничных условий из точного решения
    U[:, 0] = u_exact(x, 0)  # Нижняя граница (y=0)
    U[:, -1] = u_exact(x, 1)  # Верхняя граница (y=1)
    U[0, :] = u_exact(0, y)  # Левая граница (x=0)
    U[-1, :] = u_exact(1, y)  # Правая граница (x=1)

    # Создание барьера для синхронизации заданного количества процессов
    barrier = Barrier(num_procs)
    processes = []  # Список для хранения объектов процессов

    # Распределение строк между процессами
    rows_per_proc = N // num_procs  # Примерное количество строк на процесс
    start_time = time.time()  # Начало отсчета времени выполнения

    # Создание и запуск рабочих процессов
    for p in range(num_procs):
        # Определение диапазона строк для текущего процесса
        start_row = 1 + p * rows_per_proc  # Начинаем с 1 (пропускаем нижнюю границу)
        end_row = start_row + rows_per_proc
        if p == num_procs - 1:  # Последний процесс обрабатывает оставшиеся строки
            end_row = N  # Доходим до N-1 (предпоследняя строка)

        # Создание процесса
        proc = Process(target=gauss_seidel_rb_worker,
                       args=(N, h, F_flat, U_flat, start_row, end_row, tol, max_iter, barrier, converged_flag, changes))
        processes.append(proc)
        proc.start()  # Запуск процесса

    # Ожидание завершения всех процессов
    for proc in processes:
        proc.join()

    end_time = time.time()  # Конец отсчета времени выполнения

    # Вычисление максимальной ошибки численного решения по сравнению с точным
    max_error = np.max(np.abs(U - u_exact(X, Y)))

    # Возвращение результатов в виде словаря
    return {
        "U": U,  # Численное решение
        "U_exact": u_exact(X, Y),  # Точное решение
        "x": x,  # Координаты x
        "y": y,  # Координаты y
        "h": h,  # Шаг сетки
        "time": end_time - start_time,  # Время выполнения (секунды)
        "max_error": max_error  # Максимальная абсолютная ошибка
    }


if __name__ == "__main__":
    # Точка входа программы при прямом запуске
    num_procs = 8  # Количество используемых процессов

    # Запуск параллельного решения уравнения Пуассона
    res = gauss_seidel_rb_parallel(N=256, tol=1e-6, max_iter=5000, num_procs=num_procs)

    # Вывод результатов
    print(f"Использовано процессов: {num_procs}")
    print(f"Потрачено времени: {res['time']:.2f} секунд")
    print(f"Максимальная ошибка: {res['max_error']:.3e}")
