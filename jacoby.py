import numpy as np
import time
from multiprocessing import Process, Array, Barrier, cpu_count


# Аналитическое (точное) решение уравнения Пуассона
def u_exact(x, y):
    return (x ** 2 - x + 1) * (y ** 2 - y + 1)


# Правая часть уравнения Пуассона: f(x, y) = -Δu
def f_rhs(x, y):
    return 4.0 - 2.0 * x ** 2 - 2.0 * y ** 2


# Функция рабочего процесса для метода Якоби
def jacobi_worker(N, h, F_flat, U_flat, start_row, end_row, tol, max_iter, barrier, converged_flag):
    # Преобразование плоских массивов обратно в 2D массивы для удобной работы
    U = np.frombuffer(U_flat.get_obj()).reshape((N + 1, N + 1))
    F = np.frombuffer(F_flat.get_obj()).reshape((N + 1, N + 1))
    # Локальная копия для обновления значений
    U_new = U.copy()

    # Основной цикл итераций
    for k in range(max_iter):
        max_diff = 0.0

        # Обновление внутренних точек в назначенных строках
        for i in range(start_row, end_row):
            for j in range(1, N):
                # Формула метода Якоби для уравнения Пуассона
                U_new[i, j] = 0.25 * (U[i + 1, j] + U[i - 1, j] + U[i, j + 1] + U[i, j - 1] - h * h * F[i, j])
                # Вычисление максимального изменения для проверки сходимости
                diff = abs(U_new[i, j] - U[i, j])
                if diff > max_diff:
                    max_diff = diff

        # Барьер 1: ждем завершения вычислений всеми процессами
        barrier.wait()

        # Копируем обновленные значения обратно в общий массив
        U[start_row:end_row, 1:N] = U_new[start_row:end_row, 1:N]

        # Барьер 2: ждем завершения копирования всеми процессами
        barrier.wait()

        # Барьер 3: проверка сходимости (выполняется только одним процессом)
        barrier.wait()
        if start_row == 1:  # Только первый процесс проверяет сходимость
            if max_diff < tol:
                converged_flag[0] = 1  # Устанавливаем флаг сходимости
        barrier.wait()

        # Если достигнута сходимость, выходим из цикла
        if converged_flag[0]:
            break


# Основная функция для решения уравнения Пуассона параллельным методом Якоби
def jacobi_poisson_parallel(N=256, tol=1e-6, max_iter=10000, num_procs=4):
    # Проверка корректности количества процессов
    if num_procs < 1 or num_procs > cpu_count():
        num_procs = 1

    h = 1.0 / N  # Шаг сетки
    x = np.linspace(0, 1, N + 1)  # Координаты по x
    y = np.linspace(0, 1, N + 1)  # Координаты по y

    # Создание разделяемых массивов для использования в процессах
    # 'd' - double precision float, 'i' - integer
    U_flat = Array('d', (N + 1) * (N + 1))  # Массив для решения
    F_flat = Array('d', (N + 1) * (N + 1))  # Массив для правой части
    converged_flag = Array('i', [0])  # Флаг сходимости (0 - не сошлось, 1 - сошлось)

    # Преобразование плоских массивов в 2D массивы
    U = np.frombuffer(U_flat.get_obj()).reshape((N + 1, N + 1))
    F = np.frombuffer(F_flat.get_obj()).reshape((N + 1, N + 1))

    # Создание сетки координат
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Инициализация массивов
    F[:, :] = f_rhs(X, Y)  # Вычисление правой части во всех точках
    U[:, :] = 0.0  # Начальное приближение (нули)

    # Задание граничных условий из точного решения
    U[:, 0] = u_exact(x, 0)  # Нижняя граница
    U[:, -1] = u_exact(x, 1)  # Верхняя граница
    U[0, :] = u_exact(0, y)  # Левая граница
    U[-1, :] = u_exact(1, y)  # Правая граница

    # Создание барьера для синхронизации процессов
    barrier = Barrier(num_procs)
    processes = []

    # Распределение строк между процессами
    rows_per_proc = N // num_procs
    start_time = time.time()  # Начало отсчета времени

    # Создание и запуск рабочих процессов
    for p in range(num_procs):
        start_row = 1 + p * rows_per_proc  # Первая строка для процесса
        end_row = start_row + rows_per_proc  # Последняя строка для процесса
        if p == num_procs - 1:  # Последний процесс обрабатывает оставшиеся строки
            end_row = N

        # Создание процесса
        proc = Process(target=jacobi_worker,
                       args=(N, h, F_flat, U_flat, start_row, end_row, tol, max_iter, barrier, converged_flag))
        processes.append(proc)
        proc.start()

    # Ожидание завершения всех процессов
    for proc in processes:
        proc.join()

    end_time = time.time()  # Конец отсчета времени

    # Вычисление максимальной ошибки по сравнению с точным решением
    max_error = np.max(np.abs(U - u_exact(X, Y)))

    # Возвращение результатов в виде словаря
    return {
        "U": U,  # Численное решение
        "U_exact": u_exact(X, Y),  # Точное решение
        "x": x,  # Координаты x
        "y": y,  # Координаты y
        "h": h,  # Шаг сетки
        "time": end_time - start_time,  # Время выполнения
        "max_error": max_error  # Максимальная ошибка
    }


if __name__ == "__main__":
    # Точка входа программы
    num_procs = 8  # Количество используемых процессов
    # Запуск решения уравнения Пуассона
    res = jacobi_poisson_parallel(N=256, tol=1e-6, max_iter=5000, num_procs=num_procs)

    # Вывод результатов
    print(f"Использовано процессов: {num_procs}")
    print(f"Потрачено времени: {res['time']:.2f} секунд")
    print(f"Максимальная ошибка: {res['max_error']:.3e}")
