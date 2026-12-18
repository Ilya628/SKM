# Уравнение Пуассона · Вариант 19

Толстобров Илья Андреевич, группа 214

[Отчёт в PDF](report/main.pdf) · [Сводные данные с «Полюса»](data/)

## Сборка

В Linux с GCC, MPI и CUDA Toolkit выполните из корня проекта команды для нужных этапов.

```bash
make -C stage1_openmp
make -C stage2_mpi
make -C stage3_hybrid
make -C stage4_cuda ARCH=sm_60 HOST_COMP=mpicc
```

Первая команда собирает последовательную и OpenMP-версии из общего файла. Директивы OpenMP активны при сборке с `-fopenmp`. Для Tesla P100 используется `sm_60`. На каждый процесс MPI в версии CUDA нужна отдельная GPU.

## Запуск

Примеры для уже выделенного вычислительного узла

```bash
./stage1_openmp/build/poisson --nx 80 --ny 80
./stage1_openmp/build/poisson_omp --nx 80 --ny 80 --threads 4
mpiexec -n 4 ./stage2_mpi/build/poisson_mpi --nx 80 --ny 80
mpiexec -n 2 ./stage4_cuda/build/poisson_cuda --nx 800 --ny 1200
```

На «Полюсе» команда `python3 scripts/run_stages_polus.py --stage all` выводит план. Отправка заданий требует флага `--submit`.

В основной серии каждую конфигурацию запускали 10 раз до сходимости. В файле `data/gpu_large.csv` приведены три замера на каждой конфигурации для 1000 итераций на сетке 13000 × 19500. Они показывают ускорение двух GPU относительно одной.

## Ветки

Ветка `main` содержит все этапы и отчёт. Ветки `sequential`, `openmp`, `mpi`, `hybrid` и `cuda` фиксируют последовательное добавление сборок из готовых исходников при подготовке проекта к сдаче.
