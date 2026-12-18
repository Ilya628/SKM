#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

#ifndef _OPENMP
#error "Build with OpenMP enabled (-fopenmp)"
#endif

int main(int argc, char **argv)
{
    const long long n = 1000000;
    long long sum = 0;
    int actual_threads = 0;
    int requested_threads = 4;
    if (argc > 2) return 2;
    if (argc == 2) {
        char *end = NULL;
        errno = 0;
        long value = strtol(argv[1], &end, 10);
        if (errno || end == argv[1] || *end || value < 1 || value > 256) return 2;
        requested_threads = (int)value;
    }
    omp_set_dynamic(0);
    omp_set_num_threads(requested_threads);
    const double start = omp_get_wtime();
    #pragma omp parallel shared(actual_threads) reduction(+:sum)
    {
        #pragma omp single
        actual_threads = omp_get_num_threads();
        #pragma omp for schedule(static)
        for (long long i = 1; i <= n; ++i) sum += i;
    }
    const long long expected = n * (n + 1) / 2;
    printf("OpenMP=%d requested=%d actual=%d sum=%lld expected=%lld seconds=%.6f\n",
           _OPENMP, requested_threads, actual_threads, sum, expected,
           omp_get_wtime() - start);
    if (sum != expected || actual_threads != requested_threads) {
        fputs("FAIL: OpenMP environment check\n", stderr);
        return 1;
    }
    puts("PASS");
    return 0;
}
