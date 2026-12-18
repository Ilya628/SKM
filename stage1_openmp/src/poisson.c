/* Задача 1, вариант 19. */

#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#elif defined(_WIN32)
#include <windows.h>
#else
#include <sys/time.h>
#endif

/* Реальное прошедшее время */
static double wall_time(void)
{
#ifdef _OPENMP
    return omp_get_wtime();
#elif defined(_WIN32)
    LARGE_INTEGER count, frequency;
    QueryPerformanceCounter(&count);
    QueryPerformanceFrequency(&frequency);
    return (double)count.QuadPart / (double)frequency.QuadPart;
#else
    struct timeval t;
    gettimeofday(&t, NULL);
    return t.tv_sec + t.tv_usec*1e-6;
#endif
}


/* Timings are local to each rank. Only the main CPU thread updates them.
 * --profile enables individual loops; lifecycle phases are always measured.
 * GPU profiling synchronizes launches and must not be used for speedup runs. */
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/time.h>
#endif
static int benchmark_iterations=0;
static int profile_enabled=0, profile_rank=0, profile_count=0;
static const char *profile_names[128];
static double profile_seconds[128];
static unsigned long long profile_calls[128];
static double profile_now(void)
{
#ifdef _WIN32
    LARGE_INTEGER n,f;
    QueryPerformanceCounter(&n); QueryPerformanceFrequency(&f);
    return (double)n.QuadPart/(double)f.QuadPart;
#else
    struct timeval t; gettimeofday(&t,NULL);
    return (double)t.tv_sec+(double)t.tv_usec*1e-6;
#endif
}
static void profile_add(const char *name,double seconds)
{
    int i;
    for (i=0;i<profile_count;++i) if (!strcmp(profile_names[i],name)) break;
    if (i==profile_count) {
        if (profile_count==128) return;
        profile_names[i]=name; ++profile_count;
    }
    profile_seconds[i]+=seconds; ++profile_calls[i];
}
static double profile_begin(void) { return profile_enabled ? profile_now() : 0; }
static void profile_end(const char *name,double start)
{ if (profile_enabled) profile_add(name,profile_now()-start); }
static void profile_report(void)
{
    /* One line per rank. No collective operations after MPI_Finalize. */
    char line[24576];
    int used=snprintf(line,sizeof(line),"TIMING {\"rank\":%d,\"detailed\":%s,\"benchmark_iterations\":%d,\"sections\":{",
                       profile_rank,profile_enabled ? "true" : "false",benchmark_iterations);
    for (int i=0;i<profile_count;++i)
        used+=snprintf(line+used,sizeof(line)-(size_t)used,
            "%s\"%s\":{\"seconds\":%.9g,\"calls\":%llu}",i ? "," : "",
            profile_names[i],profile_seconds[i],profile_calls[i]);
    snprintf(line+used,sizeof(line)-(size_t)used,"}}\n");
    fputs(line,stderr);
}

typedef struct {
    int nx, ny;             /* Число интервалов по x и y. */
    int maxiter;            /* Ограничение числа итераций. */
    int manufactured;       /* Отдельная задача для проверки программы. */
    int threads;            /* Число потоков в OpenMP-сборке. */
    double tol;             /* Допуск по сеточной норме изменения решения. */
    const char *output;
} Options;

typedef struct {
    int nx, ny, sx, sy;     /* sx = nx-1, sy = ny-1: внутренние узлы. */
    size_t n;
    double hx, hy, ax, ay, epsilon;
    double *q, *fraction, *rhs;
} Problem;

static double *create_vector(size_t n)
{
    double *vector = calloc(n, sizeof(double));
    if (vector == NULL) {
        fprintf(stderr, "Not enough memory\n");
        exit(1);
    }
    return vector;
}

/* Длина пересечения вертикального сечения круга с отрезком [y0,y1].
 * Здесь центр единичного круга находится в (0,0). */
static double circle_height(double x, double y0, double y1)
{
    double radius_y = sqrt(fmax(0.0, 1.0 - x*x));
    double top = fmin(y1, radius_y);
    double bottom = fmax(y0, -radius_y);
    if (top <= bottom) {
        return 0.0;
    }
    return top - bottom;
}

/* Приближённая площадь */
static double circle_area(double x0, double x1, double y0, double y1)
{
    enum { MAX_CUTS = 8 };
    double cuts[MAX_CUTS];
    double area = 0.0;
    double left = fmax(-1.0, x0);
    double right = fmin(1.0, x1);
    int count = 0;

    if (left >= right || y0 >= 1 || y1 <= -1 || y0 >= y1) {
        return 0.0;
    }
    cuts[count++] = left;
    cuts[count++] = right;
    if (left < 0 && right > 0) {
        cuts[count++] = 0.0;
    }

    /* Точки пересечения окружности с нижней и верхней сторонами ячейки. */
    for (int edge = 0; edge < 2; ++edge) {
        double y = y0;
        if (edge == 1) {
            y = y1;
        }
        if (fabs(y) < 1) {
            double root = sqrt(1.0 - y*y);
            if (-root > left && -root < right) {
                cuts[count++] = -root;
            }
            if (root > left && root < right) {
                cuts[count++] = root;
            }
        }
    }

    /* Всего не более 7 точек: 2 края, 0 и до 4 пересечений. */
    for (int i = 0; i < count - 1 && i < MAX_CUTS - 1; ++i) {
        for (int j = i + 1; j < count && j < MAX_CUTS; ++j) {
            if (cuts[j] < cuts[i]) {
                double temp = cuts[i];
                cuts[i] = cuts[j];
                cuts[j] = temp;
            }
        }
    }

    /* Площадь каждой полосы считаем по формуле трапеции. */
    for (int i = 1; i < count && i < MAX_CUTS; ++i) {
        double a = cuts[i-1];
        double b = cuts[i];
        double height_a = circle_height(a, y0, y1);
        double height_b = circle_height(b, y0, y1);
        area += (b-a) * (height_a+height_b) / 2.0;
    }
    return fmax(0.0, fmin(area, (x1-x0)*(y1-y0)));
}

static int inside(double x, double y)
{
    /* Точки подаются из квадрата [-2,2]^2. Проверяем только вырез.
     * Малый допуск нужен для точек на окружности при округлении. */
    return x*x + (y-2)*(y-2) >= 1.0 - 32*DBL_EPSILON;
}

static void build_problem(Problem *p, const Options *o)
{
    p->nx = o->nx;
    p->ny = o->ny;
    p->sx = p->nx-1;
    p->sy = p->ny-1;
    p->n = (size_t)p->sx * (size_t)p->sy;
    p->hx = 4.0/p->nx;
    p->hy = 4.0/p->ny;
    p->ax = 1.0/(p->hx*p->hx);
    p->ay = 1.0/(p->hy*p->hy);
    double h = fmax(p->hx, p->hy);
    p->epsilon = h*h;
    p->q = create_vector(p->n);
    p->fraction = create_vector(p->n);
    p->rhs = create_vector(p->n);
    { double profile_loop_start=profile_begin();
#ifdef _OPENMP
    #pragma omp parallel for collapse(2) schedule(static)
#endif
    for (int i = 1; i < p->nx; ++i) {
        for (int j = 1; j < p->ny; ++j) {
            double x = -2+i*p->hx;
            double y = -2+j*p->hy;
            size_t k = (size_t)(i-1)*p->sy+(j-1);
            double area = circle_area(x-p->hx/2, x+p->hx/2,
                                      y-2-p->hy/2, y-2+p->hy/2);
            double fraction_out = fmax(0, fmin(1, area/(p->hx*p->hy)));
            double g = sin(x+y);
            p->fraction[k] = 1-fraction_out;
            p->q[k] = fraction_out/(p->epsilon*p->epsilon);
            /* Обычный пятиточечный лапласиан функции g = sin(x+y). */
            double laplace_g = p->ax * (sin(x+p->hx+y) - 2*g + sin(x-p->hx+y))
                             + p->ay * (sin(x+y+p->hy) - 2*g + sin(x+y-p->hy));
            double f = p->fraction[k];
            if (o->manufactured) {
                f = 2*g;  
            }
            /* Для поправки w = v-g получаем A*w = F + Delta_h*g. */
            p->rhs[k] = f + laplace_g;
        }
    }
    profile_end("build_problem.loop1",profile_loop_start);
    }
}

static void apply(const Problem *p, const double *x, double *y)
{
    { double profile_loop_start=profile_begin();
#ifdef _OPENMP
    #pragma omp parallel for collapse(2) schedule(static)
#endif
    for (int i = 0; i < p->sx; ++i) {
        for (int j = 0; j < p->sy; ++j) {
            size_t k = (size_t)i*p->sy+j;
            double value = (2*p->ax+2*p->ay+p->q[k])*x[k];
            if (i) value -= p->ax*x[k-p->sy];
            if (i+1 < p->sx) value -= p->ax*x[k+p->sy];
            if (j) value -= p->ay*x[k-1];
            if (j+1 < p->sy) value -= p->ay*x[k+1];
            y[k] = value;
        }
    }
    profile_end("apply.loop1",profile_loop_start);
    }
}

static double dot(const double *x, const double *y, size_t n)
{
    /* Множитель hx*hy в формулах alpha и beta сокращается. */
    double sum = 0;
    { double profile_loop_start=profile_begin();
#ifdef _OPENMP
    #pragma omp parallel for reduction(+:sum) schedule(static)
#endif
    for (size_t k = 0; k < n; ++k)
        sum += x[k]*y[k];
    profile_end("dot.loop1",profile_loop_start);
    }
    return sum;
}

static int solve(const Problem *p, const Options *o, double *w,
                 int *iterations, double *step_norm, double *relative_residual)
{
    double bnorm = sqrt(dot(p->rhs, p->rhs, p->n));
    *iterations = 0;
    *step_norm = 0.0;
    *relative_residual = 0.0;
    if (bnorm == 0.0) {
        return 1;  /* При нулевой правой части w = 0 уже является решением. */
    }

    double *r = create_vector(p->n);
    double *z = create_vector(p->n);
    double *direction = create_vector(p->n);
    double *Ad = create_vector(p->n);
    double *diagonal = create_vector(p->n);
    int converged = 0;

    /* Начальное приближение w = 0. Поэтому r = rhs - A*w = rhs.
     * Диагональное предобуславливание: z[k] = r[k] / A[k][k]. */
    { double profile_loop_start=profile_begin();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (size_t k = 0; k < p->n; ++k) {
        diagonal[k] = 2*p->ax + 2*p->ay + p->q[k];
        r[k] = p->rhs[k];
        z[k] = r[k] / diagonal[k];
        direction[k] = z[k];
    }
    profile_end("solve.loop1",profile_loop_start);
    }
    double rz = dot(r, z, p->n);

    for (int it = 0; it < o->maxiter; ++it) {
        apply(p, direction, Ad);
        double Ad_dot_d = dot(Ad, direction, p->n);
        if (Ad_dot_d <= 0 || !isfinite(Ad_dot_d) || rz <= 0 || !isfinite(rz)) {
            break;  
        }
        double alpha = rz / Ad_dot_d;
        double step_squared = 0.0;

       
    { double profile_loop_start=profile_begin();
#ifdef _OPENMP
        #pragma omp parallel for reduction(+:step_squared) schedule(static)
#endif
        for (size_t k = 0; k < p->n; ++k) {
            double step = alpha * direction[k];
            w[k] += step;
            r[k] -= alpha * Ad[k];
            z[k] = r[k] / diagonal[k];
            step_squared += step*step;
        }
    profile_end("solve.loop2",profile_loop_start);
    }
        *iterations = it+1;
        *step_norm = sqrt(p->hx * p->hy * step_squared);
        if (*step_norm < o->tol) {
            converged = 1;
            break;
        }

        double next_rz = dot(r, z, p->n);
        double beta = next_rz / rz;
    { double profile_loop_start=profile_begin();
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (size_t k = 0; k < p->n; ++k) {
            direction[k] = z[k] + beta * direction[k];
        }
    profile_end("solve.loop3",profile_loop_start);
    }
        rz = next_rz;
    }

    /* Невязка выводится только для справки и не влияет на остановку. */
    apply(p, w, Ad);
    { double profile_loop_start=profile_begin();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (size_t k = 0; k < p->n; ++k) {
        r[k] = p->rhs[k] - Ad[k];
    }
    profile_end("solve.loop4",profile_loop_start);
    }
    *relative_residual = sqrt(dot(r, r, p->n))/bnorm;
    free(r);
    free(z);
    free(direction);
    free(Ad);
    free(diagonal);
    return converged;
}

static void usage(const char *program)
{
    printf("Usage: %s [--nx N] [--ny M] [--tol T]\n"
           "       [--maxiter K] [--threads P] [--output solution.csv] [--profile] [--benchmark-iterations K] [--manufactured]\n"
           "N,M are the numbers of mesh intervals in [-2,2]. Defaults: 80,80.\n"
           "Default problem: -Delta u=1, u=sin(x+y), variant 19.\n"
           "--manufactured changes forcing for verification of u=sin(x+y).\n", program);
}

static int parse_int(const char *s, int lower, int upper)
{
    char *end;
    errno = 0;
    long value = strtol(s, &end, 10);
    if (errno || end == s || *end != '\0' || value < lower || value > upper) {
        return -1;
    }
    return (int)value;
}

static double parse_positive(const char *s)
{
    char *end;
    errno = 0;
    double value = strtod(s, &end);
    if (errno || end == s || *end != '\0' || !isfinite(value) || value <= 0) {
        return -1;
    }
    return value;
}

int main(int argc, char **argv)
{
    double program_start=profile_now();
    /* По умолчанию решаем исходную задачу на сетке 80 x 80. */
    Options o = {0};
    o.nx = 80;
    o.ny = 80;
    o.tol = 1e-11;
    o.threads = 1;
#ifdef _OPENMP
    o.threads = 4;
#endif
    for (int arg = 1; arg < argc; ++arg) {
        const char *key = argv[arg];
        if (strcmp(key,"--profile")==0) { profile_enabled=1; continue; }
        if (strcmp(key, "--help") == 0) {
            usage(argv[0]);
            return 0;
        }
        if (strcmp(key, "--manufactured") == 0) {
            o.manufactured = 1;
            continue;
        }
        if (arg+1 == argc) {
            fprintf(stderr, "Missing value for %s\n", key);
            return 2;
        }
        arg++;
        const char *value = argv[arg];
        if (strcmp(key,"--benchmark-iterations")==0) {
            benchmark_iterations=parse_int(value,1,INT_MAX);
            if (benchmark_iterations<1) return 2;
        } else if (strcmp(key, "--nx") == 0) {
            o.nx = parse_int(value, 4, 32768);
        } else if (strcmp(key, "--ny") == 0) {
            o.ny = parse_int(value, 4, 32768);
        } else if (strcmp(key, "--maxiter") == 0) {
            o.maxiter = parse_int(value, 1, INT_MAX);
        } else if (strcmp(key, "--tol") == 0) {
            o.tol = parse_positive(value);
        } else if (strcmp(key, "--threads") == 0) {
            o.threads = parse_int(value, 1, 1024);
        } else if (strcmp(key, "--output") == 0) {
            o.output = value;
        } else {
            fprintf(stderr, "Unknown option %s\n", key);
            return 2;
        }
    }
    if (o.nx < 4 || o.ny < 4 || o.maxiter < 0 || o.tol <= 0 || o.threads < 1) {
        fprintf(stderr, "Invalid argument value\n");
        return 2;
    }
    int actual_threads = 1;
    int openmp = 0;
#ifdef _OPENMP
    openmp = 1;
    omp_set_dynamic(0);
    omp_set_num_threads(o.threads);
    #pragma omp parallel
    {
        #pragma omp single
        actual_threads = omp_get_num_threads();
    }
#else
    if (o.threads != 1) {
        fprintf(stderr, "Use poisson_omp for multiple threads\n");
        return 2;
    }
#endif
    Problem p;
    build_problem(&p, &o);
    /* По заданию число итераций не должно превышать число неизвестных. */
    if (o.maxiter == 0 || (size_t)o.maxiter > p.n) {
        o.maxiter = (int)p.n;
    }
    if (benchmark_iterations>0 && benchmark_iterations<o.maxiter) o.maxiter=benchmark_iterations;
    double *w = create_vector(p.n);
    double step;
    double relative_residual;
    int iterations;
    profile_add("initialization",profile_now()-program_start);
    double wall_start = wall_time();
    clock_t start = clock();
    double solver_start=profile_now();
    int converged = solve(&p, &o, w, &iterations, &step, &relative_residual);
    profile_add("solve",profile_now()-solver_start);
    double seconds = (double)(clock()-start)/CLOCKS_PER_SEC;
    double wall_seconds = wall_time()-wall_start;
    double output_start=profile_now();
    FILE *out = NULL;
    if (o.output != NULL) {
        out = fopen(o.output, "w");
        if (out == NULL) {
            perror(o.output);
            free(p.q);
            free(p.fraction);
            free(p.rhs);
            free(w);
            return 1;
        }
        fprintf(out, "x,y,u,inside,inside_fraction\n");
    }
    double max_error = 0;
    double norm2 = 0;
    for (int i = 0; i <= p.nx; ++i) {
        double x = -2+i*p.hx;
        for (int j = 0; j <= p.ny; ++j) {
            double y = -2+j*p.hy;
            double correction = 0;
            double fraction = inside(x, y);
            if (i > 0 && i < p.nx && j > 0 && j < p.ny) {
                size_t k = (size_t)(i-1)*p.sy+j-1;
                correction = w[k];
                fraction = p.fraction[k];
            }
            if (o.manufactured && inside(x, y)) {
                max_error = fmax(max_error, fabs(correction));
                norm2 += correction*correction;
            }
            if (out != NULL) {
                double solution = sin(x+y) + correction;
                fprintf(out, "%.17g,%.17g,%.17g,%d,%.17g\n",
                        x, y, solution, inside(x, y), fraction);
            }
        }
    }
    int output_error = 0;
    if (out != NULL && fclose(out) != 0) {
        perror("closing output CSV");
        output_error = 1;
    }
    profile_add("output",profile_now()-output_start);
    printf("{\"nx\":%d,\"ny\":%d,\"unknowns\":%zu,\"epsilon\":%.17g,"
           "\"iterations\":%d,\"step_norm\":%.17g,\"relative_residual\":%.17g,"
           "\"cpu_seconds\":%.9g,\"wall_seconds\":%.9g,\"threads\":%d,\"openmp\":%s,"
           "\"converged\":%s,\"manufactured\":%s,"
           "\"manufactured_max_error\":",
           p.nx, p.ny, p.n, p.epsilon, iterations, step, relative_residual, seconds,
           wall_seconds, actual_threads, openmp ? "true" : "false",
           converged ? "true" : "false", o.manufactured ? "true" : "false");
    if (o.manufactured) {
        printf("%.17g,\"manufactured_l2_error\":%.17g",
               max_error, sqrt(p.hx*p.hy*norm2));
    } else {
        fputs("null,\"manufactured_l2_error\":null", stdout);
    }
    puts("}");
    double finalization_start=profile_now();
    free(p.q);
    free(p.fraction);
    free(p.rhs);
    free(w);
    profile_add("finalization",profile_now()-finalization_start);
    profile_add("program_total",profile_now()-program_start);
    profile_report();
    if ((converged || (benchmark_iterations>0 && iterations==o.maxiter)) && !output_error) {
        return 0;
    }
    return 1;
}
