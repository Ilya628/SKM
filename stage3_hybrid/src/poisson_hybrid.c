/* Задача 1, вариант 19. MPI + OpenMP, двумерные прямоугольные блоки.
 * Сборка: mpicc -std=c11 -O3 -fopenmp poisson_hybrid.c -o poisson_hybrid -lm
 * Все функции решателя находятся в этом файле.
 */
#include <mpi.h>
#include <omp.h>
#ifndef _OPENMP
#error Build this file with OpenMP enabled (-fopenmp for GCC)
#endif
#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>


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
    int nx, ny, maxiter, threads;
    double tol;
    const char *output;
} Options;

typedef struct {
    MPI_Comm comm;
    MPI_Datatype column;
    int rank, processes, px, py;
    int left, right, bottom, top;
    int first_x, first_y, lx, ly, stride;
    size_t size;
    double hx, hy, ax, ay, epsilon;
    double *q, *fraction, *rhs;
} Problem;

static double *vector(size_t n)
{
    double *x = calloc(n, sizeof(double));
    if (x == NULL) {
        fprintf(stderr, "Not enough memory\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
        exit(1);
    }
    return x;
}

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


/* Блоки делят интервалы. Их геометрические границы имеют общие узлы. */
static void axis_range(int n, int parts, int coord, int *first, int *last)
{
    int base = n/parts, rest = n%parts;
    int before = coord < rest ? coord : rest;
    *first = coord*base + before;
    *last = *first + base + (coord < rest);
}

static int choose_grid(int nx, int ny, int processes, int dims[2])
{
    double best = DBL_MAX, best_boundary = DBL_MAX;
    int found = 0;
    for (int px=1; px<=processes && px<=nx; ++px) {
        if (processes%px != 0) continue;
        int py = processes/px;
        if (py > ny) continue;
        /* Самый первый блок тоже должен иметь внутренние неизвестные. */
        if (nx/px+(nx%px!=0) < 2 || ny/py+(ny%py!=0) < 2) continue;
        int min_x=nx/px+1, max_x=min_x+(nx%px!=0);
        int min_y=ny/py+1, max_y=min_y+(ny%py!=0);
        double a=(double)max_x/min_y, b=(double)max_y/min_x;
        if (a>2 || b>2) continue;
        double score=fmax(a,b);
        double boundary=(double)(px-1)*ny+(double)(py-1)*nx;
        if (score<best || (score==best && boundary<best_boundary)) {
            dims[0]=px; dims[1]=py;
            best=score; best_boundary=boundary; found=1;
        }
    }
    return found;
}

static void build_problem(Problem *p, const Options *o, const int dims[2])
{
    double mpi_start;
    int periods[2]={0,0}, coordinates[2];
    mpi_start=profile_begin();
    MPI_Cart_create(MPI_COMM_WORLD,2,dims,periods,0,&p->comm);
    profile_end("mpi.cart_create",mpi_start);
    
    MPI_Comm_rank(p->comm,&p->rank);
    MPI_Comm_size(p->comm,&p->processes);
    mpi_start=profile_begin();
    MPI_Cart_coords(p->comm,p->rank,2,coordinates);
    profile_end("mpi.cart_coords",mpi_start);
    mpi_start=profile_begin();
    MPI_Cart_shift(p->comm,0,1,&p->left,&p->right);
    profile_end("mpi.cart_shift",mpi_start);
    mpi_start=profile_begin();
    MPI_Cart_shift(p->comm,1,1,&p->bottom,&p->top);
    profile_end("mpi.cart_shift",mpi_start);
    
    p->px=dims[0]; p->py=dims[1];
    int x0,x1,y0,y1;
    axis_range(o->nx,p->px,coordinates[0],&x0,&x1);
    axis_range(o->ny,p->py,coordinates[1],&y0,&y1);
    /* Каждый внутренний узел имеет одного владельца.
     * Узлы верхней границы блока принадлежат следующему блоку.
     * Граница внешнего квадрата не является неизвестной. */
    p->first_x=x0==0 ? 1 : x0;
    p->first_y=y0==0 ? 1 : y0;
    p->lx=x1-p->first_x;
    p->ly=y1-p->first_y;
    p->stride=p->ly+2;
    p->size=(size_t)(p->lx+2)*p->stride;
    p->hx=4.0/o->nx; p->hy=4.0/o->ny;
    p->ax=1/(p->hx*p->hx); p->ay=1/(p->hy*p->hy);
    double h=fmax(p->hx,p->hy);
    p->epsilon=h*h;
    p->q=vector(p->size); p->fraction=vector(p->size); p->rhs=vector(p->size);
    /* Вдоль j значения последовательны; вдоль i нужен векторный тип. */
    mpi_start=profile_begin();
    MPI_Type_vector(p->lx,1,p->stride,MPI_DOUBLE,&p->column);
    profile_end("mpi.type_vector",mpi_start);
    mpi_start=profile_begin();
    MPI_Type_commit(&p->column);
    profile_end("mpi.type_commit",mpi_start);
    
    { double profile_loop_start=profile_begin();
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=1; i<=p->lx; ++i)
        for (int j=1; j<=p->ly; ++j) {
            double x=-2+(p->first_x+i-1)*p->hx;
            double y=-2+(p->first_y+j-1)*p->hy;
            size_t k=(size_t)i*p->stride+j;
            double area=circle_area(x-p->hx/2,x+p->hx/2,
                                    y-2-p->hy/2,y-2+p->hy/2);
            double outside=fmax(0,fmin(1,area/(p->hx*p->hy)));
            double g=sin(x+y);
            p->fraction[k]=1-outside;
            p->q[k]=outside/(p->epsilon*p->epsilon);
            double laplace_g=p->ax*(sin(x+p->hx+y)-2*g+sin(x-p->hx+y))
                            +p->ay*(sin(x+y+p->hy)-2*g+sin(x+y-p->hy));
            double f=p->fraction[k];
            p->rhs[k]=f+laplace_g;
        }
    profile_end("build_problem.loop1",profile_loop_start);
    }
}

/* Обмениваемся только краевыми строками/столбцами, не всей сеткой.
 * Индексы 0 и lx+1/ly+1 хранят полученные копии соседних узлов.
 * Для MPI_PROC_NULL внешний слой остаётся нулевым: w=0 на границе. */
static void exchange(const Problem *p, double *x)
{
    double mpi_start;
    int s=p->stride;
    mpi_start=profile_begin();
    MPI_Sendrecv(x+s+1,p->ly,MPI_DOUBLE,p->left,10,
                 x+(size_t)(p->lx+1)*s+1,p->ly,MPI_DOUBLE,p->right,10,
                 p->comm,MPI_STATUS_IGNORE);
    profile_end("mpi.sendrecv",mpi_start);
    mpi_start=profile_begin();
    MPI_Sendrecv(x+(size_t)p->lx*s+1,p->ly,MPI_DOUBLE,p->right,11,
                 x+1,p->ly,MPI_DOUBLE,p->left,11,p->comm,MPI_STATUS_IGNORE);
    profile_end("mpi.sendrecv",mpi_start);
    mpi_start=profile_begin();
    MPI_Sendrecv(x+s+1,1,p->column,p->bottom,12,
                 x+s+p->ly+1,1,p->column,p->top,12,p->comm,MPI_STATUS_IGNORE);
    profile_end("mpi.sendrecv",mpi_start);
    mpi_start=profile_begin();
    MPI_Sendrecv(x+s+p->ly,1,p->column,p->top,13,
                 x+s,1,p->column,p->bottom,13,p->comm,MPI_STATUS_IGNORE);
    profile_end("mpi.sendrecv",mpi_start);
    
}

static void apply(const Problem *p, double *x, double *y)
{
    exchange(p,x);
    { double profile_loop_start=profile_begin();
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=1; i<=p->lx; ++i)
        for (int j=1; j<=p->ly; ++j) {
            size_t k=(size_t)i*p->stride+j;
            y[k]=(2*p->ax+2*p->ay+p->q[k])*x[k]
                -p->ax*(x[k-p->stride]+x[k+p->stride])
                -p->ay*(x[k-1]+x[k+1]);
        }
    profile_end("apply.loop1",profile_loop_start);
    }
}

/* В сумму входят только собственные узлы, без копий из halo. */
static double dot(const Problem *p, const double *x, const double *y)
{
    double mpi_start;
    double local=0, total;
    { double profile_loop_start=profile_begin();
    #pragma omp parallel for collapse(2) reduction(+:local) schedule(static)
    for (int i=1; i<=p->lx; ++i)
        for (int j=1; j<=p->ly; ++j) {
            size_t k=(size_t)i*p->stride+j;
            local+=x[k]*y[k];
        }
    profile_end("dot.loop1",profile_loop_start);
    }
    mpi_start=profile_begin();
    MPI_Allreduce(&local,&total,1,MPI_DOUBLE,MPI_SUM,p->comm);
    profile_end("mpi.allreduce",mpi_start);
    
    return total;
}

static int solve(const Problem *p, const Options *o, double *w,
                 int *iterations, double *step_norm, double *relative_residual)
{
    double mpi_start;
    *iterations=0; *step_norm=0; *relative_residual=0;
    double bnorm=sqrt(dot(p,p->rhs,p->rhs));
    if (bnorm==0) return 1;
    double *r=vector(p->size), *z=vector(p->size);
    double *direction=vector(p->size), *Ad=vector(p->size);
    double *diagonal=vector(p->size);
    { double profile_loop_start=profile_begin();
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=1; i<=p->lx; ++i)
        for (int j=1; j<=p->ly; ++j) {
            size_t k=(size_t)i*p->stride+j;
            diagonal[k]=2*p->ax+2*p->ay+p->q[k];
            r[k]=p->rhs[k]; z[k]=r[k]/diagonal[k]; direction[k]=z[k];
        }
    profile_end("solve.loop1",profile_loop_start);
    }
    double rz=dot(p,r,z);
    int converged=0;
    for (int it=0; it<o->maxiter; ++it) {
        apply(p,direction,Ad);
        double curvature=dot(p,Ad,direction);
        if (curvature<=0 || !isfinite(curvature) || rz<=0 || !isfinite(rz)) break;
        double alpha=rz/curvature;
        double local_step=0, total_step;
    { double profile_loop_start=profile_begin();
        #pragma omp parallel for collapse(2) reduction(+:local_step) schedule(static)
        for (int i=1; i<=p->lx; ++i)
            for (int j=1; j<=p->ly; ++j) {
                size_t k=(size_t)i*p->stride+j;
                double step=alpha*direction[k];
                w[k]+=step; r[k]-=alpha*Ad[k]; z[k]=r[k]/diagonal[k];
                local_step+=step*step;
            }
    profile_end("solve.loop2",profile_loop_start);
    }
        mpi_start=profile_begin();
        MPI_Allreduce(&local_step,&total_step,1,MPI_DOUBLE,MPI_SUM,p->comm);
        profile_end("mpi.allreduce",mpi_start);
        
        *iterations=it+1;
        *step_norm=sqrt(p->hx*p->hy*total_step);
        if (*step_norm<o->tol) { converged=1; break; }
        double next_rz=dot(p,r,z);
        double beta=next_rz/rz;
    { double profile_loop_start=profile_begin();
        #pragma omp parallel for collapse(2) schedule(static)
        for (int i=1; i<=p->lx; ++i)
            for (int j=1; j<=p->ly; ++j) {
                size_t k=(size_t)i*p->stride+j;
                direction[k]=z[k]+beta*direction[k];
            }
    profile_end("solve.loop3",profile_loop_start);
    }
        rz=next_rz;
    }
    /* Только справочное значение; критерий остановки один. */
    apply(p,w,Ad);
    { double profile_loop_start=profile_begin();
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=1; i<=p->lx; ++i)
        for (int j=1; j<=p->ly; ++j) {
            size_t k=(size_t)i*p->stride+j;
            r[k]=p->rhs[k]-Ad[k];
        }
    profile_end("solve.loop4",profile_loop_start);
    }
    *relative_residual=sqrt(dot(p,r,r))/bnorm;
    free(r); free(z); free(direction); free(Ad); free(diagonal);
    return converged;
}

/* Каждый процесс упаковывает только собственную часть решения.
 * Полный массив создаётся только на процессе 0 и только для CSV. */
static int save_solution(const Problem *p, const Options *o, const double *w)
{
    double mpi_start;
    int count=p->lx*p->ly;
    double *packed=vector((size_t)count);
    { double profile_loop_start=profile_begin();
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=1; i<=p->lx; ++i)
        for (int j=1; j<=p->ly; ++j)
            packed[(size_t)(i-1)*p->ly+j-1]=w[(size_t)i*p->stride+j];
    profile_end("save_solution.loop1",profile_loop_start);
    }
    int info[4]={p->first_x,p->first_y,p->lx,p->ly};
    int *blocks=NULL, *counts=NULL, *offsets=NULL;
    double *received=NULL, *global=NULL;
    if (p->rank==0) {
        blocks=calloc((size_t)p->processes*4,sizeof(int));
        counts=calloc((size_t)p->processes,sizeof(int));
        offsets=calloc((size_t)p->processes,sizeof(int));
        if (!blocks || !counts || !offsets) MPI_Abort(p->comm,1);
        received=vector((size_t)(o->nx-1)*(o->ny-1));
        global=vector((size_t)(o->nx-1)*(o->ny-1));
    }
    mpi_start=profile_begin();
    MPI_Gather(info,4,MPI_INT,blocks,4,MPI_INT,0,p->comm);
    profile_end("mpi.gather",mpi_start);
    
    if (p->rank==0) {
        int offset=0;
    { double profile_loop_start=profile_begin();
        for (int r=0; r<p->processes; ++r) {
            counts[r]=blocks[4*r+2]*blocks[4*r+3];
            offsets[r]=offset; offset+=counts[r];
        }
    profile_end("save_solution.loop2",profile_loop_start);
    }
        if (offset!=(o->nx-1)*(o->ny-1)) MPI_Abort(p->comm,1);
    }
    mpi_start=profile_begin();
    MPI_Gatherv(packed,count,MPI_DOUBLE,received,counts,offsets,MPI_DOUBLE,0,p->comm);
    profile_end("mpi.gatherv",mpi_start);
    
    free(packed);
    int failed=0;
    if (p->rank==0) {
    { double profile_loop_start=profile_begin();
        for (int r=0; r<p->processes; ++r)
            for (int i=0; i<blocks[4*r+2]; ++i)
                for (int j=0; j<blocks[4*r+3]; ++j) {
                    int gi=blocks[4*r]+i, gj=blocks[4*r+1]+j;
                    global[(size_t)(gi-1)*(o->ny-1)+gj-1]=
                        received[offsets[r]+(size_t)i*blocks[4*r+3]+j];
                }
    profile_end("save_solution.loop3",profile_loop_start);
    }
        FILE *out=fopen(o->output,"w");
        if (!out) { perror(o->output); failed=1; }
        else {
            fprintf(out,"x,y,u,inside,inside_fraction\n");
    { double profile_loop_start=profile_begin();
            for (int i=0; i<=o->nx; ++i)
                for (int j=0; j<=o->ny; ++j) {
                    double x=-2+i*p->hx, y=-2+j*p->hy;
                    double correction=0, fraction=inside(x,y);
                    if (i>0 && i<o->nx && j>0 && j<o->ny) {
                        correction=global[(size_t)(i-1)*(o->ny-1)+j-1];
                        double area=circle_area(x-p->hx/2,x+p->hx/2,
                                                y-2-p->hy/2,y-2+p->hy/2);
                        fraction=1-fmax(0,fmin(1,area/(p->hx*p->hy)));
                    }
                    fprintf(out,"%.17g,%.17g,%.17g,%d,%.17g\n",
                            x,y,sin(x+y)+correction,inside(x,y),fraction);
                }
    profile_end("save_solution.loop4",profile_loop_start);
    }
            if (fclose(out)!=0) { perror("closing CSV"); failed=1; }
        }
    }
    free(blocks); free(counts); free(offsets); free(received); free(global);
    mpi_start=profile_begin();
    MPI_Bcast(&failed,1,MPI_INT,0,p->comm);
    profile_end("mpi.bcast",mpi_start);
    
    return !failed;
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


static int parse_options(int argc, char **argv, Options *o)
{
    o->nx=80; o->ny=80; o->tol=1e-11; o->threads=4;
    for (int arg=1; arg<argc; ++arg) {
        const char *key=argv[arg];
        if (strcmp(key,"--profile")==0) { profile_enabled=1; continue; }
        if (strcmp(key,"--help")==0) return 0;
        if (++arg==argc) return -1;
        const char *value=argv[arg];
        if (strcmp(key,"--benchmark-iterations")==0) { benchmark_iterations=parse_int(value,1,INT_MAX); if (benchmark_iterations<1) return -1; }
        else if (strcmp(key,"--nx")==0) o->nx=parse_int(value,4,32768);
        else if (strcmp(key,"--ny")==0) o->ny=parse_int(value,4,32768);
        else if (strcmp(key,"--tol")==0) o->tol=parse_positive(value);
        else if (strcmp(key,"--maxiter")==0) o->maxiter=parse_int(value,1,INT_MAX);
        else if (strcmp(key,"--threads")==0) o->threads=parse_int(value,1,1024);
        else if (strcmp(key,"--output")==0) o->output=value;
        else return -1;
    }
    if (o->nx<4 || o->ny<4 || o->tol<=0 || o->maxiter<0 || o->threads<1) return -1;
    return 1;
}

int main(int argc, char **argv)
{
    double mpi_start;
    double program_start=profile_now();
    for (int arg=1;arg<argc;++arg)
        if (!strcmp(argv[arg],"--profile")) profile_enabled=1;
    int provided;
    mpi_start=profile_begin();
    MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
    profile_end("mpi.init_thread",mpi_start);
    
    int rank, processes;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank); profile_rank=rank;
    MPI_Comm_size(MPI_COMM_WORLD,&processes);
    if (provided<MPI_THREAD_FUNNELED) {
        if (rank==0) fprintf(stderr,"MPI_THREAD_FUNNELED is not supported\n");
        mpi_start=profile_begin();
        MPI_Finalize();
        profile_end("mpi.finalize",mpi_start);
         return 2;
    }
    Options o={0};
    int parsed=parse_options(argc,argv,&o);
    if (parsed<=0) {
        if (rank==0) fprintf(parsed==0 ? stdout : stderr,
            "Usage: poisson_hybrid [--nx N] [--ny M] [--tol T] [--maxiter K]\n"
            "                   [--threads T] [--output solution.csv] [--profile] [--benchmark-iterations K]\n");
        mpi_start=profile_begin();
        MPI_Finalize();
        profile_end("mpi.finalize",mpi_start);
         return parsed==0 ? 0 : 2;
    }
    omp_set_dynamic(0);
    omp_set_num_threads(o.threads);
    int actual_threads=1;
    #pragma omp parallel
    {
        #pragma omp single
        actual_threads=omp_get_num_threads();
    }
    int minimum_threads, maximum_threads;
    mpi_start=profile_begin();
    MPI_Allreduce(&actual_threads,&minimum_threads,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
    profile_end("mpi.allreduce",mpi_start);
    mpi_start=profile_begin();
    MPI_Allreduce(&actual_threads,&maximum_threads,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    profile_end("mpi.allreduce",mpi_start);
    
    if (minimum_threads!=o.threads || maximum_threads!=o.threads) {
        if (rank==0) fprintf(stderr,"Cannot create requested number of threads on every process\n");
        mpi_start=profile_begin();
        MPI_Finalize();
        profile_end("mpi.finalize",mpi_start);
         return 2;
    }
    int dims[2];
    if (!choose_grid(o.nx,o.ny,processes,dims)) {
        if (rank==0) fprintf(stderr,"No rectangular split meets the aspect-ratio limits\n");
        mpi_start=profile_begin();
        MPI_Finalize();
        profile_end("mpi.finalize",mpi_start);
         return 2;
    }
    Problem p;
    build_problem(&p,&o,dims);
    int unknowns=(o.nx-1)*(o.ny-1);
    if (o.maxiter==0 || o.maxiter>unknowns) o.maxiter=unknowns;
    if (benchmark_iterations>0 && benchmark_iterations<o.maxiter) o.maxiter=benchmark_iterations;
    double *w=vector(p.size), step, residual;
    int iterations;
    profile_add("initialization",profile_now()-program_start);
    mpi_start=profile_begin();
    MPI_Barrier(p.comm);
    profile_end("mpi.barrier",mpi_start);
    
    double start=MPI_Wtime();
    double solver_start=profile_now();
    int converged=solve(&p,&o,w,&iterations,&step,&residual);
    profile_add("solve",profile_now()-solver_start);
    double local_time=MPI_Wtime()-start, seconds;
    mpi_start=profile_begin();
    MPI_Reduce(&local_time,&seconds,1,MPI_DOUBLE,MPI_MAX,0,p.comm);
    profile_end("mpi.reduce",mpi_start);
    
    double output_start=profile_now();
    int output_ok=1;
    if (o.output) output_ok=save_solution(&p,&o,w);
    profile_add("output",profile_now()-output_start);
    if (rank==0) {
        printf("{\"nx\":%d,\"ny\":%d,\"unknowns\":%d,\"processes\":%d,"
               "\"threads\":%d,\"px\":%d,\"py\":%d,\"epsilon\":%.17g,\"iterations\":%d,"
               "\"step_norm\":%.17g,\"relative_residual\":%.17g,\"wall_seconds\":%.9g,"
               "\"converged\":%s}\n",
               o.nx,o.ny,unknowns,processes,actual_threads,p.px,p.py,p.epsilon,iterations,
               step,residual,seconds,converged ? "true" : "false");
    }
    double finalization_start=profile_now();
    free(w); free(p.q); free(p.fraction); free(p.rhs);
    mpi_start=profile_begin();
    MPI_Type_free(&p.column);
    profile_end("mpi.type_free",mpi_start);
    mpi_start=profile_begin();
    MPI_Comm_free(&p.comm);
    profile_end("mpi.comm_free",mpi_start);
    mpi_start=profile_begin();
    MPI_Finalize();
    profile_end("mpi.finalize",mpi_start);
    
    profile_add("finalization",profile_now()-finalization_start);
    profile_add("program_total",profile_now()-program_start);
    profile_report();
    return (converged || (benchmark_iterations>0 && iterations==o.maxiter)) && output_ok ? 0 : 1;
}
