/* Этап 4. Задача 1, вариант 19. MPI + CUDA, один процесс на GPU.
 * Все вычисления FP64; cuBLAS/CUB/Thrust не используются.
 * Сборка: nvcc -std=c++11 -O3 -ccbin mpicxx poisson_cuda.cu -o poisson_cuda
 */
#include <mpi.h>
#include <cuda_runtime.h>
#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define THREADS 256
#define WARPS (THREADS/32)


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
    int nx, ny, maxiter, memory_info;
    double tol;
    const char *output;
} Options;

typedef struct {
    MPI_Comm comm;
    int rank, processes, px, py;
    int left, right, bottom, top;
    int first_x, first_y, lx, ly, stride;
    size_t size;
    double hx, hy, ax, ay, epsilon;
} Problem;

typedef struct {
    double *w, *r, *z, *direction, *Ad, *q, *rhs;
    double *partial_a, *partial_b;
    double *send_device, *recv_device, *send_host, *recv_host;
    int blocks, edges, device;
    size_t bytes;
} Gpu;

static void cuda_check(cudaError_t error, const char *call, int line)
{
    if (error!=cudaSuccess) {
        fprintf(stderr,"CUDA error at line %d, %s: %s\n",line,call,cudaGetErrorString(error));
        MPI_Abort(MPI_COMM_WORLD,1);
        exit(1);
    }
}
#define CUDA(call) cuda_check((call),#call,__LINE__)


static cudaEvent_t profile_event_start,profile_event_stop;
#define GPU_RUN(name, ...) do { \
    if (profile_enabled) CUDA(cudaEventRecord(profile_event_start,0)); \
    __VA_ARGS__; \
    CUDA(cudaGetLastError()); \
    if (profile_enabled) { \
        float elapsed_ms; \
        CUDA(cudaEventRecord(profile_event_stop,0)); \
        CUDA(cudaEventSynchronize(profile_event_stop)); \
        CUDA(cudaEventElapsedTime(&elapsed_ms,profile_event_start,profile_event_stop)); \
        profile_add(name,(double)elapsed_ms/1000); \
    } \
} while (0)
static cudaError_t profile_copy(void *dst,const void *src,size_t bytes,cudaMemcpyKind kind)
{
    double start=profile_begin();
    cudaError_t result=cudaMemcpy(dst,src,bytes,kind);
    profile_end(kind==cudaMemcpyHostToDevice ? "gpu.copy_h2d" : "gpu.copy_d2h",start);
    return result;
}
#define cudaMemcpy(...) profile_copy(__VA_ARGS__)

static double *vector(size_t n)
{
    double *x=(double *)calloc(n,sizeof(double));
    if (!x) { fprintf(stderr,"Not enough host memory\n"); MPI_Abort(MPI_COMM_WORLD,1); exit(1); }
    return x;
}

static __host__ __device__ double circle_height(double x, double y0, double y1)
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
static __host__ __device__ double circle_area(double x0, double x1, double y0, double y1)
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

static __host__ __device__ int inside(double x, double y)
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


/* У каждого узла один владелец; общие геометрические границы не
 * означают повторного учёта неизвестных в скалярных произведениях. */
static void build_problem(Problem *p, const Options *o, const int dims[2])
{
    double mpi_start;
    int periods[2]={0,0}, coordinates[2];
    mpi_start=profile_begin();
    MPI_Cart_create(MPI_COMM_WORLD,2,dims,periods,0,&p->comm);
    profile_end("mpi.cart_create",mpi_start);
    
    MPI_Comm_rank(p->comm,&p->rank); MPI_Comm_size(p->comm,&p->processes);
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
    p->first_x=x0==0 ? 1 : x0; p->first_y=y0==0 ? 1 : y0;
    p->lx=x1-p->first_x; p->ly=y1-p->first_y;
    p->stride=p->ly+2; p->size=(size_t)(p->lx+2)*p->stride;
    p->hx=4.0/o->nx; p->hy=4.0/o->ny;
    p->ax=1/(p->hx*p->hx); p->ay=1/(p->hy*p->hy);
    double h=fmax(p->hx,p->hy); p->epsilon=h*h;
}

static int select_device(void)
{
    double mpi_start;
    MPI_Comm local;
    mpi_start=profile_begin();
    MPI_Comm_split_type(MPI_COMM_WORLD,MPI_COMM_TYPE_SHARED,0,MPI_INFO_NULL,&local);
    profile_end("mpi.comm_split_type",mpi_start);
    
    int local_rank, local_size, devices;
    MPI_Comm_rank(local,&local_rank); MPI_Comm_size(local,&local_size);
    CUDA(cudaGetDeviceCount(&devices));
    if (devices<1 || (devices>1 && local_rank>=devices)) {
        fprintf(stderr,"Each MPI process needs a separate visible GPU\n");
        MPI_Abort(MPI_COMM_WORLD,2);
    }
    /* Планировщик может показывать каждому процессу только его GPU. */
    int device=devices==1 ? 0 : local_rank;
    CUDA(cudaSetDevice(device));
    char bus[64]={0};
    CUDA(cudaDeviceGetPCIBusId(bus,sizeof(bus),device));
    char *all=(char *)calloc((size_t)local_size,64);
    if (!all) MPI_Abort(MPI_COMM_WORLD,1);
    mpi_start=profile_begin();
    MPI_Allgather(bus,64,MPI_CHAR,all,64,MPI_CHAR,local);
    profile_end("mpi.allgather",mpi_start);
    
    for (int r=0; r<local_size; ++r)
        for (int t=r+1; t<local_size; ++t)
            if (strcmp(all+64*r,all+64*t)==0) {
                fprintf(stderr,"Two local processes selected the same physical GPU\n");
                MPI_Abort(MPI_COMM_WORLD,2);
            }
    free(all); mpi_start=profile_begin();
    MPI_Comm_free(&local);
    profile_end("mpi.comm_free",mpi_start);
    
    return device;
}

static double *device_vector(size_t n)
{
    double *x;
    CUDA(cudaMalloc((void **)&x,n*sizeof(double)));
    CUDA(cudaMemset(x,0,n*sizeof(double)));
    return x;
}

/* Warp shuffles work on cc 3.x. No shared-memory reduction or FP64 atomics. */
static __device__ double warp_down(double value,int offset)
{
#if CUDART_VERSION >= 9000
    return __shfl_down_sync(0xffffffffu,value,offset);
#else
    int lo=__shfl_down(__double2loint(value),offset);
    int hi=__shfl_down(__double2hiint(value),offset);
    return __hiloint2double(hi,lo);
#endif
}
static __device__ void finish_sum(double a,double b,double *out)
{
    for (int step=16;step>0;step/=2) {
        a+=warp_down(a,step); b+=warp_down(b,step);
    }
    if (threadIdx.x%32==0) {
        int warp=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
        out[2*warp]=a; out[2*warp+1]=b;
    }
}

static __global__ void coefficients_kernel(Problem p, double *q, double *rhs)
{
    size_t n=(size_t)p.lx*p.ly;
    for (size_t t=(size_t)blockIdx.x*blockDim.x+threadIdx.x; t<n; t+=(size_t)blockDim.x*gridDim.x) {
        int i=(int)(t/p.ly)+1, j=(int)(t%p.ly)+1;
        size_t k=(size_t)i*p.stride+j;
        double x=-2+(p.first_x+i-1)*p.hx, y=-2+(p.first_y+j-1)*p.hy;
        double area=circle_area(x-p.hx/2,x+p.hx/2,y-2-p.hy/2,y-2+p.hy/2);
        double outside=fmax(0,fmin(1,area/(p.hx*p.hy)));
        double g=sin(x+y);
        q[k]=outside/(p.epsilon*p.epsilon);
        rhs[k]=1-outside+p.ax*(sin(x+p.hx+y)-2*g+sin(x-p.hx+y))
                       +p.ay*(sin(x+y+p.hy)-2*g+sin(x+y-p.hy));
    }
}

static __global__ void initialize_kernel(Problem p, const double *q, const double *rhs,
                                         double *r, double *z, double *direction)
{
    size_t n=(size_t)p.lx*p.ly;
    for (size_t t=(size_t)blockIdx.x*blockDim.x+threadIdx.x; t<n; t+=(size_t)blockDim.x*gridDim.x) {
        size_t k=(t/p.ly+1)*p.stride+t%p.ly+1;
        r[k]=rhs[k]; z[k]=r[k]/(2*p.ax+2*p.ay+q[k]); direction[k]=z[k];
    }
}

static __global__ void apply_kernel(Problem p, const double *q, const double *x, double *y)
{
    size_t n=(size_t)p.lx*p.ly;
    for (size_t t=(size_t)blockIdx.x*blockDim.x+threadIdx.x; t<n; t+=(size_t)blockDim.x*gridDim.x) {
        size_t k=(t/p.ly+1)*p.stride+t%p.ly+1;
        y[k]=(2*p.ax+2*p.ay+q[k])*x[k]
             -p.ax*(x[k-p.stride]+x[k+p.stride])-p.ay*(x[k-1]+x[k+1]);
    }
}

/* Два произведения за один проход: при старте это (b,b) и (r,z). */
static __global__ void dot_kernel(Problem p, const double *x, const double *y,
                                  const double *v, const double *w, double *partial)
{
    double first=0,second=0;
    size_t n=(size_t)p.lx*p.ly;
    for (size_t t=(size_t)blockIdx.x*blockDim.x+threadIdx.x; t<n; t+=(size_t)blockDim.x*gridDim.x) {
        size_t k=(t/p.ly+1)*p.stride+t%p.ly+1;
        first+=x[k]*y[k];
        if (v!=NULL) second+=v[k]*w[k];
    }
    finish_sum(first,second,partial);
}

static __global__ void reduce_kernel(const double *input, int n, double *out)
{
    double first=0,second=0;
    for (int t=blockIdx.x*blockDim.x+threadIdx.x; t<n; t+=blockDim.x*gridDim.x) {
        first+=input[2*t]; second+=input[2*t+1];
    }
    finish_sum(first,second,out);
}

/* Обновляем векторы и сразу суммируем квадрат шага и (r,z). */
static __global__ void update_kernel(Problem p, const double *q, double alpha,
                                     double *w, double *r, double *z,
                                     const double *direction, const double *Ad, double *partial)
{
    double step_sum=0,rz=0;
    size_t n=(size_t)p.lx*p.ly;
    for (size_t t=(size_t)blockIdx.x*blockDim.x+threadIdx.x; t<n; t+=(size_t)blockDim.x*gridDim.x) {
        size_t k=(t/p.ly+1)*p.stride+t%p.ly+1;
        double step=alpha*direction[k];
        w[k]+=step; r[k]-=alpha*Ad[k]; z[k]=r[k]/(2*p.ax+2*p.ay+q[k]);
        step_sum+=step*step; rz+=r[k]*z[k];
    }
    finish_sum(step_sum,rz,partial);
}

static __global__ void direction_kernel(Problem p, const double *z, double beta, double *direction)
{
    size_t n=(size_t)p.lx*p.ly;
    for (size_t t=(size_t)blockIdx.x*blockDim.x+threadIdx.x; t<n; t+=(size_t)blockDim.x*gridDim.x) {
        size_t k=(t/p.ly+1)*p.stride+t%p.ly+1;
        direction[k]=z[k]+beta*direction[k];
    }
}

static __global__ void residual_kernel(Problem p, const double *rhs, const double *Aw, double *partial)
{
    double sum=0;
    size_t n=(size_t)p.lx*p.ly;
    for (size_t t=(size_t)blockIdx.x*blockDim.x+threadIdx.x; t<n; t+=(size_t)blockDim.x*gridDim.x) {
        size_t k=(t/p.ly+1)*p.stride+t%p.ly+1;
        double r=rhs[k]-Aw[k]; sum+=r*r;
    }
    finish_sum(sum,0,partial);
}

static __global__ void pack_kernel(Problem p, const double *x, double *edges)
{
    int n=p.lx>p.ly ? p.lx : p.ly;
    for (int t=blockIdx.x*blockDim.x+threadIdx.x; t<n; t+=blockDim.x*gridDim.x) {
        if (t<p.ly) {
            edges[t]=x[p.stride+t+1];
            edges[p.ly+t]=x[(size_t)p.lx*p.stride+t+1];
        }
        if (t<p.lx) {
            edges[2*p.ly+t]=x[(size_t)(t+1)*p.stride+1];
            edges[2*p.ly+p.lx+t]=x[(size_t)(t+1)*p.stride+p.ly];
        }
    }
}

static __global__ void unpack_kernel(Problem p, const double *edges, double *x)
{
    int n=p.lx>p.ly ? p.lx : p.ly;
    for (int t=blockIdx.x*blockDim.x+threadIdx.x; t<n; t+=blockDim.x*gridDim.x) {
        if (t<p.ly) {
            x[t+1]=edges[t];
            x[(size_t)(p.lx+1)*p.stride+t+1]=edges[p.ly+t];
        }
        if (t<p.lx) {
            x[(size_t)(t+1)*p.stride]=edges[2*p.ly+t];
            x[(size_t)(t+1)*p.stride+p.ly+1]=edges[2*p.ly+p.lx+t];
        }
    }
}

/* Синхронные копирования выбраны для простоты и явного порядка.
 * MPI работает с закреплённой CPU-памятью; CUDA-aware MPI не требуется. */
static void exchange(const Problem *p, Gpu *g, double *x)
{
    double mpi_start;
    if (p->processes==1) return;
    GPU_RUN("gpu.pack_kernel", pack_kernel<<<g->blocks,THREADS>>>(*p,x,g->send_device));
    CUDA(cudaMemcpy(g->send_host,g->send_device,(size_t)g->edges*sizeof(double),cudaMemcpyDeviceToHost));
    mpi_start=profile_begin();
    MPI_Sendrecv(g->send_host,p->ly,MPI_DOUBLE,p->left,10,
                 g->recv_host+p->ly,p->ly,MPI_DOUBLE,p->right,10,p->comm,MPI_STATUS_IGNORE);
    profile_end("mpi.sendrecv",mpi_start);
    mpi_start=profile_begin();
    MPI_Sendrecv(g->send_host+p->ly,p->ly,MPI_DOUBLE,p->right,11,
                 g->recv_host,p->ly,MPI_DOUBLE,p->left,11,p->comm,MPI_STATUS_IGNORE);
    profile_end("mpi.sendrecv",mpi_start);
    mpi_start=profile_begin();
    MPI_Sendrecv(g->send_host+2*p->ly,p->lx,MPI_DOUBLE,p->bottom,12,
                 g->recv_host+2*p->ly+p->lx,p->lx,MPI_DOUBLE,p->top,12,p->comm,MPI_STATUS_IGNORE);
    profile_end("mpi.sendrecv",mpi_start);
    mpi_start=profile_begin();
    MPI_Sendrecv(g->send_host+2*p->ly+p->lx,p->lx,MPI_DOUBLE,p->top,13,
                 g->recv_host+2*p->ly,p->lx,MPI_DOUBLE,p->bottom,13,p->comm,MPI_STATUS_IGNORE);
    profile_end("mpi.sendrecv",mpi_start);
    
    CUDA(cudaMemcpy(g->recv_device,g->recv_host,(size_t)g->edges*sizeof(double),cudaMemcpyHostToDevice));
    GPU_RUN("gpu.unpack_kernel", unpack_kernel<<<g->blocks,THREADS>>>(*p,g->recv_device,x));
}

static void apply(const Problem *p, Gpu *g, double *x, double *y)
{
    exchange(p,g,x);
    GPU_RUN("gpu.apply_kernel", apply_kernel<<<g->blocks,THREADS>>>(*p,g->q,x,y));
}

/* Завершаем редукцию на GPU. На CPU передаются только два числа. */
static void global_sums(const Problem *p, Gpu *g, double total[2])
{
    double mpi_start;
    int n=g->blocks*WARPS;
    double *input=g->partial_a, *output=g->partial_b;
    while (n>1) {
        int threads=n<=32 ? 32 : THREADS;
        int blocks=(n+threads-1)/threads;
        GPU_RUN("gpu.reduce_kernel", reduce_kernel<<<blocks,threads>>>(input,n,output));
        double *swap=input; input=output; output=swap;
        n=blocks*(threads/32);
    }
    double local[2];
    CUDA(cudaMemcpy(local,input,2*sizeof(double),cudaMemcpyDeviceToHost));
    mpi_start=profile_begin();
    MPI_Allreduce(local,total,2,MPI_DOUBLE,MPI_SUM,p->comm);
    profile_end("mpi.allreduce",mpi_start);
    
}

static void allocate_gpu(const Problem *p, Gpu *g)
{
    g->w=device_vector(p->size); g->r=device_vector(p->size); g->z=device_vector(p->size);
    g->direction=device_vector(p->size); g->Ad=device_vector(p->size);
    g->q=device_vector(p->size); g->rhs=device_vector(p->size);
    g->partial_a=device_vector((size_t)2*g->blocks*WARPS);
    g->partial_b=device_vector((size_t)2*g->blocks*WARPS);
    g->send_device=device_vector(g->edges); g->recv_device=device_vector(g->edges);
    CUDA(cudaMallocHost((void **)&g->send_host,(size_t)g->edges*sizeof(double)));
    CUDA(cudaMallocHost((void **)&g->recv_host,(size_t)g->edges*sizeof(double)));
    memset(g->recv_host,0,(size_t)g->edges*sizeof(double));
    GPU_RUN("gpu.coefficients_kernel", coefficients_kernel<<<g->blocks,THREADS>>>(*p,g->q,g->rhs));
    CUDA(cudaDeviceSynchronize());
}

static int solve(const Problem *p, const Options *o, Gpu *g,
                 int *iterations, double *step_norm, double *residual)
{
    *iterations=0; *step_norm=0; *residual=0;
    GPU_RUN("gpu.initialize_kernel", initialize_kernel<<<g->blocks,THREADS>>>(*p,g->q,g->rhs,g->r,g->z,g->direction));
    GPU_RUN("gpu.dot_kernel", dot_kernel<<<g->blocks,THREADS>>>(*p,g->rhs,g->rhs,g->r,g->z,g->partial_a));
    double sums[2];
    global_sums(p,g,sums);
    double bnorm=sqrt(sums[0]), rz=sums[1];
    if (bnorm==0) return 1;
    int converged=0;
    for (int it=0; it<o->maxiter; ++it) {
        apply(p,g,g->direction,g->Ad);
        GPU_RUN("gpu.dot_kernel", dot_kernel<<<g->blocks,THREADS>>>(*p,g->Ad,g->direction,NULL,NULL,g->partial_a));
        global_sums(p,g,sums);
        double curvature=sums[0];
        if (curvature<=0 || !isfinite(curvature) || rz<=0 || !isfinite(rz)) break;
        double alpha=rz/curvature;
        GPU_RUN("gpu.update_kernel", update_kernel<<<g->blocks,THREADS>>>(*p,g->q,alpha,g->w,g->r,g->z,g->direction,g->Ad,g->partial_a));
        global_sums(p,g,sums);
        *iterations=it+1; *step_norm=sqrt(p->hx*p->hy*sums[0]);
        if (*step_norm<o->tol) { converged=1; break; }
        double beta=sums[1]/rz;
        GPU_RUN("gpu.direction_kernel", direction_kernel<<<g->blocks,THREADS>>>(*p,g->z,beta,g->direction));
        rz=sums[1];
    }
    apply(p,g,g->w,g->Ad);
    GPU_RUN("gpu.residual_kernel", residual_kernel<<<g->blocks,THREADS>>>(*p,g->rhs,g->Ad,g->partial_a));
    global_sums(p,g,sums);
    *residual=sqrt(sums[0])/bnorm;
    return converged;
}

static void free_gpu(Gpu *g)
{
    CUDA(cudaFree(g->w)); CUDA(cudaFree(g->r)); CUDA(cudaFree(g->z));
    CUDA(cudaFree(g->direction)); CUDA(cudaFree(g->Ad)); CUDA(cudaFree(g->q)); CUDA(cudaFree(g->rhs));
    CUDA(cudaFree(g->partial_a)); CUDA(cudaFree(g->partial_b));
    CUDA(cudaFree(g->send_device)); CUDA(cudaFree(g->recv_device));
    CUDA(cudaFreeHost(g->send_host)); CUDA(cudaFreeHost(g->recv_host));
}

static int save_solution(const Problem *p, const Options *o, const double *w)
{
    double mpi_start;
    int count=p->lx*p->ly;
    double *packed=vector((size_t)count);
    for (int i=1; i<=p->lx; ++i)
        for (int j=1; j<=p->ly; ++j)
            packed[(size_t)(i-1)*p->ly+j-1]=w[(size_t)i*p->stride+j];
    int info[4]={p->first_x,p->first_y,p->lx,p->ly};
    int *blocks=NULL, *counts=NULL, *offsets=NULL;
    double *received=NULL, *global=NULL;
    if (p->rank==0) {
        blocks=(int *)calloc((size_t)p->processes*4,sizeof(int));
        counts=(int *)calloc((size_t)p->processes,sizeof(int));
        offsets=(int *)calloc((size_t)p->processes,sizeof(int));
        if (!blocks || !counts || !offsets) MPI_Abort(p->comm,1);
        received=vector((size_t)(o->nx-1)*(o->ny-1));
        global=vector((size_t)(o->nx-1)*(o->ny-1));
    }
    mpi_start=profile_begin();
    MPI_Gather(info,4,MPI_INT,blocks,4,MPI_INT,0,p->comm);
    profile_end("mpi.gather",mpi_start);
    
    if (p->rank==0) {
        int offset=0;
        for (int r=0; r<p->processes; ++r) {
            counts[r]=blocks[4*r+2]*blocks[4*r+3];
            offsets[r]=offset; offset+=counts[r];
        }
        if (offset!=(o->nx-1)*(o->ny-1)) MPI_Abort(p->comm,1);
    }
    mpi_start=profile_begin();
    MPI_Gatherv(packed,count,MPI_DOUBLE,received,counts,offsets,MPI_DOUBLE,0,p->comm);
    profile_end("mpi.gatherv",mpi_start);
    
    free(packed);
    int failed=0;
    if (p->rank==0) {
        for (int r=0; r<p->processes; ++r)
            for (int i=0; i<blocks[4*r+2]; ++i)
                for (int j=0; j<blocks[4*r+3]; ++j) {
                    int gi=blocks[4*r]+i, gj=blocks[4*r+1]+j;
                    global[(size_t)(gi-1)*(o->ny-1)+gj-1]=
                        received[offsets[r]+(size_t)i*blocks[4*r+3]+j];
                }
        FILE *out=fopen(o->output,"w");
        if (!out) { perror(o->output); failed=1; }
        else {
            fprintf(out,"x,y,u,inside,inside_fraction\n");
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
    o->nx=80; o->ny=80; o->tol=1e-11;
    for (int arg=1; arg<argc; ++arg) {
        const char *key=argv[arg];
        if (strcmp(key,"--profile")==0) { profile_enabled=1; continue; }
        if (strcmp(key,"--help")==0) return 0;
        if (strcmp(key,"--memory-info")==0) { o->memory_info=1; continue; }
        if (++arg==argc) return -1;
        const char *value=argv[arg];
        if (strcmp(key,"--benchmark-iterations")==0) { benchmark_iterations=parse_int(value,1,INT_MAX); if (benchmark_iterations<1) return -1; }
        else if (strcmp(key,"--nx")==0) o->nx=parse_int(value,4,32768);
        else if (strcmp(key,"--ny")==0) o->ny=parse_int(value,4,32768);
        else if (strcmp(key,"--tol")==0) o->tol=parse_positive(value);
        else if (strcmp(key,"--maxiter")==0) o->maxiter=parse_int(value,1,INT_MAX);
        else if (strcmp(key,"--output")==0) o->output=value;
        else return -1;
    }
    if (o->nx<4 || o->ny<4 || o->tol<=0 || o->maxiter<0) return -1;
    return 1;
}


int main(int argc, char **argv)
{
    double mpi_start;
    double program_start=profile_now();
    for (int arg=1;arg<argc;++arg)
        if (!strcmp(argv[arg],"--profile")) profile_enabled=1;
    mpi_start=profile_begin();
    MPI_Init(&argc,&argv);
    profile_end("mpi.init",mpi_start);
    
    int rank,processes;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank); profile_rank=rank; MPI_Comm_size(MPI_COMM_WORLD,&processes);
    Options o={};
    int parsed=parse_options(argc,argv,&o);
    if (parsed<=0) {
        if (rank==0) fprintf(parsed==0 ? stdout : stderr,
            "Usage: poisson_cuda [--nx N] [--ny M] [--tol T] [--maxiter K]\n"
            "                    [--output solution.csv] [--profile] [--benchmark-iterations K] [--memory-info]\n");
        mpi_start=profile_begin();
        MPI_Finalize();
        profile_end("mpi.finalize",mpi_start);
         return parsed==0 ? 0 : 2;
    }
    int dims[2];
    if (!choose_grid(o.nx,o.ny,processes,dims)) {
        if (rank==0) fprintf(stderr,"No rectangular split meets the aspect-ratio limits\n");
        mpi_start=profile_begin();
        MPI_Finalize();
        profile_end("mpi.finalize",mpi_start);
         return 2;
    }
    Gpu g={};
    g.device=select_device();
    if (profile_enabled) { CUDA(cudaEventCreate(&profile_event_start)); CUDA(cudaEventCreate(&profile_event_stop)); }
    Problem p;
    build_problem(&p,&o,dims);
    size_t count=(size_t)p.lx*p.ly;
    g.blocks=(int)((count+THREADS-1)/THREADS);
    if (g.blocks>4096) g.blocks=4096;
    g.edges=2*p.lx+2*p.ly;
    g.bytes=(7*p.size+(size_t)4*g.blocks*WARPS+(size_t)2*g.edges)*sizeof(double);
    size_t free_bytes,total_bytes;
    CUDA(cudaMemGetInfo(&free_bytes,&total_bytes));
    unsigned long long local[2]={(unsigned long long)g.bytes,(unsigned long long)free_bytes};
    unsigned long long needed_max,free_min;
    mpi_start=profile_begin();
    MPI_Reduce(local,&needed_max,1,MPI_UNSIGNED_LONG_LONG,MPI_MAX,0,p.comm);
    profile_end("mpi.reduce",mpi_start);
    mpi_start=profile_begin();
    MPI_Reduce(local+1,&free_min,1,MPI_UNSIGNED_LONG_LONG,MPI_MIN,0,p.comm);
    profile_end("mpi.reduce",mpi_start);
    
    if (o.memory_info) {

    if (rank==0) printf("{\"processes\":%d,\"px\":%d,\"py\":%d,\"max_required_bytes_per_gpu\":%llu,\"min_free_bytes_per_gpu\":%llu}\n",
                           processes,p.px,p.py,needed_max,free_min);
        mpi_start=profile_begin();
        MPI_Comm_free(&p.comm);
        profile_end("mpi.comm_free",mpi_start);
    mpi_start=profile_begin();
    MPI_Finalize();
    profile_end("mpi.finalize",mpi_start);
     return 0;
    }
    if ((double)g.bytes>0.9*(double)free_bytes) {
        fprintf(stderr,"Rank %d: grid needs %llu bytes; only %llu free (10%% reserve required)\n",
                rank,(unsigned long long)g.bytes,(unsigned long long)free_bytes);
        MPI_Abort(p.comm,1);
    }
    allocate_gpu(&p,&g);
    int unknowns=(o.nx-1)*(o.ny-1);
    if (o.maxiter==0 || o.maxiter>unknowns) o.maxiter=unknowns;
    if (benchmark_iterations>0 && benchmark_iterations<o.maxiter) o.maxiter=benchmark_iterations;
    int iterations;
    double step,residual;
    profile_add("initialization",profile_now()-program_start);
    mpi_start=profile_begin();
    MPI_Barrier(p.comm);
    profile_end("mpi.barrier",mpi_start);
    
    double start=MPI_Wtime();
    double solver_start=profile_now();
    int converged=solve(&p,&o,&g,&iterations,&step,&residual);
    profile_add("solve",profile_now()-solver_start);
    CUDA(cudaDeviceSynchronize());
    double local_time=MPI_Wtime()-start,seconds;
    mpi_start=profile_begin();
    MPI_Reduce(&local_time,&seconds,1,MPI_DOUBLE,MPI_MAX,0,p.comm);
    profile_end("mpi.reduce",mpi_start);
    
    double output_start=profile_now();
    int output_ok=1;
    if (o.output) {
        double *host=vector(p.size);
        CUDA(cudaMemcpy(host,g.w,p.size*sizeof(double),cudaMemcpyDeviceToHost));
        output_ok=save_solution(&p,&o,host);
        free(host);
    }
    profile_add("output",profile_now()-output_start);
    if (rank==0) printf("{\"nx\":%d,\"ny\":%d,\"unknowns\":%d,\"processes\":%d,\"gpus\":%d,\"px\":%d,\"py\":%d,\"iterations\":%d,\"step_norm\":%.17g,\"relative_residual\":%.17g,\"wall_seconds\":%.9g,\"max_device_bytes\":%llu,\"converged\":%s}\n",
                       o.nx,o.ny,unknowns,processes,processes,p.px,p.py,iterations,step,residual,seconds,needed_max,converged ? "true" : "false");
    double finalization_start=profile_now();
    free_gpu(&g);
    if (profile_enabled) { CUDA(cudaEventDestroy(profile_event_start)); CUDA(cudaEventDestroy(profile_event_stop)); }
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
