#pragma once

// USE_CUDA gates every kernel below, and every launch inside the host wrappers; without
// it the wrappers still compile but throw. It used to be defined by hand in each .cu
// consumer, so correctness depended on include order: this header is #pragma once, so
// the first inclusion decided whether the kernels existed at all, and an inclusion that
// arrived through RandLAPACK.hh silently produced a kernel free build. Deriving it from
// __CUDACC__ removes that hazard. Consumers no longer define it; the define is kept so
// that out of tree code still setting it by hand keeps working.
#if defined(__CUDACC__) && !defined(USE_CUDA)
#define USE_CUDA
#endif

#include "rl_cuda_macros.hh"
#include "rl_device_memory.hh"
#include <cuda.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <algorithm>

namespace RandLAPACK::cuda_kernels {

// This conditional allows us to make sure that the cuda kernels are only compiled with nvcc.
#ifdef USE_CUDA

/** Given the dimensions of a matrix decompose the work for CUDA.
 * @param[in] m number of rows
 * @param[in] n number of cols
 * @param[in] lda the number of elements between each row
 * @returns a tuple of 1. thread grid, 2. block grid, 3. number of blocks
 */

template <typename T>
__global__ void __launch_bounds__(128) all_of(
int64_t n,
const T alpha,
const T* A,
bool* all_greater
){
    // Runs as a single block that strides over all n entries; __syncthreads_and combines the
    // threads' results. A thread stops at its first entry greater than alpha, or NaN.
    int all_small = 1;
    for (int64_t i = threadIdx.x; i < n && all_small; i += blockDim.x) {
        if (!(std::abs(A[i]) <= alpha))
            all_small = 0;
    }
    all_small = __syncthreads_and(all_small);
    if (threadIdx.x == 0)
        *all_greater = all_small;
}

template <typename T>
__global__ void __launch_bounds__(128) max_abs(
int64_t n,
const T* A,
T* result
){
    // Runs as a single block of 128 threads that strides over all n entries; a shared-memory
    // reduction takes the largest |A[i]|. NaN entries are skipped, as std::max skips them.
    __shared__ T largest[128];
    T local = 0;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        T a = std::abs(A[i]);
        if (a > local)
            local = a;
    }
    largest[threadIdx.x] = local;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s && largest[threadIdx.x + s] > largest[threadIdx.x])
            largest[threadIdx.x] = largest[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        *result = largest[0];
}

template <typename T>
__global__ void __launch_bounds__(128) naive_rank_est(
int64_t n,
const T alpha,
const T* A,
int64_t lda,
int64_t* rank
){
    // Runs as a single block of 128 threads that strides over all n diagonal entries. Each
    // thread keeps the first index it finds, and the reduction below takes the smallest.
    // The test matches the CPU driver: |A(i, i)| / |A(0, 0)| < alpha.
    __shared__ int64_t first_small[128];
    int64_t first = n;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        if (std::abs(A[i * lda + i]) / std::abs(A[0]) < alpha) {
            first = i;
            break;
        }
    }
    first_small[threadIdx.x] = first;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s && first_small[threadIdx.x + s] < first_small[threadIdx.x])
            first_small[threadIdx.x] = first_small[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        *rank = first_small[0];
}

template <typename T>
__global__ void __launch_bounds__(128) elementwise_product(
int64_t n,
const T alpha,
const T* A,
int64_t lda,
const T* B,
int64_t ldb,
T* C,
int64_t ldc
){
    int64_t const id = (int64_t)blockDim.x * blockIdx.x + threadIdx.x;
    if (id < n) {
        C[id * ldc] = alpha * A[id * lda] * B[id * ldb];
    }
}


template <typename T>
__global__ void __launch_bounds__(1) diagonal_update(
    int i,
    T* A,
    int64_t lda,
    T* D,
    int64_t n
){
    if (threadIdx.x != 0) {
        return;
    }
    // S(i, i) = − sgn(Q(i, i)); = 1 if Q(i, i) == 0
    T buf = A[i * lda + i];
    T new_d = (buf == 0) ? 1 : -((buf > T{0}) - (buf < T{0}));
    A[i * lda + i] -= new_d;
    D[i] = new_d;
}

template <typename T>
__global__ void __launch_bounds__(128) copy_gpu(
    int64_t n, 
    T const* src, 
    int64_t incsrc, 
    T* dest, 
    int64_t incdest
) {
    int64_t const id = (int64_t)blockDim.x * blockIdx.x + threadIdx.x;
    if (id < n) {
        dest[id * incdest] = src[id * incsrc];
    }
}

template <typename T>
__global__ void __launch_bounds__(128) fill_gpu(
    int64_t n, 
    T* x, 
    int64_t incx, 
    T alpha
) {
    int64_t const id = (int64_t)blockDim.x * blockIdx.x + threadIdx.x;
    if (id < n) {
        x[id * incx] = alpha;
    }
}

template <typename T>
__global__ void __launch_bounds__(128) fill_gpu(
    int64_t n, 
    int64_t* x, 
    int64_t incx, 
    T alpha
) {
    int64_t const id = (int64_t)blockDim.x * blockIdx.x + threadIdx.x;
    if (id < n) {
        x[id * incx] = alpha;
    }
}

template <typename T>
__device__ void copy_gpu_device(
    int64_t n,
    T const* src,
    int64_t incsrc,
    T* dest,
    int64_t incdest
) {
    int64_t const id = (int64_t)blockDim.x * blockIdx.x + threadIdx.x;
    if (id < n) {
        dest[id * incdest] = src[id * incsrc];
    }
}

// Device-side stand-ins for std::swap, std::iter_swap and std::find, which are constexpr
// __host__ functions: nvcc rejects them in device code without --expt-relaxed-constexpr.
template <typename T>
__device__ void swap_gpu_device(T& a, T& b) {
    T const tmp = a;
    a = b;
    b = tmp;
}

template <typename T>
__device__ T* find_gpu_device(T* first, T* last, T value) {
    while (first != last && *first != value)
        ++first;
    return first;
}

template <typename T>
__global__ void __launch_bounds__(128) swap_gpu(
    T* a, 
    int64_t inca, 
    T* b, 
    int64_t n, 
    int64_t incb
) {
    int64_t const id = (int64_t)blockDim.x * blockIdx.x + threadIdx.x;
    if (id < n) {
        T const v{a[id * inca]};
        a[id * inca] = b[id * incb];
        b[id * incb] = v;
    }
}

// This operation is actually not parallelizable, as the vector b may contain repeated indices 
// that need to be accessed in a specific order. 
template <typename Idx>
__global__ void __launch_bounds__(128) LUQRCP_piv_process_gpu_global(
    Idx cols,
    Idx n, 
    Idx* a,  
    Idx* b
) {
    #pragma unroll
    for (Idx i = threadIdx.x; i < cols; i += blockDim.x) {
        a[i] = i + 1;
    }
    __syncthreads();
    if (Idx const id = (Idx)blockDim.x * blockIdx.x + threadIdx.x; id == 0) {
        for(int i = 0; i < n; ++ i) {
            swap_gpu_device(a[b[i] - 1], a[i]);
        }
    }
}

template <typename T>
__global__ void R_cholqr_signs_gpu(
    int64_t b_sz,
    int64_t b_sz_const, 
    T* R,  
    T* D
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < b_sz && j <= i) {
        R[(b_sz_const * i) + j] *= D[j];
    }
}       

template <typename T>
__global__  void __launch_bounds__(128) axpy_gpu(
    int64_t n, 
    T alpha, 
    T *x, 
    int64_t incx, 
    T *y, 
    int64_t incy
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i * incy] = alpha * x[i * incx] + y[i * incy];
    }
}

template <typename T>
__device__  void axpy_gpu_device(
    int64_t n, 
    T alpha, 
    T *x, 
    int64_t incx, 
    T *y, 
    int64_t incy
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i * incy] = alpha * x[i * incx] + y[i * incy];
    }
}

template <typename T>
__global__  void __launch_bounds__(128) scal_gpu(
    int64_t n, 
    T* alpha, 
    bool inv_alpha,
    T *y, 
    int64_t incy
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (inv_alpha) {
            y[i * incy] = (1 / *alpha) * y[i * incy];
        } else {
            y[i * incy] = *alpha * y[i * incy];
        }
    }
}

template <typename T>
__device__  void scal_gpu_device(
    int64_t n, 
    T alpha, 
    T *y, 
    int64_t incy
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i * incy] = alpha * y[i * incy];
    }
}

template <typename T>
__global__  void __launch_bounds__(128) ger_gpu(
    int64_t m, 
    int64_t n, 
    T alpha, 
    T *x, 
    int64_t incx, 
    T *y, 
    int64_t incy, 
    T* A, 
    int64_t lda
) {
    #pragma unroll
    for(int i = 0; i < n; ++i) {
        axpy_gpu_device(m, alpha * y[i * incy], x, incx, &A[i * lda], 1);
    }
}

template <typename T>
__device__  void ger_gpu_device(
    int64_t m, 
    int64_t n, 
    T alpha, 
    T *x, 
    int64_t incx, 
    T *y, 
    int64_t incy, 
    T* A, 
    int64_t lda
) {
    #pragma unroll
    for(int i = 0; i < n; ++i) {
        axpy_gpu_device(m, alpha * y[i * incy], x, incx, &A[i * lda], 1);
    }
}

template <typename T>
__global__  void __launch_bounds__(128) get_U_gpu(
    int64_t m,
    int64_t n,
    T* A,
    int64_t lda
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n - 1) {
        for (int64_t j = i + 1; j < m; ++j)
            A[i * lda + j] = 0.0;
    }
}

/// Positions columns of A in accordance with idx vector of length k.
/// idx array is to modified modified ONLY within the scope of this function.
template <typename T>
__global__ void __launch_bounds__(128) col_swap_gpu_kernel_sequential(
    int64_t m, 
    int64_t n, 
    int64_t k,
    T* A, 
    int64_t lda,
    int64_t const* idx,
    int64_t* idx_mut
) {
    if (k > n) {
        return;
    }
    cooperative_groups::grid_group g = cooperative_groups::this_grid();
    A -= lda;
    for (int64_t i = threadIdx.x + blockDim.x * blockIdx.x; i < k; i += blockDim.x * gridDim.x) {
        idx_mut[i] = idx[i];
    }
    g.sync();
    int64_t* curr = idx_mut;
    int64_t* end = idx_mut + k;
    for (int64_t i = 1; i <= k; ++i, ++curr) {
        // Every thread reads *curr, so no thread may write it: a thread that read the new value
        // would skip both the swap and the g.sync. *curr is not read again, so it is enough to
        // move j to where i was, which lies past curr; g.sync orders that write before its reads.
        if (int64_t const j = *curr; i != j) {
            for (int64_t l = threadIdx.x + blockDim.x * blockIdx.x; l < m; l += blockDim.x * gridDim.x) {
                swap_gpu_device(A[i * lda + l], A[j * lda + l]);
            }
            if (threadIdx.x == 0 && blockIdx.x == 0) {
                int64_t* found = find_gpu_device(curr + 1, end, i);
                if (found != end)
                    *found = j;
            }
            g.sync();
        }
    }
}

/// Positions columns of A in accordance with idx vector of length k.
/// idx array is to modified modified ONLY within the scope of this function.
template <typename T>
__global__ void col_swap_gpu_kernel(
    int64_t m, 
    int64_t n, 
    int64_t k,
    T* A, 
    int64_t lda,
    T* A_cpy, 
    int64_t ldac,
    int64_t const* idx
) {
    // Both grid dimensions stride, so that any m and k fit the grid limits.
    for (int64_t colIdx = threadIdx.x + (int64_t) blockDim.x * blockIdx.x; colIdx < k; colIdx += (int64_t) blockDim.x * gridDim.x) {
        int64_t j = idx[colIdx] - 1;
        for (int64_t rowIdx = threadIdx.y + (int64_t) blockDim.y * blockIdx.y; rowIdx < m; rowIdx += (int64_t) blockDim.y * gridDim.y)
            A[colIdx * lda + rowIdx] = A_cpy[j * ldac + rowIdx];
    }
}

template <typename T>
__global__ void __launch_bounds__(512) vec_ell_swap_gpu(
    int64_t m, 
    int64_t k,
    int64_t* J, 
    int64_t const* idx,
    int64_t* idx_mut
) {
    J -= 1;
    for (int64_t i = threadIdx.x; i < k; i += blockDim.x) {
        idx_mut[i] = idx[i];
    }
    __syncthreads();
    // The swaps are sequential and only thread 0 performs them, so the other threads stop here
    // rather than read idx_mut while thread 0 writes it.
    if (threadIdx.x != 0)
        return;
    int64_t* curr = idx_mut;
    int64_t* end = idx_mut + k;
    for (int64_t i = 1; i <= k; ++i, ++curr) {
        // swap rows IFF mismatched
        if (int64_t const j = *curr; i != j) {
            swap_gpu_device(J[i], J[j]);
            swap_gpu_device(*curr, *find_gpu_device(curr, end, i));
        }
    }
}

template <typename T>
__global__ void vec_ell_swap_gpu(
    int64_t m, 
    int64_t k,
    int64_t* J, 
    int64_t* J_cpy, 
    int64_t const* idx
) {
    for (int64_t i = threadIdx.x + blockDim.x * blockIdx.x; i < k; i += blockDim.x * gridDim.x) {
        int64_t j = idx[i] - 1;
        J[i] = J_cpy[j];
    }
}

// Transposes the input matrix, copying the transposed version into the buffer.
// If an option is passes, stores only the upper-triangular portion of the transposed factor.
// This functioin would require a copy with an adjustible stride.
template <typename T>
__global__ void transposition_gpu(
    int64_t m,
    int64_t n,
    const T* A,
    int64_t lda,
    T* AT,
    int64_t ldat,
    bool copy_upper_triangle
) {
    if (copy_upper_triangle) {
        // Only transposing the upper-triangular portion of the original
        #pragma unroll
        for(int64_t i = 0; i < n; ++i){
            copy_gpu_device(i + 1, &A[i * lda], 1, &AT[i], ldat);
        }
    } else {
        #pragma unroll
        for(int64_t i = 0; i < n; ++i){
            copy_gpu_device(m, &A[i * lda], 1, &AT[i], ldat);
        }
    }
}

// Sets the m by n matrix A to alpha. Threads in x run down the columns, so that writes coalesce,
// and both grid dimensions stride, so that any m and n fit the grid limits.
template <typename T>
__global__ void fill_mat_gpu(
    int64_t m,
    int64_t n,
    T* A,
    int64_t lda,
    T alpha
) {
    for (int64_t j = threadIdx.y + (int64_t) blockDim.y * blockIdx.y; j < n; j += (int64_t) blockDim.y * gridDim.y)
        for (int64_t i = threadIdx.x + (int64_t) blockDim.x * blockIdx.x; i < m; i += (int64_t) blockDim.x * gridDim.x)
            A[lda * j + i] = alpha;
}

template <typename T>
__global__ void copy_mat_gpu(
    int64_t m,
    int64_t n,
    const T* A,
    int64_t lda,
    T* A_cpy,
    int64_t ldac,
    bool copy_upper_triangle
) {
    if (copy_upper_triangle) {
        // Only copying the upper-trapezoidal portion of the m-by-n original
        for (int64_t i = threadIdx.x + blockDim.x * blockIdx.x; i < n; i += blockDim.x * gridDim.x) {
            for (int64_t j = threadIdx.y + blockDim.y * blockIdx.y; j <= i && j < m; j += blockDim.y * gridDim.y) {
                A_cpy[(ldac * i) + j] = A[(lda * i) + j];
            }
        }
    } else {
        for (int64_t i = threadIdx.x + blockDim.x * blockIdx.x; i < n; i += blockDim.x * gridDim.x) {
            for (int64_t j = threadIdx.y + blockDim.y * blockIdx.y; j < m; j += blockDim.y * gridDim.y) {
                A_cpy[(ldac * i) + j] = A[(lda * i) + j];
            }
        }
    }
}
#endif

namespace internal {

// The wrappers below that allocate do so on a BLAS++ queue over the caller's stream, on the current
// device, and finish its work before they return. Such a queue costs a cuBLAS handle, and freeing it
// and the scratch synchronizes the device, so the drivers use the forms that take device scratch instead.
inline int current_device() {
    int device = 0;
    RandLAPACK_CUDA_CHECK(cudaGetDevice(&device), "Failed to get the current device.")
    return device;
}

} // namespace internal

// The three reductions below come in two forms. The _async form takes a device pointer for the
// result and only launches on the stream: it neither allocates nor synchronizes, and the caller
// copies the result back on the same stream when it needs it. The other form returns the result
// on the host, through device memory and a copy on the stream, which it synchronizes. The names
// differ so that a host pointer cannot select the device form.

// Stream-ordered: writes to rank_device the first i with |A(i, i)| / |A(0, 0)| < alpha, or n.
template <typename T>
void naive_rank_est_async(
    cudaStream_t stream,
    int64_t n,
    const T alpha,
    const T* A,
    int64_t lda,
    int64_t* rank_device
) {
#ifdef USE_CUDA
    // One block covers the whole diagonal; the kernel's shared array assumes 128 threads.
    constexpr int threadsPerBlock{128};
    naive_rank_est<<<1, threadsPerBlock, 0, stream>>>(n, alpha, A, lda, rank_device);
    check_cuda_error_nosync("Failed to launch naive_rank_est.")
#else
    throw std::runtime_error("No CUDA support available.");
#endif
}

template <typename T>
void naive_rank_est(
    cudaStream_t stream, 
    int64_t n,
    const T alpha,
    const T* A,
    int64_t lda,
    int64_t& rank
) {
#ifdef USE_CUDA
    blas::Queue queue(internal::current_device(), stream);
    util::DeviceBuffer<int64_t> rank_device(1, queue);
    util::CompletionGuard done(queue);
    naive_rank_est_async(stream, n, alpha, A, lda, rank_device.get());
    blas::device_memcpy(&rank, rank_device.get(), 1, queue);
    done.finish();
    check_cuda_error_nosync("Failed to run naive_rank_est.")
#else
    throw std::runtime_error("No CUDA support available.");
#endif
}

// Stream-ordered: writes to all_small_device whether every |A[i]| of the n entries is at most alpha.
template <typename T>
void all_of_async(
    cudaStream_t stream,
    int64_t n,
    const T alpha,
    const T* A,
    bool* all_small_device
) {
#ifdef USE_CUDA
    // One block covers all n entries.
    constexpr int threadsPerBlock{128};
    all_of<<<1, threadsPerBlock, 0, stream>>>(n, alpha, A, all_small_device);
    check_cuda_error_nosync("Failed to launch all_greater.")
#else
    throw std::runtime_error("No CUDA support available.");
#endif
}

template <typename T>
void all_of(
    cudaStream_t stream, 
    int64_t n,
    const T alpha,
    const T* A,
    bool& all_greater
) {
#ifdef USE_CUDA
    blas::Queue queue(internal::current_device(), stream);
    util::DeviceBuffer<bool> all_greater_device(1, queue);
    util::CompletionGuard done(queue);
    all_of_async(stream, n, alpha, A, all_greater_device.get());
    blas::device_memcpy(&all_greater, all_greater_device.get(), 1, queue);
    done.finish();
    check_cuda_error_nosync("Failed to run all_greater.")
#else
    throw std::runtime_error("No CUDA support available.");
#endif
}

// Stream-ordered: writes to result_device the largest |A[i]| over the n entries of the vector A.
template <typename T>
void max_abs_async(
    cudaStream_t stream,
    int64_t n,
    const T* A,
    T* result_device
) {
#ifdef USE_CUDA
    // One block covers all n entries; the kernel's shared array assumes 128 threads.
    constexpr int threadsPerBlock{128};
    max_abs<<<1, threadsPerBlock, 0, stream>>>(n, A, result_device);
    check_cuda_error_nosync("Failed to launch max_abs.")
#else
    throw std::runtime_error("No CUDA support available.");
#endif
}

// Largest |A[i]| over the n entries of the vector A.
template <typename T>
void max_abs(
    cudaStream_t stream,
    int64_t n,
    const T* A,
    T& result
) {
#ifdef USE_CUDA
    blas::Queue queue(internal::current_device(), stream);
    util::DeviceBuffer<T> result_device(1, queue);
    util::CompletionGuard done(queue);
    max_abs_async(stream, n, A, result_device.get());
    blas::device_memcpy(&result, result_device.get(), 1, queue);
    done.finish();
    check_cuda_error_nosync("Failed to run max_abs.")
#else
    throw std::runtime_error("No CUDA support available.");
#endif
}

// BQRRP_GPU's zero-block test: whether every |A[i]| of the n entries is at most tol * col_ref.
// A NaN entry counts as exceeding it, and a col_ref that is Inf or NaN judges no block zero.
// block_is_zero_async runs all_of_async on all_small_device, device workspace for one bool, and
// copies the result back on the stream, which it then synchronizes; it allocates nothing.
template <typename T>
bool block_is_zero_async(
    cudaStream_t stream,
    int64_t n,
    const T tol,
    const T col_ref,
    const T* A,
    bool* all_small_device
) {
    bool block_zero = false;
    if (std::isfinite(col_ref)) {
        all_of_async(stream, n, tol * col_ref, A, all_small_device);
        RandLAPACK_CUDA_CHECK(cudaMemcpyAsync(&block_zero, all_small_device, sizeof(bool), cudaMemcpyDeviceToHost, stream), "Failed to copy the zero-block test result.")
        RandLAPACK_CUDA_CHECK(cudaStreamSynchronize(stream), "Failed to run the zero-block test.")
    }
    return block_zero;
}

template <typename T>
bool block_is_zero(
    cudaStream_t stream,
    int64_t n,
    const T tol,
    const T col_ref,
    const T* A
) {
    bool block_zero = false;
    if (std::isfinite(col_ref))
        all_of(stream, n, tol * col_ref, A, block_zero);
    return block_zero;
}

template <typename T>
void ger_gpu(
    cudaStream_t stream, 
    int64_t m, 
    int64_t n, 
    T alpha, 
    T *x, 
    int64_t incx, 
    T *y, 
    int64_t incy, 
    T* A, 
    int64_t lda
) {

#ifdef USE_CUDA
    constexpr int threadsPerBlock{128};
    int64_t num_blocks_ger{(m + threadsPerBlock - 1) / threadsPerBlock};
    ger_gpu<<<num_blocks_ger, threadsPerBlock, 0, stream>>>(m, n, alpha, x, incx, y, incy, A, lda);
    check_cuda_error_nosync("Failed to launch ger_gpu.")
#else
    throw std::runtime_error("No CUDA support available.");
#endif
}

template <typename T>
void copy_mat_gpu(
    cudaStream_t stream, 
    int64_t m,
    int64_t n,
    const T* A,
    int64_t lda,
    T* A_cpy,
    int64_t ldat,
    bool copy_upper_triangle
) {
#ifdef USE_CUDA
    if (m <= 0 || n <= 0)
        return;
    dim3 threadsPerBlock(32, 8);
    dim3 numBlocks((unsigned) std::min<int64_t>((n + threadsPerBlock.x - 1) / threadsPerBlock.x, 65535),
                   (unsigned) std::min<int64_t>((m + threadsPerBlock.y - 1) / threadsPerBlock.y, 65535));
    copy_mat_gpu<<<numBlocks, threadsPerBlock, 0, stream>>>(m, n, A, lda, A_cpy, ldat, copy_upper_triangle);
    check_cuda_error_nosync("Failed to launch copy_mat_gpu.")
#else
    throw std::runtime_error("No CUDA support available.");
#endif
}

// Sets the m by n matrix A, with leading dimension lda, to alpha.
template <typename T>
void fill_mat_gpu(
    cudaStream_t stream,
    int64_t m,
    int64_t n,
    T* A,
    int64_t lda,
    T alpha
) {
#ifdef USE_CUDA
    if (m <= 0 || n <= 0)
        return;
    dim3 threadsPerBlock(32, 8);
    dim3 numBlocks((unsigned) std::min<int64_t>((m + threadsPerBlock.x - 1) / threadsPerBlock.x, 65535),
                   (unsigned) std::min<int64_t>((n + threadsPerBlock.y - 1) / threadsPerBlock.y, 65535));
    fill_mat_gpu<<<numBlocks, threadsPerBlock, 0, stream>>>(m, n, A, lda, alpha);
    check_cuda_error_nosync("Failed to launch fill_mat_gpu.")
#else
    throw std::runtime_error("No CUDA support available.");
#endif
}

template <typename T>
void col_swap_gpu(
    cudaStream_t stream, 
    int64_t m, 
    int64_t n, 
    int64_t k,
    T* A, 
    int64_t lda,
    int64_t const* idx
) {
#ifdef USE_CUDA
    blas::Queue queue(internal::current_device(), stream);
    util::DeviceBuffer<int64_t> idx_buffer(n, queue);
    util::CompletionGuard done(queue);
    int64_t* idx_copy = idx_buffer.get();
    constexpr int numThreads = 128;
    dim3 dimBlock(numThreads, 1, 1);
    static int upper_bound = [&] {
        int numBlocksPerSm = 0;
        cudaDeviceProp deviceProp;
        cudaGetDeviceProperties(&deviceProp, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocksPerSm, col_swap_gpu_kernel_sequential<T>, numThreads, 0);
        return deviceProp.multiProcessorCount * numBlocksPerSm;
    }();
    int lower_bound = std::max(m, k);
    lower_bound = (lower_bound + numThreads - 1) / numThreads;
    dim3 dimGrid(std::min(upper_bound, lower_bound), 1, 1);
    void* kernelArgs[] = {(void*)&m, (void*)&n, (void*)&k, (void*)&A, (void*)&lda, (void*)&idx, (void*)&idx_copy};
    cudaLaunchCooperativeKernel((void*)col_swap_gpu_kernel_sequential<T>, dimGrid, dimBlock, kernelArgs, 0, stream);
    check_cuda_error_nosync("Failed to launch col_swap_gpu sequential.")
    done.finish();
#else
    throw std::runtime_error("No CUDA support available.");
#endif
}

/// Positions columns of A in accordance with idx vector of length k.
/// idx array modified ONLY within the scope of this function.
template <typename T>
void col_swap_gpu(
    cudaStream_t stream, 
    int64_t m, 
    int64_t n, 
    int64_t k,
    T* A, 
    int64_t lda,
    T* A_cpy,
    int64_t ldac,
    int64_t const* idx
) {
#ifdef USE_CUDA

    if (m <= 0 || k <= 0)
        return;
    dim3 threadsPerBlock(32, 8);
    dim3 blocksPerGrid((unsigned) std::min<int64_t>((k + threadsPerBlock.x - 1) / threadsPerBlock.x, 65535),
                       (unsigned) std::min<int64_t>((m + threadsPerBlock.y - 1) / threadsPerBlock.y, 65535));
    col_swap_gpu_kernel<<<blocksPerGrid, threadsPerBlock, 0, stream>>>(m, n, k, A, lda, A_cpy, ldac, idx);
    check_cuda_error_nosync("Failed to launch col_swap_gpu with parallel pivots.")
#else
    throw std::runtime_error("No CUDA support available.");
#endif
}

/// Positions columns of A in accordance with idx vector of length k.
/// idx array modified ONLY within the scope of this function.
template <typename T>
void col_swap_gpu(
    cudaStream_t stream, 
    int64_t m,  
    int64_t k,
    int64_t* J, 
    int64_t const* idx
) {
    // Commented-out code offloads the data onto CPU.
/*
    std::vector<int64_t> idx_copy(k);
    auto j = std::make_unique<int64_t[]>(m);
    cudaMemcpyAsync(idx_copy.data(), idx, sizeof(int64_t) * k, cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(j.get(), J, sizeof(int64_t) * m, cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    RandLAPACK::util::col_swap<T>(m, k, j.get(), std::move(idx_copy));

    cudaMemcpyAsync(J, j.get(), sizeof(int64_t) * m, cudaMemcpyHostToDevice, stream);
    // must add this to avoid dangling reference during async copy
    cudaStreamSynchronize(stream);
*/
#ifdef USE_CUDA
    blas::Queue queue(internal::current_device(), stream);
    util::DeviceBuffer<int64_t> idx_copy(k, queue);
    util::CompletionGuard done(queue);
    vec_ell_swap_gpu<T><<<1, 512, 0, stream>>>(m, k, J, idx, idx_copy.get());
    check_cuda_error_nosync("Failed to launch col_swap_gpu.")
    done.finish();
#else
    throw std::runtime_error("No CUDA support available.");
#endif
}

template <typename T>
void col_swap_gpu(
    cudaStream_t stream, 
    int64_t m,  
    int64_t k,
    int64_t* J, 
    int64_t* J_cpy, 
    int64_t const* idx
) {
#ifdef USE_CUDA
    constexpr int threadsPerBlock{128};
    int64_t num_blocks{(k + threadsPerBlock - 1) / threadsPerBlock};
    vec_ell_swap_gpu<T><<<num_blocks, threadsPerBlock, 0, stream>>>(m, k, J, J_cpy, idx);
    check_cuda_error_nosync("Failed to launch col_swap_gpu vector.")
#else
    throw std::runtime_error("No CUDA support available.");
#endif
}


template <typename T>
void transposition_gpu(
    cudaStream_t stream, 
    int64_t m,
    int64_t n,
    const T* A,
    int64_t lda,
    T* AT,
    int64_t ldat,
    bool copy_upper_triangle
) {
#ifdef USE_CUDA
    constexpr int threadsPerBlock{128};
    int64_t num_blocks{(m + threadsPerBlock - 1) / threadsPerBlock};
    transposition_gpu<<<num_blocks, threadsPerBlock, 0, stream>>>(m, n, A, lda, AT, ldat, copy_upper_triangle);
    check_cuda_error_nosync("Failed to launch transposition_gpu.")
#else
    throw std::runtime_error("No CUDA support available.");
#endif
}


// Transforms the LU pivot format into QR pivot format, used in the context of LU-based QRCP.
// TODO: we get a multiple definition linker error if this function is not templated.
template <typename Idx>
inline void LUQRCP_piv_process_gpu(
    cudaStream_t stream, 
    Idx sampling_dim,
    Idx cols,
    Idx* J_buffer,
    Idx* J_buffer_lu
) {
#ifdef USE_CUDA
    constexpr int threadsPerBlock{128};
    Idx n{std::min(sampling_dim, cols)};
    LUQRCP_piv_process_gpu_global<<<1, threadsPerBlock, 0, stream>>>(cols, n, J_buffer, J_buffer_lu);
    check_cuda_error_nosync("Failed to launch piv_process_gpu.")
#else
    throw std::runtime_error("No CUDA support available.");
#endif
}

// Custom implementation of orhr_col.
// Outputs tau instead of T.
template <typename T>
void orhr_col_gpu(
    cudaStream_t stream, 
    int64_t m,
    int64_t n,
    T* A,
    int64_t lda,
    T* tau,
    T* D
) {
#ifdef USE_CUDA
    constexpr int threadsPerBlock{128};
    // We assume that the space for S, D has ben pre-allocated
    
    int i;
    for(i = 0; i < n; ++i) {
        int64_t num_blocks{std::max((m - (i + 1) + threadsPerBlock - 1) / threadsPerBlock, (int64_t) 1)};
        // S(i, i) = − sgn(Q(i, i)); = 1 if Q(i, i) == 0
        diagonal_update<<<1,1,0,stream>>>(i, A, lda, D, n);
        // Scale ith column if L by diagonal element
        scal_gpu<<<num_blocks, threadsPerBlock, 0, stream>>>(m - (i + 1), &A[i * (lda + 1)], 1, &A[(lda + 1) * i + 1], 1);
        // Perform Schur compliment update
        // A(i+1:m, i+1:n) = A(i+1:m, i+1:n) - (A(i+1:m, i) * A(i, i+1:n))
        ger_gpu<<<num_blocks, threadsPerBlock, 0, stream>>>(m - (i + 1), n - (i + 1), (T) -1.0, &A[(lda + 1) * i + 1], 1, &A[lda * (i + 1) + i], lda, &A[(lda + 1) * (i + 1)], lda);
    }
    int64_t num_blocks{(n + threadsPerBlock - 1) / threadsPerBlock};
    elementwise_product<<<num_blocks, threadsPerBlock, 0, stream>>>(n, T{-1}, A, lda + 1, D, 1, tau, 1);
    check_cuda_error_nosync("Failed to launch orhr_col_gpu.")
#else
    throw std::runtime_error("No CUDA support available.");
#endif
}

// Setting signs in the R-factor from CholQR after orhr_col outputs.
template <typename T>
void R_cholqr_signs_gpu(
    cudaStream_t stream, 
    int64_t b_sz,
    int64_t b_sz_const, 
    T* R,  
    T* D
) {
#ifdef USE_CUDA
    dim3 threadsPerBlock(32, 8);
    dim3 numBlocks((b_sz + threadsPerBlock.x - 1) / threadsPerBlock.x,
                   (b_sz + threadsPerBlock.y - 1) / threadsPerBlock.y);

    R_cholqr_signs_gpu<<<numBlocks, threadsPerBlock, 0, stream>>>(b_sz, b_sz_const, R, D);
    check_cuda_error_nosync("Failed to launch R_cholqr_signs_gpu.")
#else
    throw std::runtime_error("No CUDA support available.");
#endif
}

template <typename T>
void copy_gpu(
    cudaStream_t stream,
    int64_t n,  
    T const* src,
    int64_t incr_src,  
    T* dest, 
    int64_t incr_dest
    ) {
#ifdef USE_CUDA
    constexpr int threadsPerBlock{128};
    int64_t num_blocks{(n + threadsPerBlock - 1) / threadsPerBlock};
    copy_gpu<<<num_blocks, threadsPerBlock, 0, stream>>>(n, src, incr_src, dest, incr_dest);
    check_cuda_error_nosync("Failed to launch copy_gpu.")
#else
    throw std::runtime_error("No CUDA support available.");
#endif
}

template <typename T>
void fill_gpu(
    cudaStream_t stream,
    int64_t n,
    T* x,
    int64_t incx,
    T alpha
    ) {
#ifdef USE_CUDA
    constexpr int threadsPerBlock{128};
    int64_t num_blocks{(n + threadsPerBlock - 1) / threadsPerBlock};
    fill_gpu<<<num_blocks, threadsPerBlock, 0, stream>>>(n, x, incx, alpha);
    check_cuda_error_nosync("Failed to launch fill_gpu.")
#else
    throw std::runtime_error("No CUDA support available.");
#endif
}

template <typename T>
void fill_gpu(
    cudaStream_t stream,
    int64_t n,
    int64_t* x,
    int64_t incx,
    T alpha
    ) {
#ifdef USE_CUDA
    constexpr int threadsPerBlock{128};
    int64_t num_blocks{(n + threadsPerBlock - 1) / threadsPerBlock};
    fill_gpu<<<num_blocks, threadsPerBlock, 0, stream>>>(n, x, incx, alpha);
    check_cuda_error_nosync("Failed to launch fill_gpu.")
#else
    throw std::runtime_error("No CUDA support available.");
#endif
}

template <typename T>
void get_U_gpu(
    cudaStream_t stream,
    int64_t m,
    int64_t n,
    T* A,
    int64_t lda
    ) {
#ifdef USE_CUDA
    constexpr int threadsPerBlock{128};
    int64_t num_blocks{std::max((n + threadsPerBlock - 1) / threadsPerBlock, (int64_t) 1)};
    get_U_gpu<<<num_blocks, threadsPerBlock, 0, stream>>>(m, n, A, lda);
    check_cuda_error_nosync("Failed to launch get_U_gpu.")
#else
    throw std::runtime_error("No CUDA support available.");
#endif
}

} // end namespace cuda_kernels
