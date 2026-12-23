#pragma once

#include "rl_blaspp.hh"
#include "rl_lapackpp.hh"
#include "rl_exceptions.hh"
#include "rl_memory.hh"

#include <RandBLAS.hh>
#include <iostream>
#include <cmath>
#include <limits>
#include <numeric>
#include <algorithm>
#include <vector>
#include <cstdint>
#include <ctime>
#include <iomanip>

namespace RandLAPACK::util {

template <typename T>
void print_colmaj(int64_t n_rows, int64_t n_cols, T *a, int64_t lda, char label[])
{
	int64_t i, j;
    T val;
	std::cout << "\n" << label << std::endl;
    for (i = 0; i < n_rows; ++i) {
        std::cout << "\t";
        for (j = 0; j < n_cols - 1; ++j) {
            val = a[i + lda * j];
            if (val < 0) {
                std::cout << "  " << std::fixed << std::setw(2) << std::setprecision(20) << val << ",";
            } else {
				std::cout << "   " << std::fixed << std::setw(2) << std::setprecision(20) << val << ",";
            }
        }
        // j = n_cols - 1
        val = a[i + lda * j];
        if (val < 0) {
			std::cout << "  " << std::fixed << std::setw(2) << std::setprecision(20) << val << ",";
		} else {
			std::cout << "   " << std::fixed << std::setw(2) << std::setprecision(20) << val << ",";
		}
        std::cout << "\n";
    }
    std::cout << "\n";
    return;
}

inline int get_omp_threads(
) {
    int num_threads = 1;
    #ifdef RandBLAS_HAS_OpenMP
    #pragma omp parallel
    {
        num_threads = omp_get_num_threads();
    }
    #endif
    return num_threads;
}

/// Generates an identity matrix. Assuming col-maj
template <typename T>
void eye(
    int64_t m,
    int64_t n,
    T* A
) {
    int64_t min = std::min(m, n);
    for (int i = 0; i < m*n; ++i)
        A[i] = 0.0;
    for(int j = 0; j < min; ++j)
        A[(m * j) + j] = 1.0;
}

template <typename T>
void eye(
    int64_t m,
    int64_t n,
    std::vector<T> &A
) {
    eye(m, n, A.data());
}

/// Diagonalization - turns a vector into a diagonal matrix. Overwrites the
/// diagonal entries of matrix S with those stored in s.
template <typename T>
void diag(
    int64_t m,
    int64_t n,
    T* s,
    int64_t k, // size of s, < min(m, n)
    T* S // Assuming S is m by n
) {

    if(k > std::min(m, n)) 
        throw std::runtime_error("Invalid rank parameter.");
    // size of s
    blas::copy(k, s, 1, S, m + 1);
}

/// Zeros-out the strictly upper-triangular portion of A (lda == m),
/// optionally overwriting the diagonal with ones. Implemented via
/// LAPACK's laset.
template <typename T>
void get_L(
    int64_t m,
    int64_t n,
    T* A,
    int overwrite_diagonal
) {
    if (overwrite_diagonal) {
        lapack::laset(lapack::MatrixType::Upper, m, n, (T) 0.0, (T) 1.0, A, m);
    } else if (n > 1) {
        // The strictly upper triangle of A is the upper triangle, diagonal
        // included, of the m by (n - 1) submatrix starting at A(0, 1).
        lapack::laset(lapack::MatrixType::Upper, m, n - 1, (T) 0.0, (T) 0.0, &A[m], m);
    }
}

/// Zeros-out the strictly lower-triangular portion of A. Implemented via
/// LAPACK's laset.
template <typename T>
void get_U(
    int64_t m,
    int64_t n,
    T* A,
    int64_t lda
) {
    if (m > 1) {
        // The strictly lower triangle of A is the lower triangle, diagonal
        // included, of the (m - 1) by n submatrix starting at A(1, 0).
        lapack::laset(lapack::MatrixType::Lower, m - 1, n, (T) 0.0, (T) 0.0, &A[1], lda);
    }
}

/// Returns true if all diagonal entries of an upper-triangular matrix are
/// nonzero (safe to use in TRSM). Returns false if any diagonal is exactly
/// zero, which would cause division by zero during triangular solve.
/// Cost: O(n) — negligible compared to the O(n^2) or O(mn) TRSM that follows.
template <typename T>
bool diag_is_nonzero(int64_t n, const T* R, int64_t ldr) {
    for (int64_t i = 0; i < n; ++i)
        if (R[i + i * ldr] == (T)0.0) return false;
    return true;
}

/// Returns true if no entry of the m-by-n matrix A is an Inf or a NaN.
/// With m = 1 and lda = ldr + 1 it checks the diagonal of an n-by-n R.
template <typename T>
bool all_finite(int64_t m, int64_t n, const T* A, int64_t lda) {
    for (int64_t j = 0; j < n; ++j)
        for (int64_t i = 0; i < m; ++i)
            if (!std::isfinite(A[i + j * lda])) return false;
    return true;
}

/// One step of incremental condition estimation, as LAPACK's xLAIC1: for a unit x with ||L x||_2 = sest, L lower
/// triangular, returns sestpr and sets s and c, with s^2 + c^2 = 1, so that ||Lhat [s x; c]||_2 = sestpr is the
/// largest (largest = true) or smallest such norm, for Lhat = [L 0; w' gamma] and alpha = w' x.
template <typename T>
T ice_step(bool largest, T sest, T alpha, T gamma, T& s, T& c) {
    // [s; c] is a unit eigenvector of [sest^2 + alpha^2, alpha gamma; alpha gamma, gamma^2], and sestpr^2 its
    // eigenvalue; sest, alpha and gamma are scaled by mu, the largest of their magnitudes.
    T mu = std::max(sest, std::max(std::abs(alpha), std::abs(gamma)));
    if (mu == 0) {
        s = 0;
        c = 1;
        return 0;
    }
    T a = sest / mu, al = alpha / mu, g = gamma / mu;
    T d1 = a * a + al * al, d2 = g * g, b = al * g;
    T l_max = (d1 + d2) / 2 + std::hypot((d1 - d2) / 2, b);
    // The smallest eigenvalue is det / l_max = (a g)^2 / l_max, which avoids cancellation.
    T l = largest ? l_max : (a * g) * (a * g) / l_max;
    T sestpr = largest ? mu * std::sqrt(l_max) : mu * a * std::abs(g) / std::sqrt(l_max);
    // Two forms of the eigenvector; the longer is the more accurate. Both vanish only for a multiple of I.
    T s1 = b, c1 = l - d1, s2 = l - d2, c2 = b;
    T n1 = std::hypot(s1, c1), n2 = std::hypot(s2, c2);
    if (n1 >= n2 && n1 > 0) {
        s = s1 / n1;
        c = c1 / n1;
    } else if (n2 > 0) {
        s = s2 / n2;
        c = c2 / n2;
    } else {
        s = 1;
        c = 0;
    }
    return sestpr;
}

/// CQRRPT's and CQRRPT_GPU's rank after potrf returned info (failed column, 1-based; 0 is success, rank k) on the
/// upper-triangular Cholesky factor R: b - 1 for the largest b, from 2 to info - 1, whose leading b-by-b block has
/// an incremental 2-norm condition estimate of at most sqrt(tol / u) (b = 2 is not tested), capped at info - 1.
/// Reads only the leading (info - 1)-by-(info - 1) block of R, which may be all that R holds.
template <typename T>
int64_t cholqr_failure_rank(int64_t k, const T* R, int64_t ldr, int64_t info, T tol) {
    if (info <= 0)
        return k;
    // Q loses orthogonality like u * cond(R)^2.
    T cond_threshold = std::sqrt(tol / std::numeric_limits<T>::epsilon());
    int64_t done = info - 1;
    int64_t b = 2;
    if (done > 2) {
        // Incremental estimates of the extreme singular values of the leading blocks, with their approximate
        // singular vectors (of the blocks' transposes): in exact arithmetic, the condition estimate is nondecreasing
        // in the order and at most the true condition number. O(done^2) in all.
        T* x_max = new T[2 * done];
        T* x_min = x_max + done;
        x_max[0] = x_min[0] = 1;
        T s_max = std::abs(R[0]);
        T s_min = s_max;
        for (int64_t j = 1; j < done; ++j) {
            const T* w = &R[j * ldr];
            T alpha_max = blas::dot(j, x_max, 1, w, 1);
            T alpha_min = blas::dot(j, x_min, 1, w, 1);
            T s1, c1, s2, c2;
            s_max = ice_step(true, s_max, alpha_max, R[j + j * ldr], s1, c1);
            s_min = ice_step(false, s_min, alpha_min, R[j + j * ldr], s2, c2);
            blas::scal(j, s1, x_max, 1);
            blas::scal(j, s2, x_min, 1);
            x_max[j] = c1;
            x_min[j] = c2;
            // Blocks from order 3 on; a NaN estimate fails.
            if (j >= 2) {
                if (!(s_max <= cond_threshold * s_min))
                    break;
                b = j + 1;
            }
        }
        delete[] x_max;
    }
    // One column of margin below the largest passing block; the cap drops the failed column for info = 1.
    return std::min<int64_t>(b - 1, info - 1);
}

/// Positions columns of A in accordance with the 1-based permutation idx
/// (GEQP3 style, full length n): on exit, column i of A holds what was
/// column idx[i] - 1. The first k columns are the caller's contract;
/// k <= n is enforced. Delegates to LAPACK's LAPMT (forward pass), which
/// uses in-place cycle-following: no per-step search, no copy of the
/// pivot vector. LAPMT uses idx as sign-marking scratch internally and
/// restores it on exit.
template <typename T>
void col_swap(
    int64_t m,
    int64_t n,
    int64_t k,
    T* A,
    int64_t lda,
    int64_t* idx
) {
    if(k > n)
        throw std::runtime_error("Invalid rank parameter.");

    lapack::lapmt(true, m, n, A, lda, idx);
}

/// A version of the above function to be used on a vector of integers.
/// LAPMT itself only handles real matrices, so this overload implements
/// the same forward cycle-following directly; idx serves as sign-marking
/// scratch internally and is restored on exit. Unlike the matrix overload,
/// idx here is a 1-based permutation of 1..k (not 1..n), and entries of A
/// beyond the first k are left untouched; the GPU counterpart
/// (vec_ell_swap_gpu) and its subvector use in the tests rely on exactly
/// this prefix-only contract.
inline void col_swap(
    int64_t n,
    int64_t k,
    int64_t* A,
    int64_t* idx
) {
    if(k > n)
        throw std::runtime_error("Incorrect rank parameter.");

    for (int64_t i = 0; i < k; ++i) {
        if (idx[i] < 0)
            continue;
        int64_t j = i;
        while (true) {
            int64_t src = idx[j] - 1;
            idx[j] = -idx[j];
            if (src == i)
                break;
            std::swap(A[j], A[src]);
            j = src;
        }
    }
    for (int64_t i = 0; i < k; ++i)
        idx[i] = std::abs(idx[i]);
}

/// Grow a caller-owned new[] output buffer without preserving its contents.
/// Allocate first so a failure leaves the caller's pointer and capacity valid.
template <typename T>
void upsize(T*& buf, int64_t& capacity, int64_t needed) {
    randlapack_require(needed >= 0 && capacity >= 0);
    randlapack_require(buf != nullptr || capacity == 0);
    if (needed > capacity) {
        auto replacement = make_buffer<T>(needed);
        delete[] buf;
        buf = replacement.release();
        capacity = needed;
    }
}

/// Checks if the given size is larger than available. 
/// If so, resizes the vector.
template <typename T>
T* upsize(
    int64_t target_sz,
    std::vector<T> &A
) {
    if ((int64_t) A.size() < target_sz)
        A.resize(target_sz, 0);

    return A.data();
}

/// Uses recursion to find the rank of the matrix pointed to by A_dat.
/// Does so by attempting to find the smallest k such that 
/// ||A[k:, k:]||_F <= tau_trunk * ||A||.
/// ||A|| can be either 2 or Fro.
/// Finding such k is done via binary search in range [1, n], which is 
/// controlled by ||A[k:, k:]||_F (<)(>) tau_trunk * ||A||. 
/// We first attempt to find k that results in an expression closest to 
/// ||A[k:, k:]||_F == tau_trunk * ||A|| and then ensure that ||A[k:, k:]||_F
/// is not smaller than tau_trunk * ||A|| to avoid rank underestimation.
template <typename T>
int64_t rank_search_binary(
    int64_t lo,
    int64_t hi,
    int64_t k,
    int64_t n,
    T norm_A,
    T tau_trunc,
    T const* A_dat
) {
    T norm_R_sub = lapack::lange(Norm::Fro, n - k, n, &A_dat[k * n], n - k);

    if(((k - lo) / 2) == 0) {
        // Need to make sure we are not underestimating rank
        while(norm_R_sub > tau_trunc * norm_A)
        {
            ++k;
            norm_R_sub = lapack::lange(Norm::Fro, n - k, n, &A_dat[k * n], n - k);
        }
        return k;
    } else if (norm_R_sub > tau_trunc * norm_A) {
        // k is larger
        k = rank_search_binary(k, hi, k + ((k - lo) / 2), n, norm_A, tau_trunc, A_dat);
    } else { //(norm_R_sub < tau_trunc * norm_A) {
        // k is smaller
        k = rank_search_binary(lo, k, lo + ((k - lo) / 2), n, norm_A, tau_trunc, A_dat);
    }
    return k;
}

/// Normalizes columns of a given matrix, writes the result into a buffer
template <typename T>
void normc(
    int64_t m,
    int64_t n,
    const std::vector<T> &A,
    std::vector<T> &A_norm
) {
    util::upsize(m * n, A_norm);

    T col_nrm = 0.0;
    for(int i = 0; i < n; ++i) {
        col_nrm = blas::nrm2(m, &A[m * i], 1);
        if(col_nrm != 0) {
            for (int j = 0; j < m; ++j) {
                A_norm[m * i + j] = A[m * i + j] / col_nrm;
            }
        }
    }
}


/**
 * In-place transpose of square matrix of order n, with leading dimension n.
 * Turns out that "layout" doesn't matter here.
*/
template <typename T>
void transpose_square(T* H, int64_t n) {
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            T val_ij = H[i + j*n];
            T val_ji = H[j + i*n];
            H[i + j*n] = val_ji;
            H[j + i*n] = val_ij;
        }
    }
    return;
}

/**
 * 
*/
template <typename T>
void eat_lda_slack(
    T* buff,
    int64_t vec_len,
    int64_t num_vecs,
    int64_t inter_vec_stride
) {
    if (vec_len == inter_vec_stride)
        return;
    T* work = new T[vec_len]{};
    for (int i = 0; i < num_vecs; ++i) {
        blas::copy(vec_len, &buff[i*inter_vec_stride], 1, work, 1);
        blas::copy(vec_len, work, 1, &buff[i*vec_len], 1);
    }
    delete [] work;
}

// Perform an explicit transposition of a given matrix, 
// write the transpose into a buffer.
// WARNING: OMP parallelism occasionally tanks the performance.
template <typename T>
void transposition(
    int64_t m,
    int64_t n,
    const T* A,
    int64_t lda,
    T* AT,
    int64_t ldat,
    int copy_upper_triangle
) {
    if (copy_upper_triangle) {
        // Only transposing the upper-triangular portion of the original
        #pragma omp parallel for
        for(int i = 0; i < n; ++i)
            blas::copy(i + 1, &A[i * lda], 1, &AT[i], ldat);
    } else {
        #pragma omp parallel for
        for(int i = 0; i < n; ++i)
            blas::copy(m, &A[i * lda], 1, &AT[i], ldat);
    }
}

// Custom implementation of orhr_col.
// Allows to choose whether to output T or tau.
template <typename T>
void rl_orhr_col(
    int64_t m,
    int64_t n,
    T* A,
    int64_t lda,
    T* T_dat,
    T* D,
    bool output_tau
) {
    // We assume that the space for S, D has ben pre-allocated
    T buf = 0;

    int i;
    for(i = 0; i < n; ++i) {
        // S(i, i) = − sgn(Q(i, i)); = 1 if Q(i, i) == 0
        buf = A[i * lda + i];
        buf == 0 ? D[i] = 1 : D[i] = -((T(0) < buf) - (buf < T(0)));
        A[i * lda + i] -= D[i];
        // Scale ith column if L by diagonal element
        blas::scal(m - (i + 1), 1 / A[i * (lda + 1)], &A[(lda + 1) * i + 1], 1);
        // Perform Schur compliment update
        // A(i+1:m, i+1:n) = A(i+1:m, i+1:n) - (A(i+1:m, i) * A(i, i+1:n))
        blas::ger(Layout::ColMajor, m - (i + 1), n - (i + 1), (T) -1.0, &A[(lda + 1) * i + 1], 1, &A[lda * (i + 1) + i], m, &A[(lda + 1) * (i + 1)], lda);	
    }

    if(output_tau) {
        // In this case, we are assuming that T_dat stores a vector tau of length n.
        blas::copy(n, A, lda + 1, T_dat, 1);
        #pragma omp parallel for
        for(i = 0; i < n; ++i)
            T_dat[i] *= -D[i];
    } else {
        // In this case, we are assuming that T_dat stores matrix T of size n by n.
        // Fing T = -R * diag(D) * Q_11^{-T}
        lapack::lacpy(MatrixType::Upper, n, n, A, lda, T_dat, n);
        for(i = 0; i < n; ++i) {
            blas::scal(i + 1, -D[i], &T_dat[n * i], 1);
        }
        blas::trsm(Layout::ColMajor, Side::Right, Uplo::Lower, Op::Trans, Diag::Unit, n, n, (T) 1.0, A, lda, T_dat, n);	
    }
}

template <typename T>
// Function returns current date and time
std::string get_current_date_time() {
    // Get the current time
    std::time_t now = std::time(nullptr);
    // Convert to local time
    std::tm* localTime = std::localtime(&now);

    // Create a string stream to format the date and time
    std::ostringstream dateTimeStream;
    dateTimeStream << std::setw(4) << std::setfill('0') << (1900 + localTime->tm_year) << "_"  // Year
                   << std::setw(2) << std::setfill('0') << (localTime->tm_mon + 1) << "_"      // Month
                   << std::setw(2) << std::setfill('0') << localTime->tm_mday << "_"           // Day
                   << std::setw(2) << std::setfill('0') << localTime->tm_hour << "_"           // Hour
                   << std::setw(2) << std::setfill('0') << localTime->tm_min << "_"            // Minute
                   << std::setw(2) << std::setfill('0') << localTime->tm_sec;                  // Second

    return dateTimeStream.str();
}

/// Find the condition number of a given matrix A.
template <typename T>
T cond_num_check(
    int64_t m,
    int64_t n,
    const T* A,
    bool verbose
) {
    T* A_cpy = new T[m * n]();
    T* s     = new T[n]();

    lapack::lacpy(MatrixType::General, m, n, A, m, A_cpy, m);
    lapack::gesdd(Job::NoVec, m, n, A_cpy, m, s, NULL, m, NULL, n);

    T cond_num = (s[n - 1] == 0) ? std::numeric_limits<T>::infinity() : s[0] / s[n - 1];

    if (verbose)
        std::cout << "CONDITION NUMBER: " << std::fixed << cond_num << "\n";

    delete[] A_cpy;
    delete[] s;

    return cond_num;
}

/// Return the smallest leading width r whose trailing square block has Frobenius
/// norm at most tau * norm_A, or k if no r < k satisfies the comparison.
///
/// Rii is a real k-by-k block in column-major storage, with ldr >= k. The entire
/// trailing square is read, so triangular inputs must have their unused triangle
/// explicitly zeroed. k must be nonnegative; k == 0 returns zero without reading Rii.
/// norm_A and tau are caller-supplied, finite, nonnegative scale and tolerance.
///
/// This is a truncation criterion for a leading block, not an SVD rank estimate
/// or a bound on the conditioning of the retained columns. Norms are accumulated
/// as sums of squares in T without rescaling; extreme magnitudes can overflow or
/// underflow.
template <typename T>
int64_t block_numerical_rank(int64_t k, const T* Rii, int64_t ldr, T norm_A, T tau) {
    const T thresh = tau * norm_A;
    for (int64_t r = 0; r < k; ++r) {
        T acc = 0;
        for (int64_t j = r; j < k; ++j) {
            for (int64_t i = r; i < k; ++i) {
                const T v = Rii[i + j * ldr];
                acc += v * v;
            }
        }
        if (std::sqrt(acc) <= thresh)
            return r;
    }
    return k;
}

// Computes the numerical rank of a given matrix
template <typename T>
int64_t rank_check(
    int64_t m,
    int64_t n,
    const T* A
) {
    T* A_cpy = new T[m * n]();
    T* s     = new T[n]();

    lapack::lacpy(MatrixType::General, m, n, A, m, A_cpy, m);
    lapack::gesdd(Job::NoVec, m, n, A_cpy, m, s, NULL, m, NULL, n);

    // s is non-increasing, so the first index at or below the threshold is the rank:
    // s[0..i-1] are the i retained values.
    int64_t rank = n;
    for (int64_t i = 0; i < n; ++i) {
        if (s[i] <= 5 * std::numeric_limits<T>::epsilon() * s[0]) {
            rank = i;
            break;
        }
    }

    delete[] A_cpy;
    delete[] s;

    return rank;
}

/// Checks whether matrix A has orthonormal columns.
///
/// Measures orthogonality loss by computing the Frobenius norm of (A^T * A - I).
/// For a matrix with perfectly orthonormal columns, this quantity is zero.
///
/// @param[in] m - Number of rows in A
/// @param[in] k - Number of columns in A
/// @param[in] A - Column-major m x k matrix to check
/// @param[in] verbose - If true, prints the orthogonality error
///
/// @return true if orthogonality loss exceeds threshold (columns are NOT orthonormal),
///         false if columns are approximately orthonormal
///
/// The threshold is precision-dependent:
///   - double (T=double): 1e-10
///   - float  (T=float):  1e-2
///
template <typename T>
bool orthogonality_check(
    int64_t m,
    int64_t k,
    T* A,
    bool verbose
) {
    T* A_gram  = new T[k * k]();

    // Compute A^T * A (only upper triangle, but lange reads full matrix)
    blas::syrk(Layout::ColMajor, Uplo::Upper, Op::Trans, k, m, (T)1.0, A, m, (T)0.0, A_gram, k);

    // Subtract identity: A^T * A - I
    for (int i = 0; i < k; ++i) {
        A_gram[i * k + i] -= (T)1.0;
    }

    // Compute ||A^T * A - I||_F
    T orth_err = lapack::lange(Norm::Fro, k, k, A_gram, k);

    if (verbose) {
        std::cout << "Q ERROR:   " << std::scientific << orth_err << "\n\n";
    }

    // Precision-dependent tolerance
    constexpr T tol = (sizeof(T) == sizeof(double)) ? (T)1.0e-10 : (T)1.0e-2;

    delete[] A_gram;
    return orth_err / sqrt(k) > tol;
}

/// Estimates the spectral norm (largest singular value) of matrix A using power iteration.
///
/// Uses p iterations of power method on A^T A to find its dominant eigenvalue λ_max.
/// Since eigenvalues of A^T A are squared singular values of A, we have:
///     ||A||_2 = σ_max(A) = √λ_max(A^T A)
///
/// @param[in] m - Number of rows in A
/// @param[in] n - Number of columns in A
/// @param[in] A_dat - Column-major m x n matrix
/// @param[in] p - Number of power iterations (more iterations = better accuracy)
/// @param[in,out] state - RNG state for random starting vector
///
/// @return Estimate of ||A||_2
///
template <typename T, typename RNG>
T estimate_spectral_norm(
    int64_t m,
    int64_t n,
    T const* A_dat,
    int p,
    RandBLAS::RNGState<RNG>& state
) {
    std::vector<T> v(n, 0.0);   // Current iterate (length n)
    std::vector<T> Av(m, 0.0);  // A * v (length m)

    // Initialize v with random starting vector
    RandBLAS::DenseDist DV(n, 1);
    state = RandBLAS::fill_dense(DV, v.data(), state);

    // Power iteration on A^T A:
    //   v_{k+1} = (A^T A) v_k / ||(A^T A) v_k||
    //
    // After convergence, ||v|| ≈ λ_max(A^T A) = σ_max(A)^2
    // We defer normalization by tracking prev_norm_inv to avoid redundant nrm2 calls.
    T prev_norm_inv = 1.0;
    for (int i = 0; i < p; ++i) {
        // Av = A * v
        gemv(Layout::ColMajor, Op::NoTrans, m, n, 1.0, A_dat, m, v.data(), 1, 0.0, Av.data(), 1);
        // v = (1/||v_prev||) * A^T * Av = (1/||v_prev||) * (A^T A) * v_prev
        gemv(Layout::ColMajor, Op::Trans, m, n, prev_norm_inv, A_dat, m, Av.data(), 1, 0.0, v.data(), 1);
        prev_norm_inv = 1.0 / blas::nrm2(n, v.data(), 1);
    }

    // ||v|| ≈ λ_max(A^T A), so σ_max(A) ≈ √||v||
    return std::sqrt(blas::nrm2(n, v.data(), 1));
}

/// Convert any sparse matrix (COO, CSR, or CSC) to dense format.
///
/// This is a convenience wrapper that dispatches to the appropriate RandBLAS
/// conversion function based on the sparse matrix type.
///
/// @param sp_mat - Sparse matrix (COO, CSR, or CSC format)
/// @param layout - Memory layout for dense output (ColMajor or RowMajor)
/// @param dense_mat - Output dense matrix (pre-allocated; every entry is written)
template <RandBLAS::sparse_data::SparseMatrix SpMat, typename T = typename SpMat::scalar_t>
void sparse_to_dense(
    const SpMat &sp_mat,
    blas::Layout layout,
    T *dense_mat
) {
    using sint_t = typename SpMat::index_t;

    constexpr bool is_coo = std::is_same_v<SpMat, RandBLAS::sparse_data::COOMatrix<T, sint_t>>;
    constexpr bool is_csr = std::is_same_v<SpMat, RandBLAS::sparse_data::CSRMatrix<T, sint_t>>;
    constexpr bool is_csc = std::is_same_v<SpMat, RandBLAS::sparse_data::CSCMatrix<T, sint_t>>;

    if constexpr (is_coo) {
        RandBLAS::sparse_data::coo::coo_to_dense(sp_mat, layout, dense_mat);
    } else if constexpr (is_csr) {
        RandBLAS::sparse_data::csr::csr_to_dense(sp_mat, layout, dense_mat);
    } else if constexpr (is_csc) {
        RandBLAS::sparse_data::csc::csc_to_dense(sp_mat, layout, dense_mat);
    } else {
        static_assert(is_coo || is_csr || is_csc, "Unsupported sparse matrix type");
    }
}

/// Convert a sparse matrix to dense; an alias for sparse_to_dense().
///
/// Only a COO matrix has its duplicate (row, col) entries summed (coo_to_dense adds them); for
/// CSR and CSC, csr_to_dense and csc_to_dense assign each entry, so the last duplicate wins.
template <RandBLAS::sparse_data::SparseMatrix SpMat, typename T = typename SpMat::scalar_t>
void sparse_to_dense_summing_duplicates(
    const SpMat &sp_mat,
    blas::Layout layout,
    T *dense_mat
) {
    sparse_to_dense(sp_mat, layout, dense_mat);
}

/// Symmetrize A in place by AVERAGING with its transpose:
///   A := (A + A^T) / 2,    n x n column-major, leading dim lda.
///
/// This is deliberately NOT the same operation as `RandBLAS::symmetrize`,
/// which REFLECTS one triangle onto the other (copy upper->lower or vice
/// versa per a Uplo argument). Use this averaging variant when BOTH
/// triangles carry independent, meaningful floating-point error and you want
/// the symmetric part rather than to trust a single triangle. Two such cases
/// here: the Nystrom Gram G = Omega^T Y (theoretically symmetric, but the two
/// triangles differ at the ~eps level after the GEMM) and the block
/// Lanczos-FA block A_step = Q_step^T A Q_step before syevd. When you instead
/// just need to populate a missing triangle, prefer RandBLAS::symmetrize.
template <typename T>
void symmetrize(int64_t n, T* A, int64_t lda) {
    for (int64_t j = 0; j < n; ++j) {
        for (int64_t i = j + 1; i < n; ++i) {
            T avg = std::midpoint(A[i + j * lda], A[j + i * lda]);
            A[i + j * lda] = avg;
            A[j + i * lda] = avg;
        }
    }
}

/// Shared certificate-check cadence for the adaptive Lanczos-QFA oracles
/// (scalar LanczosQFA and BlockLanczosQFA — single-sourced so the two cannot
/// drift). Each check at depth t costs eigensolves of size O(t) (scalar) or
/// O(t*s) (block) and zero matvecs, so checking every step is O(d^4)-class
/// work over a run and dominates at large depth.
///
///   check_every == 1 (default): geometric ladder — every depth through 8,
///     then approximately every 1.5x (checks at 9, 12, 18, 27, 42, 63, 93,
///     141, ...). The bracket closes monotonically, so the ladder overshoots
///     the true stopping depth by at most ~1.5x while keeping certificate
///     cost O(d^3)-class.
///   check_every > 1: plain fixed stride (check when t % check_every == 0).
///   check_every <= 0: invalid; callers validate and reject.
inline bool qfa_check_due(int64_t t, int64_t check_every) {
    if (check_every > 1) return (t % check_every) == 0;
    if (t <= 8) return true;
    int64_t step = 2;
    while (step * 3 / 2 < t) step = step * 3 / 2;
    return (t % std::max<int64_t>(1, step / 2)) == 0;
}

} // end namespace util

namespace RandLAPACK {

/// Rows of a d_factor * n sketch, as CQRRT, CQRRTO_linops and Blendenpik_linops form them: the
/// product rounded in T, truncated, at least n. Throws if the product is negative, not finite,
/// or does not fit in int64_t.
template <typename T>
inline int64_t cqrrt_sketch_rows(T d_factor, int64_t n) {
    T prod = d_factor * (T)n;
    // (T)INT64_MAX rounds to 2^63 in float and double, so this is the exact bound.
    randlapack_require(prod >= T(0) && prod < (T)std::numeric_limits<int64_t>::max())
        << "d_factor * n = " << prod << " (d_factor=" << d_factor << ", n=" << n
        << ") is negative or does not fit in int64_t";
    int64_t d = (int64_t)prod;
    if (d < n) d = n;   // the product rounds below n in float for n > 2^24
    return d;
}

} // namespace RandLAPACK
