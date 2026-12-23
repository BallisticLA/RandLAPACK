// Testing utilities for RandLAPACK tests
//
// This header provides helper functions for verifying correctness of linear
// operator implementations and QR factorizations, and the data and error
// metrics shared by the QR driver tests. It is not part of the public
// RandLAPACK API and should only be used in test code.
//
// Note: Most of these utilities exist in the RandBLAS tests/ folder as well
// but are not packaged with a RandBLAS installation. Once RandBLAS exposes
// official verification utilities, these should be replaced accordingly.
// See: https://github.com/BallisticLA/RandLAPACK/issues/121

#pragma once

#include "rl_exceptions.hh"
#include <blas.hh>
#include <lapack.hh>
#include <RandBLAS.hh>
#include <RandLAPACK.hh>
#include <algorithm>
#include <vector>
#include <fstream>
#include <string>
#include <iomanip>
#include <stdexcept>
#include <cmath>
#include <functional>
#include <concepts>
#include <utility>

namespace RandLAPACK {
namespace testing {

// ============================================================================
// Matrix Generation Helpers
// ============================================================================

/// Generate a random dense matrix with the specified layout.
template <typename T>
::std::vector<T> generate_dense_matrix(
    int64_t rows,
    int64_t cols,
    ::blas::Layout layout,
    ::RandBLAS::RNGState<>& state
) {
    ::std::vector<T> mat(rows * cols);
    ::RandBLAS::DenseDist D(rows, cols);
    state = ::RandBLAS::fill_dense_unpacked(layout, D, rows, cols, 0, 0, mat.data(), state);
    return mat;
}

// ============================================================================
// Dimension Calculation Helpers
// ============================================================================

/// Dimensions and leading dimensions for a linear operator multiplication.
struct MatmulDimensions {
    int64_t rows_A, cols_A;  // Operator matrix dimensions
    int64_t rows_B, cols_B;  // Input matrix dimensions
    int64_t lda, ldb, ldc;   // Leading dimensions
};

/// Calculate all dimensions for a linear operator multiplication.
/// Handles both Side::Left (C = op(A)*op(B)) and Side::Right (C = op(B)*op(A)).
template <typename T>
MatmulDimensions calculate_dimensions(
    ::blas::Side side,
    ::blas::Layout layout,
    ::blas::Op trans_A,
    ::blas::Op trans_B,
    int64_t m,
    int64_t n,
    int64_t k
) {
    MatmulDimensions dims;

    if (side == ::blas::Side::Left) {
        // A is the operator (m × k), B is the input (k × n)
        auto [ra, ca] = ::RandBLAS::dims_before_op(m, k, trans_A);
        auto [rb, cb] = ::RandBLAS::dims_before_op(k, n, trans_B);
        dims.rows_A = ra; dims.cols_A = ca;
        dims.rows_B = rb; dims.cols_B = cb;
    } else {
        // A is the operator (k × n), B is the input (m × k)
        auto [ra, ca] = ::RandBLAS::dims_before_op(k, n, trans_A);
        auto [rb, cb] = ::RandBLAS::dims_before_op(m, k, trans_B);
        dims.rows_A = ra; dims.cols_A = ca;
        dims.rows_B = rb; dims.cols_B = cb;
    }

    if (layout == ::blas::Layout::ColMajor) {
        dims.lda = dims.rows_A;
        dims.ldb = dims.rows_B;
        dims.ldc = m;
    } else {
        dims.lda = dims.cols_A;
        dims.ldb = dims.cols_B;
        dims.ldc = n;
    }

    return dims;
}

// ============================================================================
// Reference Computation Helpers
// ============================================================================

/// Compute a GEMM reference result.
/// Side::Left:  C = alpha * op(A) * op(B) + beta * C
/// Side::Right: C = alpha * op(B) * op(A) + beta * C
template <typename T>
void sided_gemm(
    ::blas::Side side,
    ::blas::Layout layout,
    ::blas::Op trans_A,
    ::blas::Op trans_B,
    int64_t m,
    int64_t n,
    int64_t k,
    T alpha,
    const T* A,
    int64_t lda,
    const T* B,
    int64_t ldb,
    T beta,
    T* C,
    int64_t ldc
) {
    if (side == ::blas::Side::Left) {
        ::blas::gemm(layout, trans_A, trans_B, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    } else {
        ::blas::gemm(layout, trans_B, trans_A, m, n, k, alpha, B, ldb, A, lda, beta, C, ldc);
    }
}

// ============================================================================
// Layout Conversion Helper
// ============================================================================

/// Convert matrix layout in-place between ColMajor and RowMajor.
template <typename T>
void convert_layout_inplace(
    ::std::vector<T>& mat,
    int64_t rows,
    int64_t cols,
    ::blas::Layout from_layout,
    ::blas::Layout to_layout
) {
    if (from_layout == to_layout) return;

    ::std::vector<T> temp = mat;
    if (from_layout == ::blas::Layout::ColMajor && to_layout == ::blas::Layout::RowMajor) {
        for (int64_t i = 0; i < rows; ++i)
            for (int64_t j = 0; j < cols; ++j)
                mat[j + i * cols] = temp[i + j * rows];
    } else {
        for (int64_t i = 0; i < rows; ++i)
            for (int64_t j = 0; j < cols; ++j)
                mat[i + j * rows] = temp[j + i * cols];
    }
}

// ============================================================================
// Test Data Initialization
// ============================================================================

/// Initialize output buffers with random data for beta != 0 tests.
template <typename T>
void initialize_test_buffers(::std::vector<T>& C_test, ::std::vector<T>& C_reference) {
    int64_t len = static_cast<int64_t>(C_test.size());
    ::RandBLAS::DenseDist D(len, 1);
    ::RandBLAS::RNGState<> seed(42);
    ::RandBLAS::fill_dense(D, C_test.data(), seed);
    C_reference = C_test;
}

// ============================================================================
// Linear Operator Materialization and Analysis
// ============================================================================

/// Materialize a linear operator into a dense column-major matrix via
/// RandLAPACK::materialize, which dispatches on the operator type. CompositeOperator
/// materializes from its operands, and an operator that provides materialize_cols
/// (DenseLinOp and SparseLinOp among them) through it; anything else goes through
/// the generic fallback, A_dense = A_linop * I.
///
/// WARNING: the generic fallback materializes through operator(), so for the
/// types that take it this function cannot be used to test operator() itself
/// (circular reasoning); use it only where operator() is assumed correct.
template <typename T, typename LinOp>
void materialize_linop(LinOp& A_linop, T* A_dense) {
    int64_t m = A_linop.n_rows;
    int64_t n = A_linop.n_cols;
    std::fill(A_dense, A_dense + m * n, (T)0.0);
    ::RandLAPACK::materialize(A_linop, m, n, A_dense, m);
}

/// Forwards every product the borrowed operator has (Side and sketch overloads included) and
/// hides its materialize_cols, so a caller that would copy the operator's columns applies it to
/// identity columns instead. A call the operator does not accept is not accepted either.
template <typename LinOp>
struct ProductsOnly {
    using scalar_t = typename LinOp::scalar_t;
    const int64_t n_rows;
    const int64_t n_cols;
    LinOp& op;
    explicit ProductsOnly(LinOp& A) : n_rows(A.n_rows), n_cols(A.n_cols), op(A) {}
    template <typename... Args>
        requires std::invocable<LinOp&, Args...>
    void operator()(Args&&... args) { op(std::forward<Args>(args)...); }
};

/// Compute singular values of a dense column-major matrix via gesdd.
/// Note: input matrix is destroyed on output.
template <typename T>
::std::vector<T> compute_singular_values(T* A_dense, int64_t m, int64_t n) {
    ::std::vector<T> sigma(n);
    int64_t info = ::lapack::gesdd(::lapack::Job::NoVec,
                    m, n, A_dense, m, sigma.data(),
                    nullptr, 1, nullptr, 1);
    randlapack_require(info == 0) << "LAPACK call returned info=" << info << " (expected 0)";
    return sigma;
}

/// ||a - b||_F / ||b||_F over n entries, accumulated in double; ||a - b||_F when b is zero.
template <typename T>
double rel_fro_error(const T* a, const T* b, int64_t n) {
    double err = 0.0, ref = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double d = (double)a[i] - (double)b[i];
        err += d * d;
        ref += (double)b[i] * (double)b[i];
    }
    return (ref > 0) ? ::std::sqrt(err / ref) : ::std::sqrt(err);
}

// ============================================================================
// QR Factorization Verification
// ============================================================================

/// Verify a QR factorization: checks both factorization accuracy and
/// orthogonality of Q.  All matrices are column-major with leading
/// dimension equal to their row count (except R, whose leading dimension
/// is ldr).
///
/// Returns {factorization_error, orthogonality_error} where:
///   factorization_error = ||A - Q*R||_F / ||A||_F
///   orthogonality_error = ||Q^T Q - I||_F / sqrt(n)
template <typename T>
::std::pair<T, T> verify_qr(const T* A, const T* Q, const T* R,
                              int64_t m, int64_t n, int64_t ldr) {
    // ||A - Q*R|| / ||A||: residual = Q*R - A via gemm with beta=-1 on A copy.
    T* residual = new T[m * n];
    ::lapack::lacpy(::lapack::MatrixType::General, m, n, A, m, residual, m);
    ::blas::gemm(::blas::Layout::ColMajor, ::blas::Op::NoTrans, ::blas::Op::NoTrans,
                 m, n, n, (T)1.0, Q, m, R, ldr, (T)-1.0, residual, m);
    T norm_AQR = ::lapack::lange(::lapack::Norm::Fro, m, n, residual, m);
    T norm_A   = ::lapack::lange(::lapack::Norm::Fro, m, n, A, m);
    delete[] residual;

    // ||Q^T Q - I|| / sqrt(n)
    T* GmI = new T[n * n];
    RandLAPACK::util::eye(n, n, GmI);
    ::blas::syrk(::blas::Layout::ColMajor, ::blas::Uplo::Upper, ::blas::Op::Trans,
                 n, m, (T)1.0, Q, m, (T)-1.0, GmI, n);
    T norm_orth = ::lapack::lansy(::lapack::Norm::Fro, ::blas::Uplo::Upper, n, GmI, n);
    delete[] GmI;

    return {norm_AQR / norm_A, norm_orth / ::std::sqrt((T)n)};
}

/// Verify an R-factor only (when Q is not explicitly available).
/// Recovers Q = A * R^{-1} via TRSM, then checks both metrics.
template <typename T>
::std::pair<T, T> verify_R_factor(const T* A_data, int64_t m, int64_t n,
                                    const T* R, int64_t ldr) {
    T* Q = new T[m * n];
    ::lapack::lacpy(::lapack::MatrixType::General, m, n, A_data, m, Q, m);
    ::blas::trsm(::blas::Layout::ColMajor, ::blas::Side::Right, ::blas::Uplo::Upper,
                 ::blas::Op::NoTrans, ::blas::Diag::NonUnit, m, n, (T)1.0, R, ldr, Q, m);
    auto result = verify_qr(A_data, Q, R, m, n, ldr);
    delete[] Q;
    return result;
}

// ============================================================================
// Orthogonality Measurement
// ============================================================================

/// Compute the orthogonality error of a column-major Q factor:
///   ||Q^T Q - I||_F / sqrt(n)
///
/// Cost: O(mn^2) via syrk (exploits symmetry of Q^T Q).
/// This is the same metric reported by verify_qr, but standalone:
/// no A or R required.
template <typename T>
T orthogonality_error(const T* Q, int64_t m, int64_t n) {
    T* GmI = new T[n * n];
    ::RandLAPACK::util::eye(n, n, GmI);
    ::blas::syrk(::blas::Layout::ColMajor, ::blas::Uplo::Upper, ::blas::Op::Trans,
                 n, m, (T)1.0, Q, m, (T)-1.0, GmI, n);
    T norm_orth = ::lapack::lansy(::lapack::Norm::Fro, ::blas::Uplo::Upper, n, GmI, n);
    delete[] GmI;
    return norm_orth / ::std::sqrt((T)n);
}

/// Find the longest prefix of k columns of Q (column-major, m x n) such that
/// the first k columns form an orthonormal set, i.e.
///   ||Q[:, :k]^T Q[:, :k] - I_k||_F / sqrt(k) <= tol
/// where tol = epsilon^0.75.
///
/// Returns k in [0, n]. Returns 0 if even the first column fails.
/// Useful for benchmarks that need to characterize partial orthogonality
/// failure (e.g. when CholQR breaks down partway through).
///
/// Cost: O(mn^2): computes G = Q^T Q once via syrk, then incrementally
/// checks ||G[1:k,1:k] - I_k||_F for each prefix k using the identity
///   ||G[1:k,1:k] - I_k||^2 = ||G[1:k-1,1:k-1] - I_{k-1}||^2
///                            + (G[k,k]-1)^2 + 2*sum_{j<k} G[j,k]^2
template <typename T>
int64_t max_orthonormal_cols(const T* Q, int64_t m, int64_t n) {
    T tol = ::std::pow(::std::numeric_limits<T>::epsilon(), (T)0.75);
    // Compute full Gram matrix G = Q^T Q (upper triangle) in O(mn^2).
    T* G = new T[n * n]();
    ::blas::syrk(::blas::Layout::ColMajor, ::blas::Uplo::Upper, ::blas::Op::Trans,
                 n, m, (T)1.0, Q, m, (T)0.0, G, n);
    // Incrementally check prefixes.
    T running_sq = (T)0.0;
    int64_t max_cols = 0;
    for (int64_t k = 0; k < n; ++k) {
        // Add contribution of column k: diagonal (G[k,k]-1)^2 + off-diag 2*sum G[j,k]^2
        T diag_err = G[k + k * n] - (T)1.0;
        running_sq += diag_err * diag_err;
        for (int64_t j = 0; j < k; ++j) {
            T off = G[j + k * n];  // upper triangle: G(j,k) where j < k
            running_sq += (T)2.0 * off * off;
        }
        T err_k = ::std::sqrt(running_sq) / ::std::sqrt((T)(k + 1));
        if (err_k <= tol)
            max_cols = k + 1;
        else
            break;
    }
    delete[] G;
    return max_cols;
}

// ============================================================================
// QR Driver Test Data and Error Metrics
// ============================================================================

/// Grows buf to at least needed entries, keeping its contents and zero-filling the rest.
template <typename T>
void grow(T*& buf, int64_t& buf_sz, int64_t needed) {
    if (needed <= buf_sz)
        return;
    T* new_buf = new T[needed]();
    ::std::copy(buf, buf + buf_sz, new_buf);
    delete[] buf;
    buf    = new_buf;
    buf_sz = needed;
}

/// Input and outputs of a QR driver test, allocated zeroed: A, J, an n x n R, two copies of A
/// for the error check, and a k x k buffer for Q'Q - I. CQRRPT and CQRRT overwrite A with Q.
template <typename T>
struct QR_test_data {
    int64_t row;
    int64_t col;
    int64_t rank;
    T*       A      = nullptr; int64_t A_sz      = 0;  // m x n
    T*       R      = nullptr; int64_t R_sz      = 0;  // n x n
    int64_t* J      = nullptr; int64_t J_sz      = 0;  // n
    T*       A_cpy1 = nullptr; int64_t A_cpy1_sz = 0;  // m x n
    T*       A_cpy2 = nullptr; int64_t A_cpy2_sz = 0;  // m x n
    T*       I_ref  = nullptr; int64_t I_ref_sz  = 0;  // k x k

    QR_test_data(int64_t m, int64_t n, int64_t k) : QR_test_data(m, n, k, n * n) {}

    QR_test_data(const QR_test_data&) = delete;
    QR_test_data& operator=(const QR_test_data&) = delete;

    ~QR_test_data() {
        delete[] A;
        delete[] R;
        delete[] J;
        delete[] A_cpy1;
        delete[] A_cpy2;
        delete[] I_ref;
    }

    protected:
    QR_test_data(int64_t m, int64_t n, int64_t k, int64_t R_size) :
    row(m),
    col(n),
    rank(k)
    {
        alloc(A, A_sz, m * n);
        alloc(R, R_sz, R_size);
        alloc(J, J_sz, n);
        alloc(A_cpy1, A_cpy1_sz, m * n);
        alloc(A_cpy2, A_cpy2_sz, m * n);
        alloc(I_ref, I_ref_sz, k * k);
    }

    template <typename U>
    static void alloc(U*& buf, int64_t& buf_sz, int64_t sz) {
        buf    = new U[sz]();
        buf_sz = sz;
    }
};

/// QR_test_data for drivers that return Householder reflectors in A and tau (BQRRP, HQRRP).
/// Adds tau and a Q that the test forms; R starts empty, and the test grows it to rank x n.
template <typename T>
struct QR_householder_test_data : QR_test_data<T> {
    T* Q   = nullptr; int64_t Q_sz   = 0;  // m x n
    T* tau = nullptr; int64_t tau_sz = 0;  // n

    QR_householder_test_data(int64_t m, int64_t n, int64_t k) : QR_test_data<T>(m, n, k, 0) {
        QR_test_data<T>::alloc(Q, Q_sz, m * n);
        QR_test_data<T>::alloc(tau, tau_sz, n);
    }

    ~QR_householder_test_data() {
        delete[] Q;
        delete[] tau;
    }
};

/// Copies A into A_cpy1 and A_cpy2 and sets norm_A = ||A||_F.
template <typename T>
void norm_and_copy_computational_helper(T &norm_A, QR_test_data<T> &all_data) {
    auto m = all_data.row;
    auto n = all_data.col;

    ::lapack::lacpy(::lapack::MatrixType::General, m, n, all_data.A, m, all_data.A_cpy1, m);
    ::lapack::lacpy(::lapack::MatrixType::General, m, n, all_data.A, m, all_data.A_cpy2, m);
    norm_A = ::lapack::lange(::lapack::Norm::Fro, m, n, all_data.A, m);
}

/// Unnormalized error metrics of a QR driver test; see qr_test_errors.
template <typename T>
struct QR_test_errors {
    T norm_AQR;      // ||A[:, J] - Q R||_F
    T max_col_norm;  // largest column norm of A[:, J] - Q R
    T col_norm_A;    // norm of that column of A[:, J]
    T norm_0;        // ||Q(:, 1:k)' Q(:, 1:k) - I||_F
};

/// Error metrics of A[:, J] = Q(:, 1:k) R(1:k, :), with Q m x k (leading dimension m) and R of
/// leading dimension ldr. Expects A[:, J] in A_cpy1, which the residual overwrites, and in A_cpy2.
template <typename T>
QR_test_errors<T> qr_test_errors(QR_test_data<T> &all_data, int64_t k, const T* Q, int64_t ldr) {
    auto m = all_data.row;
    auto n = all_data.col;

    grow(all_data.I_ref, all_data.I_ref_sz, k * k);
    ::RandLAPACK::util::eye(k, k, all_data.I_ref);

    T* A_dat           = all_data.A_cpy1;
    T const* A_cpy_dat = all_data.A_cpy2;
    T const* R_dat     = all_data.R;
    T* I_ref_dat       = all_data.I_ref;

    // Q' * Q - I
    ::blas::syrk(::blas::Layout::ColMajor, ::blas::Uplo::Upper, ::blas::Op::Trans, k, m, (T) 1.0, Q, m, (T) -1.0, I_ref_dat, k);
    T norm_0 = ::lapack::lansy(::lapack::Norm::Fro, ::blas::Uplo::Upper, k, I_ref_dat, k);

    // A[:, J] - Q * R
    ::blas::gemm(::blas::Layout::ColMajor, ::blas::Op::NoTrans, ::blas::Op::NoTrans, m, n, k, (T) 1.0, Q, m, R_dat, ldr, (T) -1.0, A_dat, m);

    // The residual column of largest norm, and the same column of A[:, J]
    T max_col_norm = 0.0;
    T col_norm = 0.0;
    int64_t max_idx = 0;
    for (int64_t i = 0; i < n; ++i) {
        col_norm = ::blas::nrm2(m, &A_dat[m * i], 1);
        if (max_col_norm < col_norm) {
            max_col_norm = col_norm;
            max_idx = i;
        }
    }
    T col_norm_A = ::blas::nrm2(m, &A_cpy_dat[m * max_idx], 1);
    T norm_AQR = ::lapack::lange(::lapack::Norm::Fro, m, n, A_dat, m);

    return {norm_AQR, max_col_norm, col_norm_A, norm_0};
}

// ============================================================================
// Condition Number Diagnostics
// ============================================================================

/// Materialize a linear operator and print condition number diagnostics,
/// both raw and after column normalization.
template <typename T, typename LinOp>
void print_condition_diagnostics(LinOp& A_linop,
                                 const ::std::string& label = "operator") {
    int64_t m = A_linop.n_rows;
    int64_t n = A_linop.n_cols;
    std::cout << "\nCondition number diagnostics for " << label.c_str() << ":\n";

    T* A_dense = new T[m * n]();
    materialize_linop<T>(A_linop, A_dense);

    // Compute column norms
    T* col_norms = new T[n]();
    for (int64_t j = 0; j < n; ++j)
        col_norms[j] = ::blas::nrm2(m, &A_dense[j * m], 1);

    T cn_min = *::std::min_element(col_norms, col_norms + n);
    T cn_max = *::std::max_element(col_norms, col_norms + n);
    std::cout << "  Column norm range: [" << std::scientific << std::setprecision(6) << (double)cn_min << ", " << std::setprecision(6) << (double)cn_max << "], ratio: " << std::setprecision(6) << (double)(cn_max / cn_min) << "\n";

    // Copy for column-normalized version (gesdd is destructive)
    T* A_normed = new T[m * n]();
    ::std::copy(A_dense, A_dense + m * n, A_normed);
    for (int64_t j = 0; j < n; ++j)
        ::blas::scal(m, (T)1.0 / col_norms[j], &A_normed[j * m], 1);

    // SVD on raw matrix
    auto sigma = compute_singular_values<T>(A_dense, m, n);
    std::cout << "  Raw:     kappa = " << std::scientific << std::setprecision(6) << (double)(sigma[0] / sigma[n - 1]) << " (sigma_max=" << std::setprecision(6) << (double)sigma[0] << ", sigma_min=" << std::setprecision(6) << (double)sigma[n - 1] << ")\n";

    // SVD on column-normalized matrix
    auto sigma_normed = compute_singular_values<T>(A_normed, m, n);
    std::cout << "  ColNorm: kappa = " << std::scientific << std::setprecision(6) << (double)(sigma_normed[0] / sigma_normed[n - 1]) << " (sigma_max=" << std::setprecision(6) << (double)sigma_normed[0] << ", sigma_min=" << std::setprecision(6) << (double)sigma_normed[n - 1] << ")\n";

    std::cout << "\n";
    delete[] A_dense;
    delete[] col_norms;
    delete[] A_normed;
}

// ============================================================================
// Matrix Market I/O (Dense)
// ============================================================================

/// Write a dense column-major matrix to a Matrix Market coordinate file.
/// Entries with magnitude <= eps * ||A||_max are treated as structural zeros,
/// where eps = std::numeric_limits<T>::epsilon().
///
/// @param[in] filename - Path to output .mtx file
/// @param[in] A       - Dense column-major array (m * n entries)
/// @param[in] m       - Number of rows
/// @param[in] n       - Number of columns
template <typename T>
void write_dense_to_mtx(
    const ::std::string& filename,
    const T* A,
    int64_t m,
    int64_t n
) {
    ::std::ofstream file(filename);
    if (!file.is_open()) {
        throw ::std::runtime_error("Cannot open file for writing: " + filename);
    }

    file << ::std::scientific << ::std::setprecision(17);
    file << "%%MatrixMarket matrix coordinate real general\n";

    // Compute max-norm for relative thresholding
    T norm_max = (T)0.0;
    for (int64_t i = 0; i < m * n; ++i) {
        T val = ::std::abs(A[i]);
        if (val > norm_max) norm_max = val;
    }
    T tol = ::std::numeric_limits<T>::epsilon() * norm_max;

    // Count nonzeros
    int64_t nnz = 0;
    for (int64_t i = 0; i < m * n; ++i) {
        if (::std::abs(A[i]) > tol) ++nnz;
    }

    file << m << " " << n << " " << nnz << "\n";

    // Write entries (Matrix Market uses 1-based indexing)
    for (int64_t j = 0; j < n; ++j) {
        for (int64_t i = 0; i < m; ++i) {
            if (::std::abs(A[i + j * m]) > tol) {
                file << (i + 1) << " " << (j + 1) << " " << A[i + j * m] << "\n";
            }
        }
    }

    file.close();
}

// ============================================================================
// Test Matrix Generation + File I/O
// ============================================================================

/// Generate a random n×n SPD matrix (via RandLAPACK::gen::gen_spd_mat)
/// and write it to a Matrix Market file.
template <typename T, typename RNG>
void generate_spd_matrix_file(
    const ::std::string& filename,
    int64_t n,
    T cond_num,
    ::RandBLAS::RNGState<RNG> &state
) {
    ::std::vector<T> A(n * n);
    ::RandLAPACK::gen::gen_spd_mat(n, cond_num, A.data(), state);
    write_dense_to_mtx(filename, A.data(), n, n);
}

/// Generate a random invertible (non-symmetric) n×n matrix and write to
/// a Matrix Market file.
///
/// Constructs A = U * diag(singvals) * V^T via gen_singvec, with
///   sigma_i = 1 + (cond_num - 1) * (i/(n-1))^2,
/// giving kappa(A) = cond_num.
template <typename T, typename RNG>
void generate_invertible_matrix_file(
    const ::std::string& filename,
    int64_t n,
    T cond_num,
    ::RandBLAS::RNGState<RNG> &state
) {
    auto singvals = ::RandLAPACK::gen::gen_quadratic_singvals(n, cond_num);

    // Form A = U * diag(singvals) * V^T
    T* S = new T[n * n]();
    ::RandLAPACK::util::diag(n, n, singvals.data(), n, S);

    T* A = new T[n * n]();
    ::RandLAPACK::gen::gen_singvec(n, n, A, n, S, state);

    write_dense_to_mtx(filename, A, n, n);

    delete[] S;
    delete[] A;
}

/// Left-multiply a column-major m x n matrix A by a random orthogonal matrix.
/// Generates a random m x m matrix, computes its QR factorization, and applies
/// Q to A via ormqr. A is modified in-place.
///
/// @return Updated RNG state
template <typename T, typename RNG>
::RandBLAS::RNGState<RNG> left_multiply_by_orthmat(
    int64_t m, int64_t n, ::std::vector<T> &A, ::RandBLAS::RNGState<RNG> state
) {
    ::std::vector<T> U(m * m, 0.0);
    ::RandBLAS::DenseDist DU(m, m);
    auto out_state = ::RandBLAS::fill_dense(DU, U.data(), state);
    ::std::vector<T> tau(m, 0.0);
    ::lapack::geqrf(m, m, U.data(), m, tau.data());
    ::lapack::ormqr(::blas::Side::Left, ::blas::Op::NoTrans, m, n, m,
                    U.data(), m, tau.data(), A.data(), m);
    return out_state;
}

// ============================================================================
// Exact dense matrix-function oracle:  f(A)*B = V * diag(f(lambda)) * V^T * B
// ============================================================================

/// Build an exact f(A)*B oracle from a precomputed symmetric eigendecomposition.
/// `V` holds the eigenvectors as columns (n x n, column-major); `f_lambda`
/// holds f evaluated at the corresponding eigenvalues. Returns a callable
/// (m, s, B, Y) that computes Y = V * diag(f_lambda) * V^T * B (column-major,
/// ldY = m). The closure owns V and f_lambda by value (they are moved in).
///
/// This is the reference ("exact") Phase-2 oracle for funNystromPP tests,
/// benchmarks, and the MATLAB/Python bindings: the dense counterpart to the
/// Krylov LanczosFA / BlockLanczosFA oracles. Single point of truth so the
/// three call sites do not re-implement the GEMM-diag-GEMM apply.
template <typename T>
::std::function<void(int64_t, int64_t, const T *, T *)>
make_exact_fa_oracle_from_eig(int64_t n, ::std::vector<T> V, ::std::vector<T> f_lambda) {
    return [n, V = ::std::move(V), f_lambda = ::std::move(f_lambda)]
           (int64_t m, int64_t s, const T *B, T *Y) {
        ::std::vector<T> tmp(static_cast<::std::size_t>(n) * s);
        // tmp = V^T * B   (n x s)
        ::blas::gemm(::blas::Layout::ColMajor, ::blas::Op::Trans, ::blas::Op::NoTrans,
                     n, s, m, (T)1, V.data(), n, B, m, (T)0, tmp.data(), n);
        // scale rows by f(lambda)
        for (int64_t j = 0; j < s; ++j)
            for (int64_t i = 0; i < n; ++i)
                tmp[i + j * n] *= f_lambda[i];
        // Y = V * tmp     (m x s)
        ::blas::gemm(::blas::Layout::ColMajor, ::blas::Op::NoTrans, ::blas::Op::NoTrans,
                     m, s, n, (T)1, V.data(), m, tmp.data(), n, (T)0, Y, m);
    };
}

/// Convenience: eigendecompose a symmetric A (n x n, column-major, upper
/// triangle read) once via syevd, then return the exact f(A)*B oracle. Prefer
/// make_exact_fa_oracle_from_eig when you already have the eigendecomposition
/// (e.g. a benchmark that also reports the exact trace tr(f(A)) = sum f(lambda)).
template <typename T, typename F>
::std::function<void(int64_t, int64_t, const T *, T *)>
make_exact_fa_oracle(int64_t n, const T *A, F &&fscalar) {
    ::std::vector<T> V(A, A + n * n);          // copy; syevd is destructive
    ::std::vector<T> ev(n);
    ::lapack::syevd(::lapack::Job::Vec, ::lapack::Uplo::Upper, n, V.data(), n, ev.data());
    ::std::vector<T> f_lambda(n);
    for (int64_t i = 0; i < n; ++i) f_lambda[i] = fscalar(ev[i]);
    return make_exact_fa_oracle_from_eig<T>(n, ::std::move(V), ::std::move(f_lambda));
}

}  // namespace testing
}  // namespace RandLAPACK
