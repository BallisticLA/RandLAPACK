#pragma once

// Public API: DenseLinOp, a linear operator backed by a dense matrix buffer.

#include "rl_exceptions.hh"
#include "rl_concepts.hh"
#include "rl_blaspp.hh"
#include "rl_lapackpp.hh"

#include <RandBLAS.hh>
#include <cstdint>


namespace RandLAPACK::linops {

/*********************************************************/
/*                                                       */
/*                     DenseLinOp                        */
/*                                                       */
/*********************************************************/

/// @brief Dense linear operator for matrix multiplication operations
///
/// @details Provides a linear operator interface for dense matrices, supporting
/// multiplication with both dense and sparse matrices. The operator supports:
/// - Left and right multiplication modes (Side::Left and Side::Right)
/// - Both ColMajor and RowMajor memory layouts
/// - Transpose operations (Op::NoTrans, Op::Trans)
/// - Dense-dense and dense-sparse multiplications
/// - Copies of its columns (materialize_cols, see HasMaterializeCols)
///
/// The operator uses optimized BLAS routines (gemm) for dense operations and
/// RandBLAS sparse BLAS routines (right_spmm, left_spmm) for sparse operations.
///
/// @tparam T Scalar type (e.g., float, double)
template <typename T>
struct DenseLinOp {
    using scalar_t = T;
    const int64_t n_rows;      ///< Number of rows in the operator matrix
    const int64_t n_cols;      ///< Number of columns in the operator matrix
    const T* A_buff;           ///< Pointer to the dense matrix data
    const int64_t lda;         ///< Leading dimension of A (layout-dependent)
    const Layout buff_layout;  ///< Memory layout of A (ColMajor or RowMajor)

    /// @brief Construct a dense linear operator
    /// @param n_rows Number of rows in the dense matrix
    /// @param n_cols Number of columns in the dense matrix
    /// @param A_buff Pointer to dense matrix data
    /// @param lda Leading dimension of A (ColMajor: lda >= n_rows, RowMajor: lda >= n_cols)
    /// @param buff_layout Memory layout of A (ColMajor or RowMajor)
    DenseLinOp(
        const int64_t n_rows,
        const int64_t n_cols,
        const T* A_buff,
        int64_t lda,
        Layout buff_layout
    ) : n_rows(n_rows), n_cols(n_cols), A_buff(A_buff), lda(lda), buff_layout(buff_layout) {
        // Validate leading dimension based on layout
        if (buff_layout == Layout::ColMajor) {
            randlapack_require(lda >= n_rows) << "lda=" << lda << " < n_rows=" << n_rows << " (lda must be >= n_rows under ColMajor)";
        } else {  // RowMajor
            randlapack_require(lda >= n_cols) << "lda=" << lda << " < n_cols=" << n_cols << " (lda must be >= n_cols under RowMajor)";
        }
    }

    /// @brief Compute the Frobenius norm of the dense operator matrix
    /// @return Frobenius norm
    T fro_nrm(
    ) {
        // Row-major storage is column-major storage of the transpose, which has the same norm.
        if (buff_layout == Layout::RowMajor)
            return lapack::lange(Norm::Fro, n_cols, n_rows, A_buff, lda);
        return lapack::lange(Norm::Fro, n_rows, n_cols, A_buff, lda);
    }

    /// @brief Dense-dense matrix multiplication: C := alpha * op(A) * op(B) + beta * C
    void operator()(
        Layout layout,
        Op trans_A,
        Op trans_B,
        int64_t m,
        int64_t n,
        int64_t k,
        T alpha,
        const T* B,
        int64_t ldb,
        T beta,
        T* C,
        int64_t ldc
    ) {
        (*this)(Side::Left, layout, trans_A, trans_B, m, n, k, alpha, B, ldb, beta, C, ldc);
    }

    /// @brief Dense-dense multiplication with explicit side specification.
    /// Side refers to the side on which this operator appears.
    ///   Side::Left:  C = alpha * op(A) * op(B) + beta * C
    ///   Side::Right: C = alpha * op(B) * op(A) + beta * C
    void operator()(
        Side side,
        Layout layout,
        Op trans_A,
        Op trans_B,
        int64_t m,
        int64_t n,
        int64_t k,
        T alpha,
        const T* B,
        int64_t ldb,
        T beta,
        T* C,
        int64_t ldc
    ) {
        randlapack_require(layout == buff_layout) << "operation layout must match the operator storage layout (buff_layout)";

        if (side == Side::Left) {
            // C := alpha * op(A) * op(B) + beta * C
            auto [rows_B, cols_B] = RandBLAS::dims_before_op(k, n, trans_B);
            auto [rows_A, cols_A] = RandBLAS::dims_before_op(m, k, trans_A);
            randlapack_require(rows_A == n_rows) << "op(A) row dim inferred from (m, k, trans_A) is " << rows_A << " but operator n_rows=" << n_rows;
            randlapack_require(cols_A == n_cols) << "op(A) col dim inferred from (m, k, trans_A) is " << cols_A << " but operator n_cols=" << n_cols;

            // Layout-aware dimension checks
            if (layout == Layout::ColMajor) {
                randlapack_require(ldb >= rows_B) << "ldb=" << ldb << " < rows_B=" << rows_B << " (ldb must be >= rows of op(B) under ColMajor)";
                randlapack_require(ldc >= m) << "ldc=" << ldc << " < m=" << m << " (ldc must be >= m under ColMajor)";
            } else {  // RowMajor
                randlapack_require(ldb >= cols_B) << "ldb=" << ldb << " < cols_B=" << cols_B << " (ldb must be >= cols of op(B) under RowMajor)";
                randlapack_require(ldc >= n) << "ldc=" << ldc << " < n=" << n << " (ldc must be >= n under RowMajor)";
            }

            blas::gemm(layout, trans_A, trans_B, m, n, k, alpha, A_buff, lda, B, ldb, beta, C, ldc);
        } else {  // Side::Right
            // C := alpha * op(B) * op(A) + beta * C
            auto [rows_B, cols_B] = RandBLAS::dims_before_op(m, k, trans_B);
            auto [rows_A, cols_A] = RandBLAS::dims_before_op(k, n, trans_A);
            randlapack_require(rows_A == n_rows) << "op(A) row dim inferred from (m, k, trans_A) is " << rows_A << " but operator n_rows=" << n_rows;
            randlapack_require(cols_A == n_cols) << "op(A) col dim inferred from (m, k, trans_A) is " << cols_A << " but operator n_cols=" << n_cols;

            // Layout-aware dimension checks
            if (layout == Layout::ColMajor) {
                randlapack_require(ldb >= rows_B) << "ldb=" << ldb << " < rows_B=" << rows_B << " (ldb must be >= rows of op(B) under ColMajor)";
                randlapack_require(ldc >= m) << "ldc=" << ldc << " < m=" << m << " (ldc must be >= m under ColMajor)";
            } else {  // RowMajor
                randlapack_require(ldb >= cols_B) << "ldb=" << ldb << " < cols_B=" << cols_B << " (ldb must be >= cols of op(B) under RowMajor)";
                randlapack_require(ldc >= n) << "ldc=" << ldc << " < n=" << n << " (ldc must be >= n under RowMajor)";
            }

            blas::gemm(layout, trans_B, trans_A, m, n, k, alpha, B, ldb, A_buff, lda, beta, C, ldc);
        }
    }

    /// @brief Dense-sparse matrix multiplication: C := alpha * op(A) * op(B_sp) + beta * C
    template <RandBLAS::sparse_data::SparseMatrix SpMatB>
    void operator()(
        Layout layout,
        Op trans_A,
        Op trans_B,
        int64_t m,
        int64_t n,
        int64_t k,
        T alpha,
        SpMatB &B_sp,
        T beta,
        T* C,
        int64_t ldc
    ) {
        (*this)(Side::Left, layout, trans_A, trans_B, m, n, k, alpha, B_sp, beta, C, ldc);
    }

    /// @brief Dense-sparse multiplication with explicit side specification.
    /// Side refers to the side on which this operator appears.
    ///   Side::Left:  C = alpha * op(A) * op(B_sp) + beta * C
    ///   Side::Right: C = alpha * op(B_sp) * op(A) + beta * C
    template <RandBLAS::sparse_data::SparseMatrix SpMatB>
    void operator()(
        Side side,
        Layout layout,
        Op trans_A,
        Op trans_B,
        int64_t m,
        int64_t n,
        int64_t k,
        T alpha,
        SpMatB &B_sp,
        T beta,
        T* C,
        int64_t ldc
    ) {
        randlapack_require(layout == buff_layout) << "operation layout must match the operator storage layout (buff_layout)";

        if (side == Side::Left) {
            // C = alpha * op(A) * op(B_sp) + beta * C
            auto [rows_A, cols_A] = RandBLAS::dims_before_op(m, k, trans_A);
            randlapack_require(rows_A == n_rows) << "op(A) row dim inferred from (m, k, trans_A) is " << rows_A << " but operator n_rows=" << n_rows;
            randlapack_require(cols_A == n_cols) << "op(A) col dim inferred from (m, k, trans_A) is " << cols_A << " but operator n_cols=" << n_cols;

            if (layout == Layout::ColMajor) {
                randlapack_require(ldc >= m) << "ldc=" << ldc << " < m=" << m << " (ldc must be >= m under ColMajor)";
            } else {
                randlapack_require(ldc >= n) << "ldc=" << ldc << " < n=" << n << " (ldc must be >= n under RowMajor)";
            }

            RandBLAS::sparse_data::right_spmm(layout, trans_A, trans_B, m, n, k, alpha, A_buff, lda, B_sp, 0, 0, beta, C, ldc);
        } else {  // Side::Right
            // C = alpha * op(B_sp) * op(A) + beta * C
            auto [rows_A, cols_A] = RandBLAS::dims_before_op(k, n, trans_A);
            randlapack_require(rows_A == n_rows) << "op(A) row dim inferred from (m, k, trans_A) is " << rows_A << " but operator n_rows=" << n_rows;
            randlapack_require(cols_A == n_cols) << "op(A) col dim inferred from (m, k, trans_A) is " << cols_A << " but operator n_cols=" << n_cols;

            if (layout == Layout::ColMajor) {
                randlapack_require(ldc >= m) << "ldc=" << ldc << " < m=" << m << " (ldc must be >= m under ColMajor)";
            } else {
                randlapack_require(ldc >= n) << "ldc=" << ldc << " < n=" << n << " (ldc must be >= n under RowMajor)";
            }

            RandBLAS::sparse_data::left_spmm(layout, trans_B, trans_A, m, n, k, alpha, B_sp, 0, 0, A_buff, lda, beta, C, ldc);
        }
    }

    /// Left-multiply this by a sketching operator.
    /// Computes C = alpha * op(S) * op(A) + beta * C (equivalent to Side::Right).
    template <RandBLAS::SketchingOperator SkOp>
    void operator()(
        Layout layout,
        Op trans_A,
        Op trans_S,
        int64_t m,
        int64_t n,
        int64_t k,
        T alpha,
        SkOp& S,
        T beta,
        T* C,
        int64_t ldc
    ) {
        (*this)(Side::Right, layout, trans_A, trans_S, m, n, k, alpha, S, beta, C, ldc);
    }

    /// Sketching operator multiplication with dense linear operator.
    /// Side refers to the side on which this operator appears.
    ///   Side::Left:  C = alpha * op(A) * op(S) + beta * C
    ///   Side::Right: C = alpha * op(S) * op(A) + beta * C
    template <RandBLAS::SketchingOperator SkOp>
    void operator()(
        Side side,
        Layout layout,
        Op trans_A,
        Op trans_S,
        int64_t m,
        int64_t n,
        int64_t k,
        T alpha,
        SkOp& S,
        T beta,
        T* C,
        int64_t ldc
    ) {
        randlapack_require(layout == buff_layout) << "operation layout must match the operator storage layout (buff_layout)";

        if (side == Side::Left) {
            // C = alpha * op(A) * op(S) + beta * C
            auto [rows_A, cols_A] = RandBLAS::dims_before_op(m, k, trans_A);
            randlapack_require(rows_A == n_rows) << "op(A) row dim inferred from (m, k, trans_A) is " << rows_A << " but operator n_rows=" << n_rows;
            randlapack_require(cols_A == n_cols) << "op(A) col dim inferred from (m, k, trans_A) is " << cols_A << " but operator n_cols=" << n_cols;

            // Layout-aware ldc check
            if (layout == Layout::ColMajor) {
                randlapack_require(ldc >= m) << "ldc=" << ldc << " < m=" << m << " (ldc must be >= m under ColMajor)";
            } else {
                randlapack_require(ldc >= n) << "ldc=" << ldc << " < n=" << n << " (ldc must be >= n under RowMajor)";
            }

            // Right sketch in RandBLAS terms: B = alpha * op(A) * op(S) + beta * B
            RandBLAS::sketch_general(layout, trans_A, trans_S, m, n, k, alpha, A_buff, lda, S, beta, C, ldc);

        } else {  // Side::Right
            // C = alpha * op(S) * op(A) + beta * C
            auto [rows_A, cols_A] = RandBLAS::dims_before_op(k, n, trans_A);
            randlapack_require(rows_A == n_rows) << "op(A) row dim inferred from (m, k, trans_A) is " << rows_A << " but operator n_rows=" << n_rows;
            randlapack_require(cols_A == n_cols) << "op(A) col dim inferred from (m, k, trans_A) is " << cols_A << " but operator n_cols=" << n_cols;

            // Layout-aware ldc check
            if (layout == Layout::ColMajor) {
                randlapack_require(ldc >= m) << "ldc=" << ldc << " < m=" << m << " (ldc must be >= m under ColMajor)";
            } else {
                randlapack_require(ldc >= n) << "ldc=" << ldc << " < n=" << n << " (ldc must be >= n under RowMajor)";
            }

            // Left sketch in RandBLAS terms: B = alpha * op(S) * op(A) + beta * B
            RandBLAS::sketch_general(layout, trans_S, trans_A, m, n, k, alpha, S, A_buff, lda, beta, C, ldc);
        }
    }

    /// @brief Copy columns [col_start, col_start + col_count) of A into the column-major buf
    /// (ldb >= n_rows) with no product (see HasMaterializeCols): lacpy under ColMajor, a
    /// layout-converting copy from row-major storage under RowMajor. Rows n_rows..ldb-1 of buf
    /// are not written.
    void materialize_cols(int64_t col_start, int64_t col_count, T* buf, int64_t ldb) const {
        randlapack_require(col_start >= 0 && col_start <= n_cols
                           && col_count >= 0 && col_count <= n_cols - col_start)
            << "DenseLinOp::materialize_cols: col_start=" << col_start << ", col_count="
            << col_count << " must select columns within [0, " << n_cols << ")";
        randlapack_require(ldb >= n_rows) << "DenseLinOp::materialize_cols: ldb=" << ldb
                                          << " must be >= n_rows=" << n_rows;
        if (col_count == 0 || n_rows == 0) return;   // nothing to copy; A_buff may be null
        if (buff_layout == Layout::ColMajor) {
            lapack::lacpy(MatrixType::General, n_rows, col_count, A_buff + col_start * lda, lda, buf, ldb);
        } else {
            // A(i, j) sits at A_buff[i * lda + j].
            RandBLAS::util::omatcopy(n_rows, col_count, A_buff + col_start, lda, 1, buf, 1, ldb);
        }
    }

    // =====================================================================
    //  Block view methods
    // =====================================================================

    /// @brief Create a view of a contiguous row range [row_start, row_start + row_count).
    DenseLinOp<T> row_block(int64_t row_start, int64_t row_count) const {
        randlapack_require(row_start >= 0) << "row_start=" << row_start << " must be >= 0";
        randlapack_require(row_count > 0) << "row_count=" << row_count << " must be > 0";
        randlapack_require(row_start + row_count <= n_rows) << "row_start=" << row_start << " + row_count=" << row_count << " exceeds n_rows=" << n_rows;
        const T* offset = (buff_layout == Layout::ColMajor)
            ? A_buff + row_start
            : A_buff + row_start * lda;
        return DenseLinOp<T>(row_count, n_cols, offset, lda, buff_layout);
    }

    /// @brief Create a view of a contiguous column range [col_start, col_start + col_count).
    DenseLinOp<T> col_block(int64_t col_start, int64_t col_count) const {
        randlapack_require(col_start >= 0) << "col_start=" << col_start << " must be >= 0";
        randlapack_require(col_count > 0) << "col_count=" << col_count << " must be > 0";
        randlapack_require(col_start + col_count <= n_cols) << "col_start=" << col_start << " + col_count=" << col_count << " exceeds n_cols=" << n_cols;
        const T* offset = (buff_layout == Layout::ColMajor)
            ? A_buff + col_start * lda
            : A_buff + col_start;
        return DenseLinOp<T>(n_rows, col_count, offset, lda, buff_layout);
    }

    /// @brief Create a view of a submatrix starting at (row_start, col_start).
    DenseLinOp<T> submatrix(int64_t row_start, int64_t col_start,
                            int64_t row_count, int64_t col_count) const {
        randlapack_require(row_start >= 0) << "row_start=" << row_start << " must be >= 0";
        randlapack_require(col_start >= 0) << "col_start=" << col_start << " must be >= 0";
        randlapack_require(row_count > 0) << "row_count=" << row_count << " must be > 0";
        randlapack_require(col_count > 0) << "col_count=" << col_count << " must be > 0";
        randlapack_require(row_start + row_count <= n_rows) << "row_start=" << row_start << " + row_count=" << row_count << " exceeds n_rows=" << n_rows;
        randlapack_require(col_start + col_count <= n_cols) << "col_start=" << col_start << " + col_count=" << col_count << " exceeds n_cols=" << n_cols;
        const T* offset = (buff_layout == Layout::ColMajor)
            ? A_buff + row_start + col_start * lda
            : A_buff + row_start * lda + col_start;
        return DenseLinOp<T>(row_count, col_count, offset, lda, buff_layout);
    }
};

} // end namespace RandLAPACK::linops
