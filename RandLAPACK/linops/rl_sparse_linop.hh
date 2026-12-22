#pragma once

// Public API: SparseLinOp, a linear operator backed by a sparse matrix (CSR, CSC, or COO).

#include "rl_exceptions.hh"
#include "rl_memory.hh"
#include "rl_concepts.hh"
#include "rl_sparse_views.hh"
#include "rl_blaspp.hh"
#include "rl_util.hh"

#include <RandBLAS.hh>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <type_traits>


namespace RandLAPACK::linops {

/*********************************************************/
/*                                                       */
/*                   SparseLinOp                         */
/*                                                       */
/*********************************************************/

/// @brief Sparse linear operator for matrix multiplication operations
///
/// @details Provides a linear operator interface for sparse matrices, supporting
/// multiplication with both dense and sparse matrices. The operator supports:
/// - Left and right multiplication modes (Side::Left and Side::Right)
/// - Both ColMajor and RowMajor memory layouts
/// - Transpose operations (Op::NoTrans, Op::Trans)
/// - Sparse-dense and sparse-sparse multiplications
/// - Copies of its columns (materialize_cols, see HasMaterializeCols)
///
/// The operator delegates to RandBLAS sparse BLAS routines for optimal performance.
///
/// @tparam SpMat Sparse matrix type (CSC, CSR, or COO format)
///
/// @note For sparse-sparse multiplication, uses RandBLAS::spgemm (MKL-accelerated)
/// when available and B_sp is zero-based. Falls back to densifying B_sp when MKL is
/// absent, B_sp is one-based (spgemm reads every matrix as zero-based), the product
/// uses a leading block of op(A) (spgemm multiplies all of A_sp), or when transpose
/// configurations are not directly supported by spgemm.
/// The operator keeps its matrix's index base. Its products reject a one-based matrix,
/// as RandBLAS's sparse-dense products do, except that the sketch with a sparse S
/// densifies a one-based COO matrix and materialize_cols copies one. Only the
/// sparse-dense products (and the sketch with a dense S, which uses them) and
/// materialize_cols read a COO operator as the leading window of a larger matrix;
/// the others need the operator's dimensions.
template <RandBLAS::sparse_data::SparseMatrix SpMat>
struct SparseLinOp {
    using T = typename SpMat::scalar_t;
    using scalar_t = T;
    using sint_t = typename SpMat::index_t;
    const int64_t n_rows;  ///< Number of rows in the operator matrix
    const int64_t n_cols;  ///< Number of columns in the operator matrix

private:
    // ---- Block data ownership (type-erased) ----
    //
    // When this SparseLinOp is produced by a block method (row_block,
    // col_block, submatrix), block_owner_ holds the block/view struct
    // (e.g., CSRRowBlockView, CSRColBlock, CSCColBlockView, CSCRowBlock)
    // that owns the underlying sparse data arrays.  For SparseLinOps
    // constructed directly from an external SpMat&, block_owner_ is null.
    //
    // Uses std::shared_ptr<void> for type-erased ownership: the correct
    // destructor is captured at construction time via shared_ptr's deleter,
    // so a single member can hold any block type without exposing it in the
    // class template signature.
    //
    // IMPORTANT: block_owner_ is declared BEFORE A_sp so that C++ destruction
    // order (reverse of declaration) destroys A_sp (the non-owning view)
    // first, then block_owner_ releases the data A_sp may point into.
    std::shared_ptr<void> block_owner_;

    /// @brief Create a non-owning SpMat view of an existing sparse matrix, keeping its index base.
    static SpMat make_view(SpMat& src) {
        using CSR = RandBLAS::sparse_data::CSRMatrix<T, sint_t>;
        using CSC = RandBLAS::sparse_data::CSCMatrix<T, sint_t>;
        using COO = RandBLAS::sparse_data::COOMatrix<T, sint_t>;
        if constexpr (std::is_same_v<SpMat, CSR>) {
            return CSR(src.n_rows, src.n_cols, src.nnz,
                       src.vals, src.rowptr, src.colidxs, src.index_base);
        } else if constexpr (std::is_same_v<SpMat, CSC>) {
            return CSC(src.n_rows, src.n_cols, src.nnz,
                       src.vals, src.rowidxs, src.colptr, src.index_base);
        } else if constexpr (std::is_same_v<SpMat, COO>) {
            return COO(src.n_rows, src.n_cols, src.nnz,
                       src.vals, src.rows, src.cols, true, src.index_base);
        } else {
            static_assert(!std::is_same_v<SpMat, SpMat>,
                "make_view only supports CSR, CSC, and COO sparse formats");
        }
    }

    template <RandBLAS::sparse_data::SparseMatrix M>
    static bool zero_based(const M& A) { return A.index_base == RandBLAS::sparse_data::IndexBase::Zero; }

    // sparse_to_dense, which the fallbacks densify through, reads a one-based COO matrix but
    // rejects a one-based CSR or CSC one; this rejects it before anything is allocated.
    template <RandBLAS::sparse_data::SparseMatrix M>
    static void require_densifiable(const M& A, const char* who) {
        constexpr bool coo = std::is_same_v<M, RandBLAS::sparse_data::COOMatrix<typename M::scalar_t,
                                                                                typename M::index_t>>;
        randlapack_require(coo || zero_based(A)) << who << ": a one-based (IndexBase::One) CSR or CSC"
            << " matrix cannot be densified; it needs IndexBase::Zero";
    }

    // The sparse-sparse products need the operator's whole matrix, zero-based (their sparse-dense
    // product rejects a one-based one), and a B_sp whose stored dimensions are those the product
    // infers from (m, n, k) and trans_B.
    template <RandBLAS::sparse_data::SparseMatrix M>
    void require_sparse_sparse(const M& B, int64_t rows_B, int64_t cols_B) const {
        randlapack_require(A_sp.n_rows == n_rows && A_sp.n_cols == n_cols)
            << "SparseLinOp sparse-sparse product: the operator is " << n_rows << " x " << n_cols
            << " but its matrix is " << A_sp.n_rows << " x " << A_sp.n_cols;
        randlapack_require(zero_based(A_sp))
            << "SparseLinOp sparse-sparse product: the operator's matrix is one-based (IndexBase::One);"
            << " RandBLAS's sparse-dense products need IndexBase::Zero";
        randlapack_require(B.n_rows == rows_B && B.n_cols == cols_B)
            << "SparseLinOp sparse-sparse product: B_sp is " << B.n_rows << " x " << B.n_cols
            << " but must be " << rows_B << " x " << cols_B;
    }

    /// @brief Private constructor for block-derived SparseLinOps.
    SparseLinOp(int64_t n_rows, int64_t n_cols,
                SpMat&& view, std::shared_ptr<void> owner)
        : n_rows(n_rows), n_cols(n_cols),
          block_owner_(std::move(owner)), A_sp(std::move(view)) {}

public:
    // ---- Sparse matrix data ----
    //
    // Non-owning view (own_memory == false) of the sparse matrix, created
    // via the SpMat expert constructor.  The actual data resides either in
    // the caller's original SpMat (for externally-constructed operators) or
    // in block_owner_ (for block-derived operators).
    //
    // Declared mutable because const block methods (row_block, col_block,
    // submatrix) must pass A_sp to free functions (e.g., csr_row_block)
    // that take SpMat& (non-const reference).  The underlying matrix data
    // is never modified through A_sp; the mutable qualifier only relaxes
    // the top-level const on the SpMat object itself.
    mutable SpMat A_sp;

    /// @brief Construct a sparse linear operator from an existing sparse matrix.
    SparseLinOp(
        const int64_t n_rows,
        const int64_t n_cols,
        SpMat &src
    ) : n_rows(n_rows), n_cols(n_cols), block_owner_(), A_sp(make_view(src)) {

    }

    /// @brief Compute the Frobenius norm of the sparse operator matrix, which must have the
    /// operator's dimensions (the norm reads every stored entry).
    T fro_nrm(
    ) {
        randlapack_require(A_sp.n_rows == n_rows && A_sp.n_cols == n_cols)
            << "SparseLinOp::fro_nrm: the operator is " << n_rows << " x " << n_cols
            << " but its matrix is " << A_sp.n_rows << " x " << A_sp.n_cols;
        return blas::nrm2(A_sp.nnz, A_sp.vals, 1);
    }

    /// @brief Sparse-dense matrix multiplication: C := alpha * op(A_sp) * op(B) + beta * C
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

    /// @brief Sparse-dense multiplication with explicit side specification.
    /// Side refers to the side on which this operator appears.
    ///   Side::Left:  C = alpha * op(A_sp) * op(B) + beta * C
    ///   Side::Right: C = alpha * op(B) * op(A_sp) + beta * C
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
        if (side == Side::Left) {
            // C := alpha * op(A_sp) * op(B) + beta * C
            auto [rows_B, cols_B] = RandBLAS::dims_before_op(k, n, trans_B);
            auto [rows_submat_A, cols_submat_A] = RandBLAS::dims_before_op(m, k, trans_A);
            randlapack_require(rows_submat_A <= n_rows) << "op(A) submatrix row dim inferred from (m, k, trans_A) is " << rows_submat_A << " but exceeds operator n_rows=" << n_rows;
            randlapack_require(cols_submat_A <= n_cols) << "op(A) submatrix col dim inferred from (m, k, trans_A) is " << cols_submat_A << " but exceeds operator n_cols=" << n_cols;

            if (layout == Layout::ColMajor) {
                randlapack_require(ldb >= rows_B) << "ldb=" << ldb << " < rows_B=" << rows_B << " (ldb must be >= rows of op(B) under ColMajor)";
                randlapack_require(ldc >= m) << "ldc=" << ldc << " < m=" << m << " (ldc must be >= m under ColMajor)";
            } else {
                randlapack_require(ldb >= cols_B) << "ldb=" << ldb << " < cols_B=" << cols_B << " (ldb must be >= cols of op(B) under RowMajor)";
                randlapack_require(ldc >= n) << "ldc=" << ldc << " < n=" << n << " (ldc must be >= n under RowMajor)";
            }

            RandBLAS::sparse_data::left_spmm(layout, trans_A, trans_B, m, n, k, alpha, A_sp, 0, 0, B, ldb, beta, C, ldc);
        } else {  // Side::Right
            // C := alpha * op(B) * op(A_sp) + beta * C
            auto [rows_B, cols_B] = RandBLAS::dims_before_op(m, k, trans_B);
            auto [rows_submat_A, cols_submat_A] = RandBLAS::dims_before_op(k, n, trans_A);
            randlapack_require(rows_submat_A <= n_rows) << "op(A) submatrix row dim inferred from (m, k, trans_A) is " << rows_submat_A << " but exceeds operator n_rows=" << n_rows;
            randlapack_require(cols_submat_A <= n_cols) << "op(A) submatrix col dim inferred from (m, k, trans_A) is " << cols_submat_A << " but exceeds operator n_cols=" << n_cols;

            if (layout == Layout::ColMajor) {
                randlapack_require(ldb >= rows_B) << "ldb=" << ldb << " < rows_B=" << rows_B << " (ldb must be >= rows of op(B) under ColMajor)";
                randlapack_require(ldc >= m) << "ldc=" << ldc << " < m=" << m << " (ldc must be >= m under ColMajor)";
            } else {
                randlapack_require(ldb >= cols_B) << "ldb=" << ldb << " < cols_B=" << cols_B << " (ldb must be >= cols of op(B) under RowMajor)";
                randlapack_require(ldc >= n) << "ldc=" << ldc << " < n=" << n << " (ldc must be >= n under RowMajor)";
            }

            RandBLAS::sparse_data::right_spmm(layout, trans_B, trans_A, m, n, k, alpha, B, ldb, A_sp, 0, 0, beta, C, ldc);
        }
    }

    /// @brief Sparse-sparse matrix multiplication: C := alpha * op(A_sp) * op(B_sp) + beta * C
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

    /// @brief Sparse-sparse multiplication with explicit side specification.
    /// Side refers to the side on which this operator appears.
    ///   Side::Left:  C = alpha * op(A_sp) * op(B_sp) + beta * C
    ///   Side::Right: C = alpha * op(B_sp) * op(A_sp) + beta * C
    /// B_sp must have exactly the dimensions of B that (m, n, k, trans_B) give. A leading submatrix of
    /// A is supported for COO storage only, as in RandBLAS's sparse-dense products.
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
        if (side == Side::Left) {
            // C := alpha * op(A_sp) * op(B_sp) + beta * C
            auto [rows_B, cols_B] = RandBLAS::dims_before_op(k, n, trans_B);
            auto [rows_submat_A, cols_submat_A] = RandBLAS::dims_before_op(m, k, trans_A);
            randlapack_require(rows_submat_A <= n_rows) << "op(A) submatrix row dim inferred from (m, k, trans_A) is " << rows_submat_A << " but exceeds operator n_rows=" << n_rows;
            randlapack_require(cols_submat_A <= n_cols) << "op(A) submatrix col dim inferred from (m, k, trans_A) is " << cols_submat_A << " but exceeds operator n_cols=" << n_cols;

            if (layout == Layout::ColMajor) {
                randlapack_require(ldc >= m) << "ldc=" << ldc << " < m=" << m << " (ldc must be >= m under ColMajor)";
            } else {
                randlapack_require(ldc >= n) << "ldc=" << ldc << " < n=" << n << " (ldc must be >= n under RowMajor)";
            }

            require_sparse_sparse(B_sp, rows_B, cols_B);

            #if defined(RandBLAS_HAS_MKL)
            // spgemm reads B_sp as zero-based and multiplies all of A_sp; a one-based B_sp or a
            // product with a leading block of op(A) takes the fallback.
            if (trans_B == Op::NoTrans && zero_based(B_sp)
                && rows_submat_A == n_rows && cols_submat_A == n_cols) {
                RandBLAS::spgemm(layout, trans_A, alpha, A_sp, B_sp, beta, C, ldc);
                return;
            }
            #endif

            // Fallback: densify B_sp and use sparse-dense multiplication.
            require_densifiable(B_sp, "SparseLinOp sparse-sparse product");
            auto B_dense = RandLAPACK::util::make_buffer<T>(RandLAPACK::util::checked_mul(rows_B, cols_B));
            int64_t ldb = (layout == Layout::ColMajor) ? rows_B : cols_B;
            RandLAPACK::util::sparse_to_dense(B_sp, layout, B_dense.get());
            (*this)(Side::Left, layout, trans_A, trans_B, m, n, k, alpha, B_dense.get(), ldb, beta, C, ldc);

        } else {  // Side::Right
            // C := alpha * op(B_sp) * op(A_sp) + beta * C
            auto [rows_B, cols_B] = RandBLAS::dims_before_op(m, k, trans_B);
            auto [rows_submat_A, cols_submat_A] = RandBLAS::dims_before_op(k, n, trans_A);
            randlapack_require(rows_submat_A <= n_rows) << "op(A) submatrix row dim inferred from (m, k, trans_A) is " << rows_submat_A << " but exceeds operator n_rows=" << n_rows;
            randlapack_require(cols_submat_A <= n_cols) << "op(A) submatrix col dim inferred from (m, k, trans_A) is " << cols_submat_A << " but exceeds operator n_cols=" << n_cols;

            if (layout == Layout::ColMajor) {
                randlapack_require(ldc >= m) << "ldc=" << ldc << " < m=" << m << " (ldc must be >= m under ColMajor)";
            } else {
                randlapack_require(ldc >= n) << "ldc=" << ldc << " < n=" << n << " (ldc must be >= n under RowMajor)";
            }

            require_sparse_sparse(B_sp, rows_B, cols_B);

            #if defined(RandBLAS_HAS_MKL)
            // spgemm reads B_sp as zero-based and multiplies all of A_sp; a one-based B_sp or a
            // product with a leading block of op(A) takes the fallback.
            if (trans_A == Op::NoTrans && zero_based(B_sp)
                && rows_submat_A == n_rows && cols_submat_A == n_cols) {
                RandBLAS::spgemm(layout, trans_B, alpha, B_sp, A_sp, beta, C, ldc);
                return;
            }
            #endif

            // Fallback: densify B_sp and use sparse-dense multiplication.
            require_densifiable(B_sp, "SparseLinOp sparse-sparse product");
            auto B_dense = RandLAPACK::util::make_buffer<T>(RandLAPACK::util::checked_mul(rows_B, cols_B));
            int64_t ldb = (layout == Layout::ColMajor) ? rows_B : cols_B;
            RandLAPACK::util::sparse_to_dense(B_sp, layout, B_dense.get());
            RandBLAS::sparse_data::right_spmm(layout, trans_B, trans_A, m, n, k, alpha, B_dense.get(), ldb, A_sp, 0, 0, beta, C, ldc);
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

    /// Sketching operator multiplication with sparse linear operator.
    /// Side refers to the side on which this operator appears.
    ///   Side::Left:  C = alpha * op(A) * op(S) + beta * C
    ///   Side::Right: C = alpha * op(S) * op(A) + beta * C
    /// With a sparse S this reads the whole matrix, which must have the operator's dimensions.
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
        if constexpr (requires { S.buff; S.layout; S.dist; }) {
            // Dense sketch operator: extract buffer and use SpMM directly
            if (S.buff == nullptr) {
                RandBLAS::fill_dense(S);
            }
            // Handle layout mismatch
            Op adjusted_trans = trans_S;
            if (S.layout != layout) {
                adjusted_trans = (trans_S == Op::NoTrans) ? Op::Trans : Op::NoTrans;
            }
            (*this)(side, layout, trans_A, adjusted_trans, m, n, k, alpha, S.buff, S.dist.dim_major, beta, C, ldc);
        } else {
            // Sparse sketch operator: both paths read A_sp whole, so it must have the operator's
            // dimensions (a COO window of a larger matrix is not supported here).
            randlapack_require(A_sp.n_rows == n_rows && A_sp.n_cols == n_cols)
                << "SparseLinOp sketch with a sparse S: the operator is " << n_rows << " x " << n_cols
                << " but its matrix is " << A_sp.n_rows << " x " << A_sp.n_cols;
            auto [rows_A, cols_A] = (side == Side::Left) ? RandBLAS::dims_before_op(m, k, trans_A)
                                                         : RandBLAS::dims_before_op(k, n, trans_A);
            randlapack_require(rows_A == n_rows) << "op(A) row dim inferred from (m, n, k, side, trans_A) is " << rows_A << " but operator n_rows=" << n_rows;
            randlapack_require(cols_A == n_cols) << "op(A) col dim inferred from (m, n, k, side, trans_A) is " << cols_A << " but operator n_cols=" << n_cols;
            if (layout == Layout::ColMajor) randlapack_require(ldc >= m) << "ldc=" << ldc << " < m=" << m << " (ldc must be >= m under ColMajor)";
            else randlapack_require(ldc >= n) << "ldc=" << ldc << " < n=" << n << " (ldc must be >= n under RowMajor)";
            // spgemm and the sketch_general overload below take a sparse sketch only at the requested size.
            auto [rows_S, cols_S] = (side == Side::Left) ? RandBLAS::dims_before_op(k, n, trans_S) : RandBLAS::dims_before_op(m, k, trans_S);
            randlapack_require(S.n_rows == rows_S && S.n_cols == cols_S)
                << "the sparse sketch is " << S.n_rows << " by " << S.n_cols << ", but (m, n, k, side, trans_S) need it to be " << rows_S << " by " << cols_S;
            require_densifiable(A_sp, "SparseLinOp sketch with a sparse S");

            // spgemm when available; it reads A_sp as zero-based, so a one-based (COO) A_sp takes
            // the fallback.
            #if defined(RandBLAS_HAS_MKL)
            if (zero_based(A_sp)) {
                if (S.nnz < 0)
                    RandBLAS::fill_sparse(S);
                auto S_coo = RandBLAS::coo_view_of_skop(S);
                if (side == Side::Left && trans_S == Op::NoTrans) {
                    RandBLAS::spgemm(layout, trans_A, alpha, A_sp, S_coo, beta, C, ldc);
                    return;
                }
                if (side == Side::Right && trans_A == Op::NoTrans) {
                    RandBLAS::spgemm(layout, trans_S, alpha, S_coo, A_sp, beta, C, ldc);
                    return;
                }
            }
            #endif

            // Fallback: densify A_sp and use sketch_general.
            auto A_dense = RandLAPACK::util::make_buffer<T>(RandLAPACK::util::checked_mul(n_rows, n_cols));
            int64_t lda = (layout == Layout::ColMajor) ? n_rows : n_cols;
            RandLAPACK::util::sparse_to_dense(A_sp, layout, A_dense.get());
            if (side == Side::Left)
                RandBLAS::sketch_general(layout, trans_A, trans_S, m, n, k, alpha, A_dense.get(), lda, S, beta, C, ldc);
            else
                RandBLAS::sketch_general(layout, trans_S, trans_A, m, n, k, alpha, S, A_dense.get(), lda, beta, C, ldc);
        }
    }

    /// Below this many entries touched (zeroed plus scattered), a loop of materialize_cols runs
    /// on the calling thread.
    static constexpr int64_t kMaterializeColsParallelMin = int64_t(1) << 15;

    /// @brief Write columns [col_start, col_start + col_count) of A into the column-major buf
    /// (ldb >= n_rows) with no product (see HasMaterializeCols): those columns are zeroed, then
    /// every stored entry in range is added, so duplicates are summed. Rows n_rows..ldb-1 of buf
    /// are not written. Like the sparse-dense products, a COO operator reads the leading
    /// n_rows x n_cols window of a larger matrix. A one-based COO matrix is read, as
    /// sparse_to_dense reads it; a one-based CSR or CSC matrix is rejected.
    void materialize_cols(int64_t col_start, int64_t col_count, T* buf, int64_t ldb) const {
        using CSR = RandBLAS::sparse_data::CSRMatrix<T, sint_t>;
        using CSC = RandBLAS::sparse_data::CSCMatrix<T, sint_t>;
        using COO = RandBLAS::sparse_data::COOMatrix<T, sint_t>;
        constexpr bool is_coo = std::is_same_v<SpMat, COO>;
        constexpr bool is_csc = std::is_same_v<SpMat, CSC>;
        randlapack_require(col_start >= 0 && col_start <= n_cols
                           && col_count >= 0 && col_count <= n_cols - col_start)
            << "SparseLinOp::materialize_cols: col_start=" << col_start << ", col_count="
            << col_count << " must select columns within [0, " << n_cols << ")";
        randlapack_require(ldb >= n_rows) << "SparseLinOp::materialize_cols: ldb=" << ldb
                                          << " must be >= n_rows=" << n_rows;
        randlapack_require(is_coo ? (A_sp.n_rows >= n_rows && A_sp.n_cols >= n_cols)
                                  : (A_sp.n_rows == n_rows && A_sp.n_cols == n_cols))
            << "SparseLinOp::materialize_cols: the operator is " << n_rows << " x " << n_cols
            << " but its matrix is " << A_sp.n_rows << " x " << A_sp.n_cols
            << (is_coo ? " (a COO matrix may be larger)" : "");
        randlapack_require(is_coo || A_sp.index_base == RandBLAS::sparse_data::IndexBase::Zero)
            << "SparseLinOp::materialize_cols: a one-based (IndexBase::One) CSR or CSC matrix is"
            << " not supported; RandBLAS reads those zero-based only";
        if (col_count == 0 || n_rows == 0) return;   // nothing to write

        // Each output entry is written by one thread, which adds its duplicates in storage
        // order, so the result does not depend on the thread count.
        #if defined(RandBLAS_HAS_OpenMP)
        const int64_t max_t = omp_get_max_threads();
        #else
        const int64_t max_t = 1;
        #endif
        auto threads = [&](int64_t items, int64_t touched) {
            return (max_t > 1 && touched >= kMaterializeColsParallelMin) ? (int)std::min(max_t, items) : 1;
        };
        const int64_t fill = n_rows * col_count;
        if (!is_csc || A_sp.nnz == 0) {
            const int nt = threads(col_count, fill);
            (void) nt;   // read only by the OpenMP pragma
            #pragma omp parallel for num_threads(nt) schedule(static) if(nt > 1)
            for (int64_t j = 0; j < col_count; ++j)
                std::fill_n(buf + j * ldb, n_rows, (T)0);
            if (A_sp.nnz == 0) return;   // the index arrays of an empty matrix may be null
        }
        if constexpr (is_csc) {
            // Each column is zeroed and filled by one thread.
            const int64_t in_cols = A_sp.colptr[col_start + col_count] - A_sp.colptr[col_start];
            const int nt = threads(col_count, fill + in_cols);
            (void) nt;
            #pragma omp parallel for num_threads(nt) schedule(static) if(nt > 1)
            for (int64_t j = 0; j < col_count; ++j) {
                T* col = buf + j * ldb;
                std::fill_n(col, n_rows, (T)0);
                for (int64_t ell = A_sp.colptr[col_start + j]; ell < A_sp.colptr[col_start + j + 1]; ++ell)
                    col[A_sp.rowidxs[ell]] += A_sp.vals[ell];
            }
        } else if constexpr (std::is_same_v<SpMat, CSR>) {
            // Each row is scanned in full by one thread: its column indices need not be sorted.
            const int nt = threads(n_rows, A_sp.nnz);
            (void) nt;
            #pragma omp parallel for num_threads(nt) schedule(static) if(nt > 1)
            for (int64_t i = 0; i < n_rows; ++i)
                for (int64_t ell = A_sp.rowptr[i]; ell < A_sp.rowptr[i + 1]; ++ell) {
                    const int64_t j = (int64_t)A_sp.colidxs[ell] - col_start;
                    if (j >= 0 && j < col_count) buf[i + j * ldb] += A_sp.vals[ell];
                }
        } else if constexpr (is_coo) {
            const int64_t base = (A_sp.index_base == RandBLAS::sparse_data::IndexBase::One) ? 1 : 0;
            for (int64_t ell = 0; ell < A_sp.nnz; ++ell) {   // serial: entries in any order
                const int64_t i = (int64_t)A_sp.rows[ell] - base;
                const int64_t j = (int64_t)A_sp.cols[ell] - base - col_start;
                if (i >= 0 && i < n_rows && j >= 0 && j < col_count) buf[i + j * ldb] += A_sp.vals[ell];
            }
        } else {
            static_assert(!std::is_same_v<SpMat, SpMat>,
                "materialize_cols only supports CSR, CSC, and COO sparse formats");
        }
    }

    /// @brief Extract a row block [row_start, row_start + row_count).
    SparseLinOp row_block(int64_t row_start, int64_t row_count) const {
        using CSR = RandBLAS::sparse_data::CSRMatrix<T, sint_t>;
        using CSC = RandBLAS::sparse_data::CSCMatrix<T, sint_t>;
        if constexpr (std::is_same_v<SpMat, CSR>) {
            auto blk = std::make_shared<CSRRowBlockView<T, sint_t>>(
                csr_row_block(A_sp, row_start, row_count));
            auto view = blk->as_csr();
            return SparseLinOp(row_count, A_sp.n_cols,
                               std::move(view), std::move(blk));
        } else if constexpr (std::is_same_v<SpMat, CSC>) {
            auto blk = std::make_shared<CSCRowBlock<T, sint_t>>(
                csc_row_block(A_sp, row_start, row_count));
            auto view = blk->as_csc();
            return SparseLinOp(row_count, A_sp.n_cols,
                               std::move(view), std::move(blk));
        } else {
            static_assert(!std::is_same_v<SpMat, SpMat>,
                "row_block is only supported for CSR and CSC sparse formats");
        }
    }

    /// @brief Extract a column block [col_start, col_start + col_count).
    SparseLinOp col_block(int64_t col_start, int64_t col_count) const {
        using CSR = RandBLAS::sparse_data::CSRMatrix<T, sint_t>;
        using CSC = RandBLAS::sparse_data::CSCMatrix<T, sint_t>;
        if constexpr (std::is_same_v<SpMat, CSR>) {
            auto blk = std::make_shared<CSRColBlock<T, sint_t>>(
                csr_col_block(A_sp, col_start, col_count));
            auto view = blk->as_csr();
            return SparseLinOp(A_sp.n_rows, col_count,
                               std::move(view), std::move(blk));
        } else if constexpr (std::is_same_v<SpMat, CSC>) {
            auto blk = std::make_shared<CSCColBlockView<T, sint_t>>(
                csc_col_block(A_sp, col_start, col_count));
            auto view = blk->as_csc();
            return SparseLinOp(A_sp.n_rows, col_count,
                               std::move(view), std::move(blk));
        } else {
            static_assert(!std::is_same_v<SpMat, SpMat>,
                "col_block is only supported for CSR and CSC sparse formats");
        }
    }

    /// @brief Extract a submatrix at (row_start, col_start).
    SparseLinOp submatrix(int64_t row_start, int64_t col_start,
                          int64_t row_count, int64_t col_count) const {
        using CSR = RandBLAS::sparse_data::CSRMatrix<T, sint_t>;
        using CSC = RandBLAS::sparse_data::CSCMatrix<T, sint_t>;
        if constexpr (std::is_same_v<SpMat, CSR>) {
            // Step 1: natural row-block (O(row_count), temporary view)
            auto row_view = csr_row_block(A_sp, row_start, row_count);
            auto row_csr = row_view.as_csr();
            // Step 2: cross-direction col extraction (O(block_nnz), full copy)
            auto blk = std::make_shared<CSRColBlock<T, sint_t>>(
                csr_col_block(row_csr, col_start, col_count));
            auto view = blk->as_csr();
            return SparseLinOp(row_count, col_count,
                               std::move(view), std::move(blk));
        } else if constexpr (std::is_same_v<SpMat, CSC>) {
            // Step 1: natural col-block (O(col_count), temporary view)
            auto col_view = csc_col_block(A_sp, col_start, col_count);
            auto col_csc = col_view.as_csc();
            // Step 2: cross-direction row extraction (O(block_nnz), full copy)
            auto blk = std::make_shared<CSCRowBlock<T, sint_t>>(
                csc_row_block(col_csc, row_start, row_count));
            auto view = blk->as_csc();
            return SparseLinOp(row_count, col_count,
                               std::move(view), std::move(blk));
        } else {
            static_assert(!std::is_same_v<SpMat, SpMat>,
                "submatrix is only supported for CSR and CSC sparse formats");
        }
    }
};

} // end namespace RandLAPACK::linops
