// Operators follow the BLAS rule: with beta == 0 they do not read C, so drivers may pass uninitialized
// scratch as C. Each in-tree general operator is applied to a NaN-filled C and must give the result it gives
// for a zero-filled C.

#include "RandLAPACK.hh"
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <memory>
#include <vector>

namespace {
using RandLAPACK::linops::DenseLinOp;
using RandLAPACK::linops::SparseLinOp;
using RandLAPACK::linops::CompositeOperator;
using RandLAPACK::linops::DowndatableLinOp;
using CSR = RandBLAS::sparse_data::CSRMatrix<double>;
using CSC = RandBLAS::sparse_data::CSCMatrix<double>;
using COO = RandBLAS::sparse_data::COOMatrix<double>;

constexpr double NaN = std::numeric_limits<double>::quiet_NaN();

std::vector<double> gaussian(int64_t rows, int64_t cols, uint32_t key) {
    std::vector<double> a(rows * cols);
    RandBLAS::RNGState<> state(key);
    RandBLAS::fill_dense(RandBLAS::DenseDist(rows, cols), a.data(), state);
    return a;
}

// About half the entries of a Gaussian, set to zero.
std::vector<double> sparse_pattern(int64_t rows, int64_t cols, uint32_t key) {
    auto a = gaussian(rows, cols, key);
    for (size_t i = 0; i < a.size(); ++i)
        if (i % 2 == 1 || i % 7 == 3) a[i] = 0.0;
    return a;
}

// Applies op(A) to a Gaussian B with beta = 0 into a NaN-filled and a zero-filled C (with padding), and
// checks that both give the same finite result.
template <typename LinOp>
void check_beta_zero(LinOp& A, Layout layout, Op trans) {
    const int64_t rows = trans == Op::NoTrans ? A.n_rows : A.n_cols;
    const int64_t inner = trans == Op::NoTrans ? A.n_cols : A.n_rows;
    const int64_t n = 3;
    const bool col = layout == Layout::ColMajor;
    const int64_t ldb = col ? inner : n;
    const int64_t ldc = col ? rows + 2 : n + 2;
    const int64_t c_len = col ? ldc * n : ldc * rows;
    const auto B = gaussian(inner, n, 41);
    std::vector<double> C_nan(c_len, NaN), C_zero(c_len, 0.0);
    A(layout, trans, Op::NoTrans, rows, n, inner, 1.5, B.data(), ldb, 0.0, C_nan.data(), ldc);
    A(layout, trans, Op::NoTrans, rows, n, inner, 1.5, B.data(), ldb, 0.0, C_zero.data(), ldc);
    double scale = 0;
    for (int64_t i = 0; i < rows; ++i)
        for (int64_t j = 0; j < n; ++j)
            scale = std::max(scale, std::abs(C_zero[col ? i + ldc * j : j + ldc * i]));
    ASSERT_GT(scale, 0.0);
    for (int64_t i = 0; i < rows; ++i)
        for (int64_t j = 0; j < n; ++j) {
            const int64_t p = col ? i + ldc * j : j + ldc * i;
            ASSERT_TRUE(std::isfinite(C_nan[p])) << "C(" << i << ", " << j << ") read at beta = 0";
            EXPECT_NEAR(C_nan[p], C_zero[p], 1e-14 * scale);
        }
}

template <typename LinOp>
void check_both_ops(LinOp& A, Layout layout) {
    check_beta_zero(A, layout, Op::NoTrans);
    check_beta_zero(A, layout, Op::Trans);
}
} // namespace

TEST(TestLinOpBetaZero, dense) {
    const int64_t m = 9, n = 6;
    const auto a = gaussian(m, n, 1);
    DenseLinOp<double> col(m, n, a.data(), m, Layout::ColMajor);
    check_both_ops(col, Layout::ColMajor);
    DenseLinOp<double> row(m, n, a.data(), n, Layout::RowMajor);
    check_both_ops(row, Layout::RowMajor);
}

TEST(TestLinOpBetaZero, sparse) {
    const int64_t m = 9, n = 6;
    auto a = sparse_pattern(m, n, 2);
    CSR csr(m, n);
    RandBLAS::sparse_data::csr::dense_to_csr<double>(Layout::ColMajor, a.data(), 0.0, csr);
    CSC csc(m, n);
    RandBLAS::sparse_data::csc::dense_to_csc<double>(Layout::ColMajor, a.data(), 0.0, csc);
    COO coo(m, n);
    RandBLAS::sparse_data::coo::dense_to_coo<double>(Layout::ColMajor, a.data(), 0.0, coo);
    SparseLinOp<CSR> A_csr(m, n, csr);
    SparseLinOp<CSC> A_csc(m, n, csc);
    SparseLinOp<COO> A_coo(m, n, coo);
    for (Layout layout : {Layout::ColMajor, Layout::RowMajor}) {
        check_both_ops(A_csr, layout);
        check_both_ops(A_csc, layout);
        check_both_ops(A_coo, layout);
    }
}

TEST(TestLinOpBetaZero, composite) {
    const int64_t m = 9, r = 4, n = 6;
    const auto l = gaussian(m, r, 3), rr = gaussian(r, n, 4);
    DenseLinOp<double> L(m, r, l.data(), m, Layout::ColMajor), R(r, n, rr.data(), r, Layout::ColMajor);
    CompositeOperator<DenseLinOp<double>, DenseLinOp<double>> dense_dense(m, n, L, R);
    check_both_ops(dense_dense, Layout::ColMajor);

    auto s = sparse_pattern(m, r, 5);
    CSR csr(m, r);
    RandBLAS::sparse_data::csr::dense_to_csr<double>(Layout::ColMajor, s.data(), 0.0, csr);
    SparseLinOp<CSR> S(m, r, csr);
    CompositeOperator<SparseLinOp<CSR>, DenseLinOp<double>> sparse_dense(m, n, S, R);
    check_both_ops(sparse_dense, Layout::ColMajor);
}

TEST(TestLinOpBetaZero, downdatable) {
    const int64_t m = 9, n = 6, rank = 2;
    const auto a = gaussian(m, n, 6), e = gaussian(m, rank, 7), f = gaussian(n, rank, 8);
    DenseLinOp<double> col(m, n, a.data(), m, Layout::ColMajor);
    DowndatableLinOp<double, DenseLinOp<double>> D(col, rank);
    check_both_ops(D, Layout::ColMajor);   // rank 0: the base operator alone
    D.set_factors(e.data(), f.data(), rank);
    check_both_ops(D, Layout::ColMajor);
    DenseLinOp<double> row(m, n, a.data(), n, Layout::RowMajor);
    DowndatableLinOp<double, DenseLinOp<double>> D_row(row, rank);
    D_row.set_factors(e.data(), f.data(), rank);
    check_both_ops(D_row, Layout::RowMajor);
}
