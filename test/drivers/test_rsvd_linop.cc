#include "rl_rsvd.hh"
#include "rl_sparse_linop.hh"
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <new>
#include <string>
#include <vector>

namespace {
using RNG = RandBLAS::DefaultRNG;
using RandLAPACK::Status;
using RandLAPACK::QBStop;
using RSVD = RandLAPACK::RSVD<double, RNG>;
using QB = RandLAPACK::QB<double, RNG>;

// Installs a fault hook for the scope of a test and removes it on exit.
struct FaultHook {
    explicit FaultHook(std::function<bool(const char*)> f) { RandLAPACK::test_hooks::fault = std::move(f); }
    ~FaultHook() { RandLAPACK::test_hooks::fault = nullptr; }
};

// Householder everywhere, so that no stage fails on its own.
template <typename T>
typename RandLAPACK::RSVD<T, RNG>::Options hqr_options(int64_t passes, int64_t block, T tol, bool orth_check) {
    typename RandLAPACK::RSVD<T, RNG>::Options o;
    o.qb.rf.rs.passes = passes;
    o.qb.rf.rs.passes_per_stab = 1;
    o.qb.rf.rs.stab = RandLAPACK::StabMethod::hqr;
    o.qb.rf.orth = RandLAPACK::OrthMethod::hqr;
    o.qb.orth = RandLAPACK::OrthMethod::hqr;
    o.qb.orth_check = orth_check;
    o.qb.block_size = block;
    o.qb.tol = tol;
    return o;
}

template <typename T>
void check_sparse_rsvd() {
    // An exactly rank-three sparse matrix. A missing factor or zero result
    // cannot pass reconstruction; block size two also exercises a short tail.
    constexpr int64_t m = 8, n = 6, rank = 3;
    std::vector<T> a(m*n, 0);
    a[0] = 4; a[1 + m] = 2; a[2 + 2*m] = 1;
    RandBLAS::sparse_data::CSCMatrix<T> csc(m,n);
    RandBLAS::sparse_data::csc::dense_to_csc<T>(Layout::ColMajor, a.data(), T(0), csc);
    const std::vector<T> saved_values(csc.vals, csc.vals + csc.nnz);
    const std::vector<int64_t> saved_rows(csc.rowidxs, csc.rowidxs + csc.nnz);
    const std::vector<int64_t> saved_columns(csc.colptr, csc.colptr + n + 1);
    RandLAPACK::linops::SparseLinOp<decltype(csc)> op(m,n,csc);
    const T norm = std::sqrt(T(21));
    const T bound = 200 * std::numeric_limits<T>::epsilon();
    for (int64_t passes : {0, 1, 2, 3}) {
        RandLAPACK::RSVD<T,RNG> rsvd(hqr_options<T>(passes, 2, bound, true));
        auto state = RandBLAS::RNGState<RNG>();
        ASSERT_EQ(rsvd.call(op,norm,rank,state),Status::Success);
        const int64_t k = rsvd.info().rank;
        ASSERT_EQ(k,rank);
        const T *u = rsvd.U().data, *s = rsvd.S().data, *v = rsvd.V().data;
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t i = 0; i < m; ++i) {
                T reconstructed = 0;
                for (int64_t l = 0; l < k; ++l)
                    reconstructed += u[i + m*l] * s[l] * v[j + n*l];
                EXPECT_NEAR(reconstructed,a[i + m*j],bound);
            }
        }
        EXPECT_TRUE(std::equal(saved_values.begin(), saved_values.end(), csc.vals));
        EXPECT_TRUE(std::equal(saved_rows.begin(), saved_rows.end(), csc.rowidxs));
        EXPECT_TRUE(std::equal(saved_columns.begin(), saved_columns.end(), csc.colptr));
    }
}

// Throws the given exception from its apply number `throw_at` (1-based); applies before that are those of
// the wrapped dense matrix. Exercises exceptions after workspace and factors have been allocated.
template <typename Exception>
struct ThrowingOperator {
    using scalar_t = double;
    const int64_t n_rows, n_cols;
    RandLAPACK::linops::DenseLinOp<double> inner;
    int64_t throw_at;
    int64_t applies = 0;
    ThrowingOperator(int64_t m, int64_t n, const double* a, int64_t throw_at)
        : n_rows(m), n_cols(n), inner(m, n, a, m, Layout::ColMajor), throw_at(throw_at) {}
    void operator()(Layout layout, Op ta, Op tb, int64_t m, int64_t n, int64_t k, double alpha,
                    const double* B, int64_t ldb, double beta, double* C, int64_t ldc) {
        if (++applies == throw_at)
            throw Exception();
        inner(layout, ta, tb, m, n, k, alpha, B, ldb, beta, C, ldc);
    }
};
struct OperatorFailure {};

// A = diag(r, r-1, ..., 1, 0, ..., 0), an exactly rank-r n x n matrix; returns ||A||_F.
double diagonal_low_rank(int64_t n, int64_t r, std::vector<double>& a) {
    a.assign(n * n, 0.0);
    double norm_sq = 0;
    for (int64_t i = 0; i < r; ++i) {
        a[i + n * i] = double(r - i);
        norm_sq += a[i + n * i] * a[i + n * i];
    }
    return std::sqrt(norm_sq);
}

double max_reconstruction_error(int64_t n, int64_t k, const std::vector<double>& a,
                                const double* q, const double* bt) {
    double err = 0;
    for (int64_t j = 0; j < n; ++j)
        for (int64_t i = 0; i < n; ++i) {
            double qb = 0;
            for (int64_t l = 0; l < k; ++l)
                qb += q[i + n * l] * bt[j + n * l];
            const double d = std::abs(qb - a[i + n * j]);
            if (std::isnan(d))
                return d;
            err = std::max(err, d);
        }
    return err;
}

void expect_empty_factors(const RSVD& rsvd) {
    EXPECT_EQ(rsvd.info().rank, 0);
    EXPECT_EQ(rsvd.U().cols, 0);
    EXPECT_EQ(rsvd.S().rows, 0);
    EXPECT_EQ(rsvd.V().cols, 0);
}
} // namespace

TEST(TestRSVDLinearOperator, SparseFloat) { check_sparse_rsvd<float>(); }
TEST(TestRSVDLinearOperator, SparseDouble) { check_sparse_rsvd<double>(); }

// Explicit deflation needs dense storage; a value outside an enum is rejected, before any allocation.
TEST(TestRSVDLinearOperator, RejectsUnsupportedOptions) {
    double a[] = {2, 0, 0, 1};
    RandBLAS::sparse_data::CSCMatrix<double> csc(2, 2);
    RandBLAS::sparse_data::csc::dense_to_csc<double>(Layout::ColMajor, a, 0.0, csc);
    RandLAPACK::linops::SparseLinOp<decltype(csc)> sparse(2, 2, csc);
    auto state = RandBLAS::RNGState<RNG>();
    RSVD rsvd(hqr_options<double>(0, 1, 1e-8, false));
    rsvd.options().qb.deflation = RandLAPACK::Deflation::explicit_copy;
    EXPECT_THROW((void) rsvd.call(sparse, std::sqrt(5.0), 1, state), RandLAPACK::Error);
    EXPECT_THROW((void) rsvd.workspace_size(sparse, 1), RandLAPACK::Error);
    RandLAPACK::linops::DenseLinOp<double> row_major(2, 2, a, 2, Layout::RowMajor);
    EXPECT_THROW((void) rsvd.call(row_major, std::sqrt(5.0), 1, state), RandLAPACK::Error);

    rsvd.options() = hqr_options<double>(0, 1, 1e-8, false);
    rsvd.options().qb.deflation = static_cast<RandLAPACK::Deflation>(7);
    EXPECT_THROW((void) rsvd.call(2, 2, a, 2, 1, state), RandLAPACK::Error);
    rsvd.options() = hqr_options<double>(0, 1, 1e-8, false);
    rsvd.options().qb.orth = static_cast<RandLAPACK::OrthMethod>(7);
    EXPECT_THROW((void) rsvd.call(2, 2, a, 2, 1, state), RandLAPACK::Error);
    rsvd.options() = hqr_options<double>(0, 1, 1e-8, false);
    rsvd.options().qb.rf.orth = static_cast<RandLAPACK::OrthMethod>(7);
    EXPECT_THROW((void) rsvd.call(2, 2, a, 2, 1, state), RandLAPACK::Error);
    rsvd.options() = hqr_options<double>(0, 1, 1e-8, false);
    rsvd.options().qb.rf.rs.stab = static_cast<RandLAPACK::StabMethod>(7);
    EXPECT_THROW((void) rsvd.call(2, 2, a, 2, 1, state), RandLAPACK::Error);
    EXPECT_EQ(rsvd.workspace_bytes(), 0u);
}

// A zero operator with a positive norm makes the range finder's CholQR meet a zero Gram, so QB fails on its
// first block and GESDD is never reached.
TEST(TestRSVDLinearOperator, ReturnsRangeFinderFailureWithoutCallingSVD) {
    double a[] = {0, 0, 0, 0};
    RandLAPACK::linops::DenseLinOp<double> op(2,2,a,2,Layout::ColMajor);
    auto o = hqr_options<double>(0, 1, 1e-8, false);
    o.qb.rf.orth = RandLAPACK::OrthMethod::cholqr;
    RSVD rsvd(o);
    bool svd_reached = false;
    FaultHook hook([&](const char* name) { svd_reached |= std::string(name) == "rsvd.gesdd"; return false; });
    auto state = RandBLAS::RNGState<RNG>();
    EXPECT_EQ(rsvd.call(op,1.0,1,state),Status::CholeskyFailure);
    EXPECT_EQ(rsvd.info().qb.stop_reason, QBStop::range_finder);
    EXPECT_EQ(rsvd.info().qb.rank, 0);
    EXPECT_FALSE(svd_reached);
    expect_empty_factors(rsvd);
}

TEST(TestRSVDLinearOperator, RejectsInvalidInputsBeforeAllocating) {
    double a[] = {2, 0, 0, 1};
    RandLAPACK::linops::DenseLinOp<double> op(2,2,a,2,Layout::ColMajor);
    RSVD rsvd(hqr_options<double>(0, 1, 1e-8, false));
    auto state = RandBLAS::RNGState<RNG>();
    EXPECT_THROW((void) rsvd.call(op,1.0,0,state), RandLAPACK::Error);
    EXPECT_THROW((void) rsvd.call(op,1.0,3,state), RandLAPACK::Error);
    EXPECT_THROW((void) rsvd.call(op,0.0,1,state), RandLAPACK::Error);
    EXPECT_THROW((void) rsvd.call(op,std::numeric_limits<double>::infinity(),1,state), RandLAPACK::Error);
    EXPECT_THROW((void) rsvd.call(2,2,a,2,3,state), RandLAPACK::Error);        // k > min(m, n)
    EXPECT_THROW((void) rsvd.call(2,2,a,1,1,state), RandLAPACK::Error);        // lda < m
    EXPECT_THROW((void) rsvd.call(2,2,nullptr,2,1,state), RandLAPACK::Error);
    rsvd.options().qb.block_size = 0;
    EXPECT_THROW((void) rsvd.call(op,1.0,1,state), RandLAPACK::Error);
    rsvd.options().qb.block_size = 1;
    rsvd.options().qb.rf.rs.passes_per_stab = 0;
    EXPECT_THROW((void) rsvd.call(op,1.0,1,state), RandLAPACK::Error);
    rsvd.options().qb.rf.rs.passes_per_stab = 1;
    rsvd.options().qb.rf.rs.passes = -1;
    EXPECT_THROW((void) rsvd.call(op,1.0,1,state), RandLAPACK::Error);
    rsvd.options().qb.rf.rs.passes = 0;
    rsvd.options().qb.tol = -1.0;
    EXPECT_THROW((void) rsvd.call(op,1.0,1,state), RandLAPACK::Error);
    rsvd.options().qb.tol = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW((void) rsvd.call(op,1.0,1,state), RandLAPACK::Error);
    EXPECT_EQ(rsvd.workspace_bytes(), 0u);
    expect_empty_factors(rsvd);
}

// Calls rsvd on A = diag(2, 1) through the operator entry point (path 0) or the dense one (path 1).
Status call_diag(RSVD& rsvd, int path, int64_t k) {
    static double a[] = {2, 0, 0, 1};
    RandLAPACK::linops::DenseLinOp<double> op(2,2,a,2,Layout::ColMajor);
    auto state = RandBLAS::RNGState<RNG>();
    return path == 0 ? rsvd.call(op,std::sqrt(5.0),k,state) : rsvd.call(2,2,a,2,k,state);
}

TEST(TestRSVDLinearOperator, ReportsBlockOrthogonalityFailure) {
    for (int path : {0, 1}) {
        RSVD rsvd(hqr_options<double>(0, 1, 1e-8, true));
        FaultHook hook([](const char* name) { return std::string(name) == "qb.block_orthogonality"; });
        EXPECT_EQ(call_diag(rsvd, path, 1), Status::OrthogonalizationFailure);
        EXPECT_EQ(rsvd.info().qb.stop_reason, QBStop::block_orthogonality);
        EXPECT_EQ(rsvd.info().qb.rank, 0);
        expect_empty_factors(rsvd);
    }
}

// The check fails on the second block, so QB keeps the first.
TEST(TestRSVDLinearOperator, ReportsBasisOrthogonalityFailure) {
    for (int path : {0, 1}) {
        RSVD rsvd(hqr_options<double>(0, 1, 1e-8, true));
        int queries = 0;
        FaultHook hook([&](const char* name) { return std::string(name) == "qb.basis_orthogonality" && ++queries == 2; });
        EXPECT_EQ(call_diag(rsvd, path, 2), Status::OrthogonalizationFailure);
        EXPECT_EQ(rsvd.info().qb.stop_reason, QBStop::basis_orthogonality);
        EXPECT_EQ(rsvd.info().qb.rank, 1);
        expect_empty_factors(rsvd);
    }
}

// Dense QB used to discard this status and continue with an unorthonormalized block.
TEST(TestRSVDLinearOperator, ReportsReorthogonalizationFailure) {
    for (int path : {0, 1}) {
        RSVD rsvd(hqr_options<double>(0, 1, 1e-8, true));
        FaultHook hook([](const char* name) { return std::string(name) == "qb.reorthogonalization"; });
        EXPECT_EQ(call_diag(rsvd, path, 2), Status::CholeskyFailure);
        EXPECT_EQ(rsvd.info().qb.stop_reason, QBStop::reorthogonalization);
        EXPECT_EQ(rsvd.info().qb.rank, 1);
        expect_empty_factors(rsvd);
    }
}

TEST(TestRSVDLinearOperator, ReportsSVDNonconvergence) {
    for (int path : {0, 1}) {
        RSVD rsvd(hqr_options<double>(2, 1, 1e-8, false));
        FaultHook hook([](const char* name) { return std::string(name) == "rsvd.gesdd"; });
        EXPECT_EQ(call_diag(rsvd, path, 2), Status::NotConverged);
        EXPECT_GT(rsvd.info().svd_info, 0);
        EXPECT_EQ(rsvd.info().qb.rank, 2);
        expect_empty_factors(rsvd);
    }
}

// k = 1 on a rank-two matrix: QB stops at the rank limit with a usable rank-one factorization.
TEST(TestRSVDLinearOperator, ReturnsUsableApproximationWhenRankLimitIsReached) {
    double a[] = {2, 0, 0, 1};
    RandLAPACK::linops::DenseLinOp<double> op(2,2,a,2,Layout::ColMajor);
    RSVD rsvd(hqr_options<double>(20, 1, 1e-8, true));
    auto state = RandBLAS::RNGState<RNG>();
    ASSERT_EQ(rsvd.call(op,std::sqrt(5.0),1,state),Status::Success);
    EXPECT_EQ(rsvd.info().qb.stop_reason, QBStop::rank_limit);
    ASSERT_EQ(rsvd.info().rank,1);
    const double *u = rsvd.U().data, *s = rsvd.S().data, *v = rsvd.V().data;
    EXPECT_NEAR(s[0],2.0,1e-10);
    EXPECT_NEAR(u[0]*s[0]*v[0],2.0,1e-10);
    EXPECT_NEAR(u[0]*s[0]*v[1],0.0,1e-5);
    EXPECT_NEAR(u[1]*s[0]*v[0],0.0,1e-5);
    EXPECT_NEAR(u[1]*s[0]*v[1],0.0,1e-10);
}

// With ||A||_F understated as 1 for A = diag(2, 1), the estimate after one block is sqrt(||B_1||^2 - 1) <=
// sqrt(3) and after two it is sqrt(5 - 1) = 2: the estimate grows, and QB keeps the first block, which twenty
// power passes align with e_1.
TEST(TestRSVDLinearOperator, ReturnsUsablePrefixWhenQBErrorEstimateGrows) {
    double a[] = {2, 0, 0, 1};
    RandLAPACK::linops::DenseLinOp<double> op(2,2,a,2,Layout::ColMajor);
    QB qb(hqr_options<double>(20, 1, 1e-8, false).qb);
    auto state = RandBLAS::RNGState<RNG>();
    ASSERT_EQ(qb.call(op,1.0,2,state),Status::Success);
    EXPECT_EQ(qb.info().stop_reason, QBStop::error_grew);
    ASSERT_EQ(qb.info().rank,1);
    EXPECT_EQ(qb.Q().cols, 1);
    RSVD rsvd(hqr_options<double>(20, 1, 1e-8, false));
    ASSERT_EQ(rsvd.call(op,1.0,2,state),Status::Success);
    EXPECT_EQ(rsvd.info().qb.stop_reason, QBStop::error_grew);
    ASSERT_EQ(rsvd.info().rank,1);
    const double *u = rsvd.U().data, *s = rsvd.S().data, *v = rsvd.V().data;
    EXPECT_NEAR(s[0],2.0,1e-10);
    EXPECT_NEAR(u[0]*s[0]*v[0],2.0,1e-10);
    EXPECT_NEAR(u[0]*s[0]*v[1],0.0,1e-5);
    EXPECT_NEAR(u[1]*s[0]*v[0],0.0,1e-5);
    EXPECT_NEAR(u[1]*s[0]*v[1],0.0,1e-10);
}

// Invalid arguments throw before the previous call's factors are touched.
TEST(TestRSVDLinearOperator, PreservesFactorsOnInvalidUse) {
    double a[] = {2, 0, 0, 1};
    RandLAPACK::linops::DenseLinOp<double> op(2,2,a,2,Layout::ColMajor);
    RSVD rsvd(hqr_options<double>(2, 1, 1e-8, true));
    auto state = RandBLAS::RNGState<RNG>();
    ASSERT_EQ(rsvd.call(op,std::sqrt(5.0),2,state),Status::Success);
    const std::vector<double> s(rsvd.S().data, rsvd.S().data + 2);
    const double* data = rsvd.S().data;
    EXPECT_THROW((void) rsvd.call(op,0.0,1,state),RandLAPACK::Error);
    EXPECT_THROW((void) rsvd.call(2,2,a,1,1,state),RandLAPACK::Error);       // lda < m
    EXPECT_THROW((void) rsvd.call(2,2,nullptr,2,1,state),RandLAPACK::Error);
    rsvd.options().qb.tol = -1.0;
    EXPECT_THROW((void) rsvd.call(op,1.0,1,state),RandLAPACK::Error);
    EXPECT_EQ(rsvd.info().rank, 2);
    EXPECT_EQ(rsvd.S().data, data);
    EXPECT_TRUE(std::equal(s.begin(), s.end(), rsvd.S().data));
}

// An exception from the operator, or one standing in for an allocation or LAPACK failure, leaves after the
// factors have grown; it propagates unchanged, nothing leaks (ASan), and the object stays usable.
template <typename Exception>
void check_exception_mid_call() {
    constexpr int64_t n = 30, rank = 5;
    std::vector<double> a;
    const double norm = diagonal_low_rank(n, rank, a);
    for (int64_t throw_at : {1, 4, 9}) {
        ThrowingOperator<Exception> op(n, n, a.data(), throw_at);
        RSVD rsvd(hqr_options<double>(1, 1, 1e-6, true));
        auto state = RandBLAS::RNGState<RNG>();
        EXPECT_THROW((void) rsvd.call(op, norm, n, state), Exception);
        RandLAPACK::linops::DenseLinOp<double> dense(n, n, a.data(), n, Layout::ColMajor);
        ASSERT_EQ(rsvd.call(dense, norm, n, state), Status::Success);
        EXPECT_EQ(rsvd.info().rank, rank);
    }
}

TEST(TestRSVDLinearOperator, PropagatesOperatorExceptionAndStaysUsable) {
    check_exception_mid_call<OperatorFailure>();
}

TEST(TestRSVDLinearOperator, PropagatesAllocationExceptionAndStaysUsable) {
    check_exception_mid_call<std::bad_alloc>();
}

TEST(TestRSVDLinearOperator, PropagatesLAPACKExceptionAndStaysUsable) {
    check_exception_mid_call<lapack::Error>();
}

// QB's storage follows the rank it reaches, not the rank bound it is given.
TEST(TestQBLinearOperator, StorageScalesWithTheReachedRank) {
    constexpr int64_t n = 200, rank = 6, block = 2;
    std::vector<double> a;
    const double norm = diagonal_low_rank(n, rank, a);
    RandLAPACK::linops::DenseLinOp<double> op(n, n, a.data(), n, Layout::ColMajor);
    QB qb(hqr_options<double>(1, block, 1e-6, true).qb);
    auto state = RandBLAS::RNGState<RNG>();
    ASSERT_EQ(qb.call(op, norm, n, state), Status::Success);
    const int64_t k = qb.info().rank;
    EXPECT_EQ(k, rank);
    EXPECT_EQ(qb.info().stop_reason, QBStop::tol_reached);
    EXPECT_LE(qb.result_capacity(), std::max(block, 2 * k));
    EXPECT_LT(max_reconstruction_error(n, k, a, qb.Q().data, qb.BT().data), 1e-10);
}

// One-column blocks grow the storage to 1, 2 and 4 columns; the fourth block fits without growing.
TEST(TestQBLinearOperator, AcceptsBlocksAcrossCapacityDoublings) {
    constexpr int64_t n = 50, rank = 4;
    std::vector<double> a;
    const double norm = diagonal_low_rank(n, rank, a);
    RandLAPACK::linops::DenseLinOp<double> op(n, n, a.data(), n, Layout::ColMajor);
    QB qb(hqr_options<double>(2, 1, 1e-6, true).qb);
    auto state = RandBLAS::RNGState<RNG>();
    ASSERT_EQ(qb.call(op, norm, n, state), Status::Success);
    const int64_t k = qb.info().rank;
    EXPECT_EQ(k, rank);
    EXPECT_EQ(qb.result_capacity(), 4);
    EXPECT_LT(max_reconstruction_error(n, k, a, qb.Q().data, qb.BT().data), 1e-10);
}

// Operator QB deflates through borrowed views of its growing factors; on a matrix whose spectrum decays it
// reaches the accuracy of dense QB, which deflates an explicit copy of A.
TEST(TestQBLinearOperator, MatchesDenseQBOnADecayingSpectrum) {
    constexpr int64_t m = 120, n = 80, block = 4;
    std::vector<double> a(m * n);
    RandBLAS::DenseDist dist(m, n);
    RandBLAS::RNGState<RNG> seed(11);
    RandBLAS::fill_dense(dist, a.data(), seed);
    for (int64_t j = 0; j < n; ++j)
        for (int64_t i = 0; i < m; ++i)
            a[i + m * j] *= std::pow(0.7, double(j));
    const double norm = lapack::lange(lapack::Norm::Fro, m, n, a.data(), m);
    auto relative_error = [&](int64_t k, const double* q, const double* bt) {
        std::vector<double> r(a);
        blas::gemm(Layout::ColMajor, blas::Op::NoTrans, blas::Op::Trans, m, n, k,
                   -1.0, q, m, bt, n, 1.0, r.data(), m);
        return lapack::lange(lapack::Norm::Fro, m, n, r.data(), m) / norm;
    };
    QB qb(hqr_options<double>(1, block, 1e-6, true).qb);

    RandLAPACK::linops::DenseLinOp<double> op(m, n, a.data(), m, Layout::ColMajor);
    auto state = RandBLAS::RNGState<RNG>(3);
    ASSERT_EQ(qb.call(op, norm, n, state), Status::Success);
    const int64_t k_op = qb.info().rank;
    const std::vector<double> q_op(qb.Q().data, qb.Q().data + m * k_op);
    const std::vector<double> bt_op(qb.BT().data, qb.BT().data + n * k_op);

    state = RandBLAS::RNGState<RNG>(3);
    ASSERT_EQ(qb.call(m, n, a.data(), m, n, state), Status::Success);
    const int64_t k_dense = qb.info().rank;

    EXPECT_LE(std::abs(k_op - k_dense), block);
    EXPECT_LT(relative_error(k_op, q_op.data(), bt_op.data()), 1e-5);
    EXPECT_LT(relative_error(k_dense, qb.Q().data, qb.BT().data), 1e-5);
}
