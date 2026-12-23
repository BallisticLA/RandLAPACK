#include <blas.hh>
#include <RandBLAS.hh>
#include <RandLAPACK.hh>
#include <gtest/gtest.h>
#include <math.h>
#include <lapack.hh>
#include <RandBLAS/testing/comparison.hh>
#include "../test_helpers.hh"
#include <concepts>
#include <limits>
#include <type_traits>
#include <utility>


using std::vector;
using blas::Layout;
using blas::Op;
using blas::Side;
using RandBLAS::DenseDist;
using RandBLAS::SparseDist;
using RandBLAS::RNGState;


/**
 * Note: a few implicit linear operators are tested implicitly (ha) in
 * test_determiter.cc. It's important to have tests for these things
 * since bugs in their implementation can be hard to track down. 
 */


class TestSpectralPrecondLinearOperator: public ::testing::Test {

    protected:
    
    virtual void SetUp() {};

    virtual void TearDown() {};

    // Run on a diagonal matrix with an optimal rank-k preconditioner.
    template <typename T>
    void run_diag(int64_t n, int64_t k, T mu) {
        int64_t i;
        vector<T> alleigs(n);
        vector<T> allV(n*n, 0.0);
        for (i = 0; i < n; ++i) {
            alleigs[i] = std::pow((T)i + (T)1.0, (T) -3.0);
            allV[i + i*n] = 1.0;
        }

        vector<T> G_mu(n*n, 0.0);
        for (i = 0; i < n; ++i) {
            G_mu[i + i*n] = alleigs[i] + mu;
        }

        vector<T> pceigs(k);
        vector<T> pcV(n*k, 0.0);
        for (i = 0; i < k; ++i) {
            pceigs[i] = alleigs[i];
            pcV[i + i*n] = 1.0;
        }
        vector<T> G_mu_pre_expect(n*n, 0.0);
        T scale_on_precond_subspace = alleigs[k-1] + mu;
        for (i = 0; i < n; ++i) {
            if (i < k) {
                G_mu_pre_expect[i + i*n] = scale_on_precond_subspace;
            } else {
                G_mu_pre_expect[i + i*n] = alleigs[i] + mu;
            }
        }
        RandLAPACK::linops::SpectralPrecond<T> invP_operator(n);
        vector<T> mus(1, mu);
        invP_operator.prep(pcV, pceigs, mus, n);
        vector<T> G_mu_pre_actual(n*n, 0.0);
        invP_operator(blas::Layout::ColMajor, n, (T) 1.0,  G_mu.data(), n, (T)0.0, G_mu_pre_actual.data(), n);
        EXPECT_EQ(RandBLAS::testing::matrices_approx_equal(
            Layout::ColMajor, Op::NoTrans, n, n, G_mu_pre_actual.data(), n,
            G_mu_pre_expect.data(), n, __RANDBLAS_PRETTY_FUNCTION__, 
            __FILE__, __LINE__
        ), "");
        return;
    }
};

TEST_F(TestSpectralPrecondLinearOperator, test_diag_n3_k1) {
    run_diag<float>(3, 1, 0.1);
}

TEST_F(TestSpectralPrecondLinearOperator, test_diag_n3_k2) {
    run_diag<float>(3, 2, 0.1);
}

TEST_F(TestSpectralPrecondLinearOperator, test_diag_n4_k1) {
    run_diag<float>(4, 1, 0.1);
}

TEST_F(TestSpectralPrecondLinearOperator, test_diag_n4_k2) {
    run_diag<float>(4, 2, 0.1);
}

TEST_F(TestSpectralPrecondLinearOperator, test_diag_n4_k3) {
    run_diag<float>(4, 3, 0.1);
}

TEST_F(TestSpectralPrecondLinearOperator, test_diag_n5_k1) {
    run_diag<float>(5, 1, 0.1);
}

TEST_F(TestSpectralPrecondLinearOperator, test_diag_n5_k2) {
    run_diag<float>(5, 2, 0.1);
}

TEST_F(TestSpectralPrecondLinearOperator, test_diag_n5_k3) {
    run_diag<float>(5, 3, 0.1);
}

TEST_F(TestSpectralPrecondLinearOperator, test_diag_n5_k4) {
    run_diag<float>(5, 4, 0.1);
}

// The generic materialize fallback allocates an n by n identity behind the
// caller's back; that hidden allocation is capped.
namespace {
struct IdentityFallbackProbeOp {
    using scalar_t = double;
    void operator()(Layout, Op, Op,
                    int64_t, int64_t, int64_t, double,
                    const double*, int64_t, double,
                    double*, int64_t) {}
};
}

TEST(TestMaterializeGuard, generic_fallback_refuses_huge_identity) {
    IdentityFallbackProbeOp A;
    int64_t n_over = RandLAPACK::MATERIALIZE_IDENTITY_MAX_DIM + 1;
    double stub = 0.0;
    // The guard fires before the output buffer is touched, so a stub is safe.
    EXPECT_THROW(RandLAPACK::materialize(A, n_over, n_over, &stub, n_over), RandLAPACK::Error);

    // Below the cap the generic path still works.
    int64_t n_small = 4;
    std::vector<double> buf(n_small * n_small, 1.0);
    RandLAPACK::materialize(A, n_small, n_small, buf.data(), n_small);
    // The probe writes nothing, so only the zeroing of the buffer happened.
    for (auto v : buf)
        ASSERT_EQ(v, 0.0);
}

// The CompositeOperator overload multiplies materialized operands with one
// gemm: no identity, no cap, no call through the composite's operator().
TEST(TestMaterializeComposite, matches_reference_product) {
    int64_t m = 7;
    int64_t k = 4;
    int64_t n = 5;
    int64_t ldb = m + 2;

    // Deterministic operand fills.
    vector<double> L_buf(m * k), R_buf(k * n);
    for (int64_t i = 0; i < m * k; ++i)
        L_buf[i] = 0.5 + (double)((3 * i) % 11);
    for (int64_t i = 0; i < k * n; ++i)
        R_buf[i] = -1.0 + (double)((5 * i) % 7);

    RandLAPACK::linops::DenseLinOp<double> L_op(m, k, L_buf.data(), m, Layout::ColMajor);
    RandLAPACK::linops::DenseLinOp<double> R_op(k, n, R_buf.data(), k, Layout::ColMajor);
    RandLAPACK::linops::CompositeOperator comp(m, n, L_op, R_op);

    // Sentinel-fill past-the-column entries to check ldb handling.
    vector<double> buf(ldb * n, -42.0);
    RandLAPACK::materialize(comp, m, n, buf.data(), ldb);

    vector<double> ref(m * n, 0.0);
    blas::gemm(Layout::ColMajor, Op::NoTrans, Op::NoTrans, m, n, k,
               1.0, L_buf.data(), m, R_buf.data(), k, 0.0, ref.data(), m);

    for (int64_t j = 0; j < n; ++j) {
        for (int64_t i = 0; i < m; ++i)
            ASSERT_DOUBLE_EQ(buf[i + j * ldb], ref[i + j * m]);
        for (int64_t i = m; i < ldb; ++i)
            ASSERT_EQ(buf[i + j * ldb], -42.0) << "materialize wrote past column height";
    }
}

// An operator with materialize_cols is materialized through it: no product, no identity and no
// cap (wider than the generic fallback allows), and the padding rows of buf are left alone.
TEST(TestMaterializeCols, operator_with_materialize_cols) {
    const int64_t m = 3, n = RandLAPACK::MATERIALIZE_IDENTITY_MAX_DIM + 1, ldb = m + 1;
    vector<double> A(m * n);
    for (int64_t i = 0; i < m * n; ++i) A[i] = (double)(i % 13) - 6.0;
    test_helpers::MaterializeColsProbe<double> probe{m, n, A.data()};
    vector<double> buf(ldb * n, -42.0);
    RandLAPACK::materialize(probe, m, n, buf.data(), ldb);
    for (int64_t j = 0; j < n; ++j)
        for (int64_t i = 0; i < ldb; ++i)
            ASSERT_EQ(buf[i + j * ldb], i < m ? A[i + j * m] : -42.0) << i << "," << j;
    EXPECT_EQ(probe.product_cols, 0);
    EXPECT_EQ(probe.direct_cols, n);
    // Shape and ldb are checked before the hook runs (the probe checks neither).
    EXPECT_THROW(RandLAPACK::materialize(probe, m + 1, n, buf.data(), ldb), RandLAPACK::Error);
    EXPECT_THROW(RandLAPACK::materialize(probe, m, n - 1, buf.data(), ldb), RandLAPACK::Error);
    EXPECT_THROW(RandLAPACK::materialize(probe, m, n, buf.data(), m - 1), RandLAPACK::Error);
    EXPECT_EQ(probe.direct_cols, n);
}

namespace {
// Forwards every product the borrowed operator has, counting the calls, and with Cols also its
// materialize_cols, counting the columns, so a test can tell which path a caller took.
template <typename LinOp, bool Cols>
struct CountingLinOp {
    using scalar_t = typename LinOp::scalar_t;
    const int64_t n_rows;
    const int64_t n_cols;
    LinOp& op;
    int64_t product_calls = 0;
    int64_t direct_cols = 0;
    explicit CountingLinOp(LinOp& A) : n_rows(A.n_rows), n_cols(A.n_cols), op(A) {}
    template <typename... Args>
        requires std::invocable<LinOp&, Args...>
    void operator()(Args&&... args) { ++product_calls; op(std::forward<Args>(args)...); }
    void materialize_cols(int64_t col_start, int64_t col_count, scalar_t* buf, int64_t ldb)
        requires Cols
    {
        direct_cols += col_count;
        op.materialize_cols(col_start, col_count, buf, ldb);
    }
};
} // namespace

using DenseProductsOnly = RandLAPACK::testing::ProductsOnly<RandLAPACK::linops::DenseLinOp<double>>;
using ConceptProductsOnly = RandLAPACK::testing::ProductsOnly<test_helpers::ConceptOnlyLinOp<double>>;
static_assert(RandLAPACK::linops::LinearOperator<DenseProductsOnly>);
static_assert(!RandLAPACK::linops::HasMaterializeCols<DenseProductsOnly>);
// ProductsOnly accepts exactly the calls its operator does: DenseLinOp's Side-taking product, but
// not one on a concept-only operator, so TransposedLinOp's detection of that overload still
// holds (instantiating it compiles its Side::Right branch, which then throws).
template <typename F>
constexpr bool takes_sided_product = std::invocable<F&, blas::Side, Layout, Op, Op, int64_t, int64_t,
                                                    int64_t, double, const double*, int64_t, double,
                                                    double*, int64_t>;
static_assert(takes_sided_product<DenseProductsOnly> && !takes_sided_product<ConceptProductsOnly>);
template struct RandLAPACK::linops::TransposedLinOp<ConceptProductsOnly>;

// CompositeOperator's blocked sketch (block_size > 0) copies the columns of a right operand that
// has materialize_cols (DenseLinOp, SparseLinOp): exactly n columns, and the operand is never
// applied, where an operand without the hook is applied once per column block. Both equal the
// sketch of the explicit product L * R, and each other to rounding of the sketch alone, for
// sparse and dense sketches with a partial last block and beta != 0.
TEST(TestCompositeSketch, blocked_sketch_copies_right_operand_columns) {
    namespace rl = RandLAPACK::linops;
    using RandLAPACK::testing::rel_fro_error;
    const int64_t m = 31, k = 12, n = 10, d = 8, ldc = d + 2, b = 4, n_blocks = 3;
    const double alpha = 1.5, beta = -0.5;
    auto L = test_helpers::random_matrix<double>(m, k, 3);
    auto R = test_helpers::random_matrix<double>(k, n, 4);
    RNGState<> state(5);
    auto R_coo = RandLAPACK::gen::gen_sparse_coo<double>(k, n, 0.4, state);
    auto R_csr = R_coo.as_owning_csr();
    vector<double> R_sp(k * n, 0.0);
    RandLAPACK::util::sparse_to_dense(R_csr, Layout::ColMajor, R_sp.data());
    rl::DenseLinOp<double> L_op(m, k, L.data(), m, Layout::ColMajor);
    rl::DenseLinOp<double> R_dense_op(k, n, R.data(), k, Layout::ColMajor);
    rl::SparseLinOp<RandBLAS::sparse_data::CSRMatrix<double>> R_sparse_op(k, n, R_csr);
    vector<double> C0(ldc * n);
    RandBLAS::fill_dense(DenseDist(ldc, n), C0.data(), RNGState<>(6));

    auto check = [&](auto& R_op, const vector<double>& R_explicit) {
        using ROp = std::remove_reference_t<decltype(R_op)>;
        CountingLinOp<ROp, true> R_cols(R_op);
        CountingLinOp<ROp, false> R_prod(R_op);
        static_assert(rl::HasMaterializeCols<decltype(R_cols)> && !rl::HasMaterializeCols<decltype(R_prod)>);
        rl::CompositeOperator direct(m, n, L_op, R_cols);
        rl::CompositeOperator products(m, n, L_op, R_prod);
        static_assert(!rl::HasMaterializeCols<decltype(direct)>);
        direct.block_size = products.block_size = b;
        vector<double> LR(m * n);
        blas::gemm(Layout::ColMajor, Op::NoTrans, Op::NoTrans, m, n, k, 1.0, L.data(), m,
                   R_explicit.data(), k, 0.0, LR.data(), m);
        auto run = [&](auto& S, auto& S_prod, auto& S_ref) {
            vector<double> C = C0, C_prod = C0, C_ref = C0;
            R_cols.product_calls = R_cols.direct_cols = R_prod.product_calls = R_prod.direct_cols = 0;
            direct(blas::Side::Right, Layout::ColMajor, Op::NoTrans, Op::NoTrans, d, n, m,
                   alpha, S, beta, C.data(), ldc);
            products(blas::Side::Right, Layout::ColMajor, Op::NoTrans, Op::NoTrans, d, n, m,
                     alpha, S_prod, beta, C_prod.data(), ldc);
            EXPECT_EQ(R_cols.direct_cols, n);
            EXPECT_EQ(R_cols.product_calls, 0);
            EXPECT_EQ(R_prod.product_calls, n_blocks);
            RandBLAS::sketch_general(Layout::ColMajor, Op::NoTrans, Op::NoTrans, d, n, m,
                                     alpha, S_ref, LR.data(), m, beta, C_ref.data(), ldc);
            // Identity columns make the product path's V block exact.
            const double eps = std::numeric_limits<double>::epsilon();
            EXPECT_LE(rel_fro_error(C.data(), C_prod.data(), ldc * n), 4 * eps);
            EXPECT_LE(rel_fro_error(C.data(), C_ref.data(), ldc * n), 1e-12);
        };
        RandBLAS::SparseDist SD(d, m, 3);
        RandBLAS::SparseSkOp<double> S_sp(SD, RNGState<>(7)), S_sp2(SD, RNGState<>(7)),
                                     S_sp_ref(SD, RNGState<>(7));
        run(S_sp, S_sp2, S_sp_ref);
        DenseDist DD(d, m);
        RandBLAS::DenseSkOp<double> S_de(DD, RNGState<>(8)), S_de2(DD, RNGState<>(8)),
                                    S_de_ref(DD, RNGState<>(8));
        run(S_de, S_de2, S_de_ref);
    };
    check(R_dense_op, R);
    check(R_sparse_op, R_sp);
}

TEST(TestMaterializeComposite, wide_composite_is_exempt_from_identity_cap) {
    // Wider than the generic fallback allows; the operand-product path handles
    // it in m*k + k*n scratch.
    int64_t m = 3;
    int64_t k = 2;
    int64_t n = RandLAPACK::MATERIALIZE_IDENTITY_MAX_DIM + 1;

    vector<double> L_buf(m * k, 1.0), R_buf(k * n);
    for (int64_t i = 0; i < k * n; ++i)
        R_buf[i] = (double)(i % 5);

    RandLAPACK::linops::DenseLinOp<double> L_op(m, k, L_buf.data(), m, Layout::ColMajor);
    RandLAPACK::linops::DenseLinOp<double> R_op(k, n, R_buf.data(), k, Layout::ColMajor);
    RandLAPACK::linops::CompositeOperator comp(m, n, L_op, R_op);

    vector<double> buf(m * n, 0.0);
    RandLAPACK::materialize(comp, m, n, buf.data(), m);

    // With every row of L equal to ones, each column j of the product holds
    // the column sum of R in every entry.
    for (int64_t j = 0; j < n; ++j) {
        double col_sum = R_buf[j * k] + R_buf[j * k + 1];
        for (int64_t i = 0; i < m; ++i)
            ASSERT_DOUBLE_EQ(buf[i + j * m], col_sum);
    }
}

// At beta = 0 the composite's C is output only, as in BLAS: a NaN-filled C must give the same result as
// a zero-filled one, for each side and transposition, and for a sketch applied blocked and unblocked.
TEST(TestCompositeOperator, beta_zero_does_not_read_C) {
    int64_t M = 6, K = 4, N = 5, p = 3;
    vector<double> L_buf(M * K), R_buf(K * N), B(std::max(M, N) * p);
    for (int64_t i = 0; i < M * K; ++i)
        L_buf[i] = 0.5 + (double)((3 * i) % 11);
    for (int64_t i = 0; i < K * N; ++i)
        R_buf[i] = -1.0 + (double)((5 * i) % 7);
    for (std::size_t i = 0; i < B.size(); ++i)
        B[i] = 1.0 + (double)((2 * i) % 5);
    RandLAPACK::linops::DenseLinOp<double> L_op(M, K, L_buf.data(), M, Layout::ColMajor);
    RandLAPACK::linops::DenseLinOp<double> R_op(K, N, R_buf.data(), K, Layout::ColMajor);
    RandLAPACK::linops::CompositeOperator comp(M, N, L_op, R_op);
    const double nan = std::numeric_limits<double>::quiet_NaN();

    // Runs apply into a zero-filled and a NaN-filled rows-by-cols C and compares them.
    auto check = [&](const char* name, int64_t rows, int64_t cols, auto apply) {
        SCOPED_TRACE(name);
        vector<double> C0(rows * cols, 0.0), C1(rows * cols, nan);
        apply(C0.data());
        apply(C1.data());
        for (int64_t i = 0; i < rows * cols; ++i) {
            ASSERT_TRUE(std::isfinite(C0[i])) << "entry " << i;
            ASSERT_EQ(C1[i], C0[i]) << "entry " << i;
        }
    };
    check("left", M, p, [&](double* C) {
        comp(Side::Left, Layout::ColMajor, Op::NoTrans, Op::NoTrans, M, p, N, 1.0, B.data(), N, 0.0, C, M); });
    check("left, transposed", N, p, [&](double* C) {
        comp(Side::Left, Layout::ColMajor, Op::Trans, Op::NoTrans, N, p, M, 1.0, B.data(), M, 0.0, C, N); });
    check("right", p, N, [&](double* C) {
        comp(Side::Right, Layout::ColMajor, Op::NoTrans, Op::NoTrans, p, N, M, 1.0, B.data(), p, 0.0, C, p); });
    for (int64_t block_size : {(int64_t) 0, (int64_t) 2}) {
        comp.block_size = block_size;
        check(block_size ? "sketch, blocked" : "sketch", p, N, [&](double* C) {
            RandBLAS::DenseSkOp<double> S(DenseDist(p, M), RNGState(3));
            comp(Side::Right, Layout::ColMajor, Op::NoTrans, Op::NoTrans, p, N, M, 1.0, S, 0.0, C, p); });
    }
}

// A sparse B whose dimensions differ from those (m, n, k, trans_B) give is rejected before anything is
// written: densifying it into a buffer sized for op(B) would write past the buffer.
TEST(TestSparseLinOp, rejects_a_sparse_B_of_the_wrong_size) {
    double identity[] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    RandBLAS::sparse_data::CSCMatrix<double> A_sp(3, 3), B_sp(4, 3);
    RandBLAS::sparse_data::csc::dense_to_csc<double>(Layout::ColMajor, identity, 0.0, A_sp);
    double B_dense[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    RandBLAS::sparse_data::csc::dense_to_csc<double>(Layout::ColMajor, B_dense, 0.0, B_sp);
    RandLAPACK::linops::SparseLinOp<decltype(A_sp)> A_op(3, 3, A_sp);

    vector<double> C(9, -1.0);
    for (Op trans_B : {Op::NoTrans, Op::Trans}) {
        EXPECT_THROW(A_op(Side::Left, Layout::ColMajor, Op::NoTrans, trans_B, 3, 3, 3, 1.0, B_sp, 0.0, C.data(), 3),
                     RandLAPACK::Error);
        EXPECT_THROW(A_op(Side::Right, Layout::ColMajor, Op::NoTrans, trans_B, 3, 3, 3, 1.0, B_sp, 0.0, C.data(), 3),
                     RandLAPACK::Error);
    }
    EXPECT_EQ(C, vector<double>(9, -1.0));
}

// With a sparse B, a request for a leading submatrix of A must multiply only that submatrix, on every
// build: MKL's sparse-times-sparse product covers all of A, so it serves only whole-operator requests.
// RandBLAS multiplies submatrices of COO matrices only; with a CSC A the request is rejected.
TEST(TestSparseLinOp, sparse_B_with_a_submatrix_of_A) {
    double A_dense[9] = {1, 4, 7, 2, 5, 8, 3, 6, 10};  // 3 x 3, column-major
    RandBLAS::sparse_data::COOMatrix<double> A_sp(3, 3);
    RandBLAS::sparse_data::coo::dense_to_coo<double>(Layout::ColMajor, A_dense, 0.0, A_sp);
    RandLAPACK::linops::SparseLinOp<decltype(A_sp)> A_op(3, 3, A_sp);
    auto A = [&](int64_t i, int64_t j) { return A_dense[i + 3 * j]; };
    const double sentinel = -99.0;

    // Left: C (2 x 2, ldc 3) = A[0:2, 0:3] * B with B 3 x 2.
    double B_left[6] = {1, 0, 2, -1, 3, 1};
    RandBLAS::sparse_data::CSCMatrix<double> B_left_sp(3, 2);
    RandBLAS::sparse_data::csc::dense_to_csc<double>(Layout::ColMajor, B_left, 0.0, B_left_sp);
    vector<double> C(6, sentinel);
    A_op(Side::Left, Layout::ColMajor, Op::NoTrans, Op::NoTrans, 2, 2, 3, 1.0, B_left_sp, 0.0, C.data(), 3);
    for (int64_t j = 0; j < 2; ++j) {
        for (int64_t i = 0; i < 2; ++i) {
            double ref = 0;
            for (int64_t l = 0; l < 3; ++l)
                ref += A(i, l) * B_left[l + 3 * j];
            EXPECT_DOUBLE_EQ(C[i + 3 * j], ref) << "left, entry (" << i << ", " << j << ")";
        }
        EXPECT_EQ(C[2 + 3 * j], sentinel) << "left wrote row 2 of C";
    }

    // Right: C (2 x 2, ldc 3) = B * A[0:3, 0:2] with B 2 x 3; a third column of sentinels follows C.
    double B_right[6] = {1, 2, 0, -1, 3, 1};
    RandBLAS::sparse_data::CSCMatrix<double> B_right_sp(2, 3);
    RandBLAS::sparse_data::csc::dense_to_csc<double>(Layout::ColMajor, B_right, 0.0, B_right_sp);
    C.assign(9, sentinel);
    A_op(Side::Right, Layout::ColMajor, Op::NoTrans, Op::NoTrans, 2, 2, 3, 1.0, B_right_sp, 0.0, C.data(), 3);
    for (int64_t j = 0; j < 2; ++j) {
        for (int64_t i = 0; i < 2; ++i) {
            double ref = 0;
            for (int64_t l = 0; l < 3; ++l)
                ref += B_right[i + 2 * l] * A(l, j);
            EXPECT_DOUBLE_EQ(C[i + 3 * j], ref) << "right, entry (" << i << ", " << j << ")";
        }
        EXPECT_EQ(C[2 + 3 * j], sentinel) << "right wrote row 2 of C";
    }
    for (int64_t i = 6; i < 9; ++i)
        EXPECT_EQ(C[i], sentinel) << "right wrote past the last column of C";

    RandBLAS::sparse_data::CSCMatrix<double> A_csc(3, 3);
    RandBLAS::sparse_data::csc::dense_to_csc<double>(Layout::ColMajor, A_dense, 0.0, A_csc);
    RandLAPACK::linops::SparseLinOp<decltype(A_csc)> A_csc_op(3, 3, A_csc);
    C.assign(6, sentinel);
    EXPECT_THROW(A_csc_op(Side::Left, Layout::ColMajor, Op::NoTrans, Op::NoTrans, 2, 2, 3, 1.0, B_left_sp, 0.0, C.data(), 3),
                 RandBLAS::Error);
    EXPECT_EQ(C, vector<double>(6, sentinel));
}

// A sparse sketch larger than the request is rejected on every build without writing C: MKL's sparse
// product would multiply all of S, and RandBLAS's sketch_general takes only a sketch of the requested size.
TEST(TestSparseLinOp, rejects_a_sparse_sketch_larger_than_the_request) {
    double A_dense[9] = {1, 4, 7, 2, 5, 8, 3, 6, 10};  // 3 x 3, column-major
    RandBLAS::sparse_data::CSCMatrix<double> A_sp(3, 3);
    RandBLAS::sparse_data::csc::dense_to_csc<double>(Layout::ColMajor, A_dense, 0.0, A_sp);
    RandLAPACK::linops::SparseLinOp<decltype(A_sp)> A_op(3, 3, A_sp);
    const double sentinel = -99.0;

    // Left: C (3 x 2) = A * S with S 3 x 4, two columns more than requested.
    RandBLAS::SparseSkOp<double> S_left(SparseDist(3, 4, 1), RNGState(5));
    vector<double> C(12, sentinel);
    EXPECT_THROW(A_op(Side::Left, Layout::ColMajor, Op::NoTrans, Op::NoTrans, 3, 2, 3, 1.0, S_left, 0.0, C.data(), 3),
                 RandLAPACK::Error);
    EXPECT_EQ(C, vector<double>(12, sentinel)) << "left";
    EXPECT_LT(S_left.nnz, 0) << "the rejected sketch was sampled";

    // Right: C (2 x 3) = S * A with S 4 x 3, two rows more than requested.
    RandBLAS::SparseSkOp<double> S_right(SparseDist(4, 3, 1), RNGState(6));
    EXPECT_THROW(A_op(Side::Right, Layout::ColMajor, Op::NoTrans, Op::NoTrans, 2, 3, 3, 1.0, S_right, 0.0, C.data(), 4),
                 RandLAPACK::Error);
    EXPECT_EQ(C, vector<double>(12, sentinel)) << "right";
    EXPECT_LT(S_right.nnz, 0) << "the rejected sketch was sampled";
}

namespace {

// Inputs of a SpectralPrecond of dimension n and rank k: random (not orthonormal) eigenvectors, which its apply does
// not need, decreasing eigenvalues and the given regularization parameters.
struct SpectralPrecondInputs {
    int64_t n, k;
    vector<double> V, eigvals, mus;
    SpectralPrecondInputs(int64_t dim, int64_t rank, vector<double> regs)
        : n(dim), k(rank), V(dim * rank), eigvals(rank), mus(regs) {
        RandBLAS::fill_dense(DenseDist(n, k), V.data(), RNGState(11));
        for (int64_t i = 0; i < k; ++i)
            eigvals[i] = 4.0 / (double) (i + 1);
    }
    void prep(RandLAPACK::linops::SpectralPrecond<double> &P, int64_t num_rhs) { P.prep(V, eigvals, mus, num_rhs); }
};

// alpha * P * B + beta * C0, column by column, from P's V and D: column j sees V diag(D_j) V' + I. C0 is not read at
// beta = 0. Returns a column-major s-column matrix with leading dimension ldc.
vector<double> spectral_precond_reference(
    const RandLAPACK::linops::SpectralPrecond<double> &P, int64_t s, double alpha, const double* B, int64_t ldb,
    double beta, const double* C0, int64_t ldc
) {
    int64_t n = P.dim, k = P.dim_pre;
    vector<double> C(ldc * s, 0.0);
    for (int64_t j = 0; j < s; ++j) {
        const double* D = P.D + ((P.num_ops == 1) ? 0 : j * k);
        for (int64_t i = 0; i < n; ++i) {
            double y = B[i + j * ldb];
            for (int64_t l = 0; l < k; ++l) {
                double w = 0.0;
                for (int64_t r = 0; r < n; ++r)
                    w += P.V[r + l * n] * B[r + j * ldb];
                y += P.V[i + l * n] * D[l] * w;
            }
            C[i + j * ldc] = alpha * y + ((beta == 0.0) ? 0.0 : beta * C0[i + j * ldc]);
        }
    }
    return C;
}

void expect_columns_near(int64_t n, int64_t s, const vector<double> &C, const vector<double> &C_ref, int64_t ldc) {
    for (int64_t j = 0; j < s; ++j)
        for (int64_t i = 0; i < n; ++i) {
            double ref = C_ref[i + j * ldc];
            ASSERT_TRUE(std::isfinite(C[i + j * ldc])) << "C(" << i << ", " << j << ")";
            ASSERT_NEAR(C[i + j * ldc], ref, 1e-12 * (1.0 + std::abs(ref))) << "C(" << i << ", " << j << ")";
        }
}

} // namespace

// C := alpha * P * B + beta * C addresses C with ldc, not ldb, and at beta = 0 does not read C (NaN-filled here),
// with alpha != 1, for one regularization parameter and for one per column. Padding rows of C are left alone.
TEST(TestSpectralPrecond, apply_uses_ldc_and_does_not_read_C_at_beta_zero) {
    int64_t n = 6, k = 2, s = 3;
    const double alpha = 0.75, nan = std::numeric_limits<double>::quiet_NaN(), pad = -777.0;
    for (const vector<double> &mus : {vector<double>{0.1}, vector<double>{0.1, 0.01, 1.0}}) {
        for (auto [ldb, ldc] : {std::pair<int64_t, int64_t>{n + 2, n + 5}, std::pair<int64_t, int64_t>{n + 5, n + 2}}) {
            for (double beta : {0.0, 0.25}) {
                SCOPED_TRACE(::testing::Message() << mus.size() << " regularization parameter(s), ldb " << ldb
                                                  << ", ldc " << ldc << ", beta " << beta);
                SpectralPrecondInputs in(n, k, mus);
                RandLAPACK::linops::SpectralPrecond<double> P(n);
                in.prep(P, s);
                vector<double> B(ldb * s, pad), C(ldc * s, pad);
                for (int64_t j = 0; j < s; ++j) {
                    for (int64_t i = 0; i < n; ++i) {
                        B[i + j * ldb] = 1.0 + (double) ((3 * i + 5 * j) % 7);
                        C[i + j * ldc] = (beta == 0.0) ? nan : 0.5 + (double) ((i + 2 * j) % 5);
                    }
                }
                vector<double> C_ref = spectral_precond_reference(P, s, alpha, B.data(), ldb, beta, C.data(), ldc);
                P(Layout::ColMajor, s, alpha, B.data(), ldb, beta, C.data(), ldc);
                expect_columns_near(n, s, C, C_ref, ldc);
                for (int64_t j = 0; j < s; ++j)
                    for (int64_t i = n; i < ldc; ++i)
                        EXPECT_EQ(C[i + j * ldc], pad) << "padding C(" << i << ", " << j << ")";
            }
        }
    }
}

// A copy owns its own buffers and applies as the original does, also after the original changes; a move leaves the
// source empty, and it can be prepared again; copies in a std::vector (copied in, moved as it grows) apply as the
// original does. An unprepared preconditioner copies too.
TEST(TestSpectralPrecond, copies_and_moves_apply_like_the_original) {
    using RandLAPACK::linops::SpectralPrecond;
    static_assert(std::is_copy_constructible_v<SpectralPrecond<double>>);
    static_assert(std::is_nothrow_move_constructible_v<SpectralPrecond<double>>);
    int64_t n = 8, k = 3, s = 2;
    SpectralPrecondInputs in(n, k, {0.1});
    SpectralPrecond<double> P(n);
    in.prep(P, s);
    vector<double> B(n * s);
    for (int64_t i = 0; i < n * s; ++i)
        B[i] = 1.0 + (double) ((3 * i) % 7);
    auto apply = [&](SpectralPrecond<double> &Q) {
        vector<double> C(n * s, std::numeric_limits<double>::quiet_NaN());
        Q(Layout::ColMajor, s, 1.0, B.data(), n, 0.0, C.data(), n);
        return C;
    };
    vector<double> C_ref = spectral_precond_reference(P, s, 1.0, B.data(), n, 0.0, nullptr, n);
    expect_columns_near(n, s, apply(P), C_ref, n);

    SpectralPrecond<double> Q(P);
    EXPECT_NE(Q.V, P.V);
    EXPECT_NE(Q.D, P.D);
    EXPECT_NE(Q.W, P.W);
    expect_columns_near(n, s, apply(Q), C_ref, n);
    {
        vector<SpectralPrecond<double>> copies;
        for (int i = 0; i < 5; ++i)
            copies.push_back(P);
        for (auto &c : copies)
            expect_columns_near(n, s, apply(c), C_ref, n);
    }

    SpectralPrecond<double> R(std::move(Q));
    EXPECT_EQ(Q.V, nullptr);
    EXPECT_EQ(Q.D, nullptr);
    EXPECT_EQ(Q.W, nullptr);
    expect_columns_near(n, s, apply(R), C_ref, n);
    in.prep(Q, s);
    expect_columns_near(n, s, apply(Q), C_ref, n);

    SpectralPrecond<double> P_kept(P);
    P.D[0] = 0.0;
    expect_columns_near(n, s, apply(P_kept), C_ref, n);
    expect_columns_near(n, s, apply(R), C_ref, n);

    SpectralPrecond<double> E(n);
    SpectralPrecond<double> E_copy(E);
    EXPECT_EQ(E_copy.dim_pre, 0);
    EXPECT_EQ(E_copy.V, nullptr);
}

// A copy owns its regs (copies used to share one array, which both freed) and applies as the original does, each
// column with its own regularization, also after the original's regs change; a move takes the regs, and the
// moved-from operator rejects an apply instead of reading them; copies in a std::vector apply as the original does.
// The const members rule out assignment.
TEST(TestRegExplicitSymLinOp, copies_and_moves_apply_like_the_original) {
    using RandLAPACK::linops::RegExplicitSymLinOp;
    static_assert(std::is_copy_constructible_v<RegExplicitSymLinOp<double>>);
    static_assert(std::is_nothrow_move_constructible_v<RegExplicitSymLinOp<double>>);
    static_assert(!std::is_copy_assignable_v<RegExplicitSymLinOp<double>>);
    static_assert(!std::is_move_assignable_v<RegExplicitSymLinOp<double>>);
    int64_t n = 5, s = 3;
    vector<double> A(n * n), B(n * s), regs{0.5, 1.5, 2.5};
    for (int64_t j = 0; j < n; ++j)
        for (int64_t i = 0; i < n; ++i)
            A[i + j * n] = 1.0 + (double) ((i + j) % 4) + ((i == j) ? 3.0 : 0.0);  // symmetric
    for (int64_t i = 0; i < n * s; ++i)
        B[i] = -2.0 + (double) ((5 * i) % 9);
    vector<double> C_ref(n * s, 0.0);
    for (int64_t j = 0; j < s; ++j)
        for (int64_t i = 0; i < n; ++i) {
            double v = regs[j] * B[i + j * n];
            for (int64_t l = 0; l < n; ++l)
                v += A[i + l * n] * B[l + j * n];
            C_ref[i + j * n] = v;
        }
    auto apply = [&](RegExplicitSymLinOp<double> &G) {
        vector<double> C(n * s, 0.0);
        G(Layout::ColMajor, s, 1.0, B.data(), n, 0.0, C.data(), n);
        return C;
    };

    RegExplicitSymLinOp<double> G(n, A.data(), n, regs);
    G.set_eval_includes_reg(true);
    expect_columns_near(n, s, apply(G), C_ref, n);

    RegExplicitSymLinOp<double> H(G);
    EXPECT_NE(H.regs, G.regs);
    EXPECT_EQ(H.num_ops, s);
    EXPECT_TRUE(H._eval_includes_reg);
    expect_columns_near(n, s, apply(H), C_ref, n);
    {
        vector<RegExplicitSymLinOp<double>> copies;
        for (int i = 0; i < 5; ++i)
            copies.push_back(G);
        for (auto &c : copies)
            expect_columns_near(n, s, apply(c), C_ref, n);
    }

    RegExplicitSymLinOp<double> M(std::move(H));
    EXPECT_EQ(H.regs, nullptr);
    expect_columns_near(n, s, apply(M), C_ref, n);
    EXPECT_THROW(apply(H), RandLAPACK::Error);

    RegExplicitSymLinOp<double> G_kept(G);
    G.regs[0] = 100.0;
    expect_columns_near(n, s, apply(G_kept), C_ref, n);
}

// fro_nrm reads the operator's layout: a row-major matrix, read before as column-major (wrong entries and padding,
// or past the buffer for a wide matrix), has the norm of its column-major copy. Leading dimensions are padded.
TEST(TestDenseLinOp, fro_nrm_honours_the_layout) {
    const double pad = 1e3;
    for (auto [rows, cols] : {std::pair<int64_t, int64_t>{5, 3}, std::pair<int64_t, int64_t>{3, 5}}) {
        auto entry = [](int64_t i, int64_t j) { return 1.0 + (double) i + 10.0 * (double) j; };
        double ref = 0.0;
        for (int64_t j = 0; j < cols; ++j)
            for (int64_t i = 0; i < rows; ++i)
                ref += entry(i, j) * entry(i, j);
        ref = std::sqrt(ref);

        int64_t lda_col = rows + 2;
        vector<double> A_col(lda_col * cols, pad);
        for (int64_t j = 0; j < cols; ++j)
            for (int64_t i = 0; i < rows; ++i)
                A_col[i + j * lda_col] = entry(i, j);
        RandLAPACK::linops::DenseLinOp<double> op_col(rows, cols, A_col.data(), lda_col, Layout::ColMajor);
        EXPECT_NEAR(op_col.fro_nrm(), ref, 1e-13 * ref) << rows << " x " << cols << ", column-major";

        for (int64_t lda : {cols, cols + 3}) {
            vector<double> A_row(rows * lda, pad);
            for (int64_t i = 0; i < rows; ++i)
                for (int64_t j = 0; j < cols; ++j)
                    A_row[j + i * lda] = entry(i, j);
            RandLAPACK::linops::DenseLinOp<double> op_row(rows, cols, A_row.data(), lda, Layout::RowMajor);
            EXPECT_NEAR(op_row.fro_nrm(), ref, 1e-13 * ref) << rows << " x " << cols << ", row-major, lda " << lda;
        }
    }
}
