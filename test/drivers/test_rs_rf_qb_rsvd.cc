// RS, RF, QB and RSVD against docs/CONVENTIONS.md: one implementation behind the dense and operator entry
// points, every option value, owned workspace and results, reuse, and NaN/Inf handling.

#include "RandLAPACK.hh"
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

namespace {
using RNG = RandBLAS::DefaultRNG;
using RandLAPACK::Status;
using RandLAPACK::QBStop;
using RandLAPACK::StabMethod;
using RandLAPACK::OrthMethod;
using RandLAPACK::Deflation;
using Dense = RandLAPACK::linops::DenseLinOp<double>;
using RS = RandLAPACK::RS<double, RNG>;
using RF = RandLAPACK::RF<double, RNG>;
using QB = RandLAPACK::QB<double, RNG>;
using RSVD = RandLAPACK::RSVD<double, RNG>;

constexpr double NaN = std::numeric_limits<double>::quiet_NaN();
constexpr double Inf = std::numeric_limits<double>::infinity();

const StabMethod all_stab[] = {StabMethod::none, StabMethod::cholqr, StabMethod::hqr, StabMethod::plu};
const OrthMethod all_orth[] = {OrthMethod::cholqr, OrthMethod::hqr};

// m x n Gaussian with column j scaled by decay^j, stored with leading dimension lda; padding holds pad.
std::vector<double> decaying(int64_t m, int64_t n, int64_t lda, double decay, uint32_t key, double pad = 0.0) {
    std::vector<double> G(m * n), A(lda * n, pad);
    RandBLAS::RNGState<RNG> state(key);
    RandBLAS::fill_dense(RandBLAS::DenseDist(m, n), G.data(), state);
    for (int64_t j = 0; j < n; ++j)
        for (int64_t i = 0; i < m; ++i)
            A[i + lda * j] = G[i + m * j] * std::pow(decay, double(j));
    return A;
}

double fro(int64_t m, int64_t n, const double* A, int64_t lda) {
    return lapack::lange(Norm::Fro, m, n, A, lda);
}

// max |X - Y| over an m x n block, relative to max |X|.
double rel_diff(int64_t m, int64_t n, const double* X, int64_t ldx, const double* Y, int64_t ldy) {
    double d = 0, s = 0;
    for (int64_t j = 0; j < n; ++j)
        for (int64_t i = 0; i < m; ++i) {
            d = std::max(d, std::abs(X[i + ldx * j] - Y[i + ldy * j]));
            s = std::max(s, std::abs(X[i + ldx * j]));
        }
    return s == 0 ? d : d / s;
}

bool same_state(const RandBLAS::RNGState<RNG>& a, const RandBLAS::RNGState<RNG>& b) {
    return std::equal(a.counter.v, a.counter.v + 4, b.counter.v) && std::equal(a.key.v, a.key.v + 2, b.key.v);
}

// ||A - U diag(S) V^T||_F / ||A||_F.
double rsvd_error(int64_t m, int64_t n, const std::vector<double>& A, int64_t lda, const RSVD& rsvd) {
    const int64_t k = rsvd.info().rank;
    std::vector<double> R(m * n), US(m * k);
    lapack::lacpy(MatrixType::General, m, n, A.data(), lda, R.data(), m);
    for (int64_t j = 0; j < k; ++j)
        for (int64_t i = 0; i < m; ++i)
            US[i + m * j] = rsvd.U().data[i + m * j] * rsvd.S().data[j];
    if (k > 0)
        blas::gemm(Layout::ColMajor, Op::NoTrans, Op::Trans, m, n, k, -1.0, US.data(), m, rsvd.V().data, n, 1.0, R.data(), m);
    return fro(m, n, R.data(), m) / fro(m, n, A.data(), lda);
}

// ||Q B - Q' B'||_F / ||Q B||_F for two QB results of the same rank.
double qb_product_diff(int64_t m, int64_t n, const QB& a, const QB& b) {
    const int64_t k = a.info().rank;
    std::vector<double> P(m * n), P2(m * n);
    blas::gemm(Layout::ColMajor, Op::NoTrans, Op::Trans, m, n, k, 1.0, a.Q().data, m, a.BT().data, n, 0.0, P.data(), m);
    blas::gemm(Layout::ColMajor, Op::NoTrans, Op::Trans, m, n, k, 1.0, b.Q().data, m, b.BT().data, n, 0.0, P2.data(), m);
    for (int64_t i = 0; i < m * n; ++i) P2[i] -= P[i];
    return fro(m, n, P2.data(), m) / fro(m, n, P.data(), m);
}

double orthonormality_error(const RandLAPACK::MatrixView<double>& Q) {
    std::vector<double> G(Q.cols * Q.cols);
    blas::gemm(Layout::ColMajor, Op::Trans, Op::NoTrans, Q.cols, Q.cols, Q.rows, 1.0, Q.data, Q.ld, Q.data, Q.ld, 0.0, G.data(), Q.cols);
    for (int64_t i = 0; i < Q.cols; ++i) G[i + Q.cols * i] -= 1.0;
    return fro(Q.cols, Q.cols, G.data(), Q.cols);
}

RSVD::Options rsvd_options(int64_t passes, StabMethod stab, OrthMethod rf_orth, OrthMethod qb_orth, int64_t block,
                           double tol, Deflation defl = Deflation::automatic) {
    RSVD::Options o;
    o.qb.rf.rs.passes = passes;
    o.qb.rf.rs.stab = stab;
    o.qb.rf.orth = rf_orth;
    o.qb.orth = qb_orth;
    o.qb.block_size = block;
    o.qb.tol = tol;
    o.qb.deflation = defl;
    return o;
}

// The bindings' configuration: PLU-stabilized sketch, CholQR in the range finder and in QB.
RSVD::Options bindings_options(int64_t passes, int64_t block, double tol) {
    return rsvd_options(passes, StabMethod::plu, OrthMethod::cholqr, OrthMethod::cholqr, block, tol);
}
} // namespace

// ---------------------------------------------------------------------------------------------------------
// One implementation: the dense call wraps A in a DenseLinOp, so both entry points agree to rounding and
// advance the RNG state alike.
// ---------------------------------------------------------------------------------------------------------

TEST(TestRSFamilyEntryPoints, rs_dense_and_operator_agree) {
    const int64_t m = 60, n = 40, k = 5, lda = 63;
    const auto A = decaying(m, n, lda, 0.85, 1, -3.0);
    Dense op(m, n, A.data(), lda, Layout::ColMajor);
    for (int64_t passes : {0, 1, 2, 3, 4}) {
        for (StabMethod stab : all_stab) {
            RS::Options o;
            o.passes = passes;
            o.stab = stab;
            o.passes_per_stab = passes > 2 ? 2 : 1;
            RS dense(o), oper(o);
            std::vector<double> W1(n * k), W2(n * k);
            RandBLAS::RNGState<RNG> s1(7), s2(7);
            ASSERT_EQ(dense.call(m, n, A.data(), lda, k, W1.data(), s1), Status::Success);
            ASSERT_EQ(oper.call(op, k, W2.data(), s2), Status::Success);
            EXPECT_LE(rel_diff(n, k, W1.data(), n, W2.data(), n), 1e-13) << "passes " << passes;
            EXPECT_TRUE(same_state(s1, s2));
            EXPECT_EQ(dense.info().passes, passes);
        }
    }
}

TEST(TestRSFamilyEntryPoints, rf_dense_and_operator_agree) {
    const int64_t m = 60, n = 40, k = 6, lda = 61;
    const auto A = decaying(m, n, lda, 0.85, 2, 5.0);
    Dense op(m, n, A.data(), lda, Layout::ColMajor);
    for (int64_t passes : {0, 1, 2, 3}) {
        for (OrthMethod orth : all_orth) {
            RF::Options o;
            o.rs.passes = passes;
            o.orth = orth;
            RF dense(o), oper(o);
            std::vector<double> Q1(m * k), Q2(m * k);
            RandBLAS::RNGState<RNG> s1(8), s2(8);
            ASSERT_EQ(dense.call(m, n, A.data(), lda, k, Q1.data(), s1), Status::Success);
            ASSERT_EQ(oper.call(op, k, Q2.data(), s2), Status::Success);
            EXPECT_LE(rel_diff(m, k, Q1.data(), m, Q2.data(), m), 1e-13);
            EXPECT_TRUE(same_state(s1, s2));
            EXPECT_LT(orthonormality_error({Q1.data(), m, m, k}), 1e-13);
        }
    }
}

// With the same deflation both entry points run the same arithmetic; with automatic, dense deflates an
// explicit copy and the operator call deflates implicitly, which agree within rounding of the factorization.
TEST(TestRSFamilyEntryPoints, qb_dense_and_operator_agree) {
    const int64_t m = 70, n = 50, k = 20, block = 3, lda = 72;   // blocks of 3 with a last block of 2
    const auto A = decaying(m, n, lda, 0.7, 3, NaN);
    Dense op(m, n, A.data(), lda, Layout::ColMajor);
    const double norm = fro(m, n, A.data(), lda);
    for (int64_t passes : {0, 1, 2, 3}) {
        for (Deflation defl : {Deflation::explicit_copy, Deflation::implicit}) {
            QB::Options o = rsvd_options(passes, StabMethod::plu, OrthMethod::hqr, OrthMethod::hqr, block, 0.0, defl).qb;
            QB dense(o), oper(o);
            RandBLAS::RNGState<RNG> s1(9), s2(9);
            ASSERT_EQ(dense.call(m, n, A.data(), lda, k, s1), Status::Success);
            ASSERT_EQ(oper.call(op, norm, k, s2), Status::Success);
            ASSERT_EQ(dense.info().rank, k);
            ASSERT_EQ(oper.info().rank, k);
            EXPECT_EQ(dense.info().stop_reason, QBStop::rank_limit);
            EXPECT_LE(rel_diff(m, k, dense.Q().data, m, oper.Q().data, m), 1e-12);
            EXPECT_LE(rel_diff(n, k, dense.BT().data, n, oper.BT().data, n), 1e-12);
            EXPECT_TRUE(same_state(s1, s2));
        }
        QB::Options o = rsvd_options(passes, StabMethod::plu, OrthMethod::hqr, OrthMethod::hqr, block, 0.0).qb;
        QB dense(o), oper(o);
        RandBLAS::RNGState<RNG> s1(9), s2(9);
        ASSERT_EQ(dense.call(m, n, A.data(), lda, k, s1), Status::Success);
        ASSERT_EQ(oper.call(op, norm, k, s2), Status::Success);
        ASSERT_EQ(dense.info().rank, oper.info().rank);
        EXPECT_LE(qb_product_diff(m, n, dense, oper), 1e-12);
    }
}

TEST(TestRSFamilyEntryPoints, rsvd_dense_and_operator_agree) {
    const int64_t m = 80, n = 45, k = 12, block = 5;
    const auto A = decaying(m, n, m, 0.6, 4);
    Dense op(m, n, A.data(), m, Layout::ColMajor);
    const double norm = fro(m, n, A.data(), m);
    for (int64_t passes : {1, 2}) {
        for (Deflation defl : {Deflation::automatic, Deflation::implicit, Deflation::explicit_copy}) {
            RSVD dense(bindings_options(passes, block, 1e-6)), oper(bindings_options(passes, block, 1e-6));
            dense.options().qb.deflation = defl;
            oper.options().qb.deflation = defl;
            RandBLAS::RNGState<RNG> s1(10), s2(10);
            ASSERT_EQ(dense.call(m, n, A.data(), m, k, s1), Status::Success);
            ASSERT_EQ(oper.call(op, norm, k, s2), Status::Success);
            ASSERT_EQ(dense.info().rank, oper.info().rank);
            const int64_t r = dense.info().rank;
            const double tol = defl == Deflation::automatic ? 1e-10 : 1e-12;
            EXPECT_LE(rel_diff(r, 1, dense.S().data, r, oper.S().data, r), tol);
            EXPECT_LE(std::abs(rsvd_error(m, n, A, m, dense) - rsvd_error(m, n, A, m, oper)), 1e-12);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Options: every enum value runs, and a value outside an enum throws before anything is allocated.
// ---------------------------------------------------------------------------------------------------------

TEST(TestRSFamilyOptions, every_option_value_factors_a_decaying_matrix) {
    const int64_t m = 90, n = 60, k = 10;
    const auto A = decaying(m, n, m, 0.5, 5);
    Dense op(m, n, A.data(), m, Layout::ColMajor);
    const double norm = fro(m, n, A.data(), m);
    for (StabMethod stab : all_stab)
        for (OrthMethod rf_orth : all_orth)
            for (OrthMethod qb_orth : all_orth)
                for (Deflation defl : {Deflation::automatic, Deflation::explicit_copy, Deflation::implicit})
                    for (int64_t passes : {1, 2}) {
                        RSVD rsvd(rsvd_options(passes, stab, rf_orth, qb_orth, 4, 1e-8, defl));
                        RandBLAS::RNGState<RNG> state(11);
                        ASSERT_EQ(rsvd.call(m, n, A.data(), m, k, state), Status::Success);
                        ASSERT_EQ(rsvd.info().rank, k);
                        // 0.5^k bounds the optimal relative error from above for this spectrum.
                        EXPECT_LT(rsvd_error(m, n, A, m, rsvd), 10 * std::pow(0.5, k));
                        EXPECT_LT(orthonormality_error(rsvd.U()), 1e-10);
                        EXPECT_LT(orthonormality_error(rsvd.V()), 1e-12);
                        ASSERT_EQ(rsvd.call(op, norm, k, state), Status::Success);
                    }
}

// The configuration the bindings use, with odd and even pass counts and a partial last block.
TEST(TestRSFamilyOptions, plu_sketch_with_cholqr_orthonormalization) {
    const int64_t m = 120, n = 70, k = 17;
    const auto A = decaying(m, n, m, 0.6, 6);
    for (int64_t passes : {0, 1, 2, 3}) {
        RSVD rsvd(bindings_options(passes, 5, 0.0));
        RandBLAS::RNGState<RNG> state(12);
        ASSERT_EQ(rsvd.call(m, n, A.data(), m, k, state), Status::Success);
        EXPECT_EQ(rsvd.info().qb.stop_reason, QBStop::rank_limit);
        ASSERT_EQ(rsvd.info().rank, k);
        EXPECT_LT(rsvd_error(m, n, A, m, rsvd), 10 * std::pow(0.6, k));
    }
}

TEST(TestRSFamilyOptions, invalid_enum_values_throw_before_allocating) {
    const int64_t m = 10, n = 8, k = 3;
    const auto A = decaying(m, n, m, 0.9, 7);
    std::vector<double> out(m * k);
    RandBLAS::RNGState<RNG> state;

    RS rs;
    rs.options().stab = static_cast<StabMethod>(9);
    EXPECT_THROW((void) rs.call(m, n, A.data(), m, k, out.data(), state), RandLAPACK::Error);
    EXPECT_THROW((void) rs.workspace_size(m, n, k), RandLAPACK::Error);
    EXPECT_EQ(rs.workspace_bytes(), 0u);

    RF rf;
    rf.options().orth = static_cast<OrthMethod>(9);
    EXPECT_THROW((void) rf.call(m, n, A.data(), m, k, out.data(), state), RandLAPACK::Error);
    EXPECT_EQ(rf.workspace_bytes(), 0u);

    QB qb;
    qb.options().deflation = static_cast<Deflation>(9);
    EXPECT_THROW((void) qb.call(m, n, A.data(), m, k, state), RandLAPACK::Error);
    EXPECT_THROW(qb.reserve(m, n, k), RandLAPACK::Error);
    EXPECT_EQ(qb.workspace_bytes(), 0u);

    RSVD rsvd;
    rsvd.options().qb.rf.rs.stab = static_cast<StabMethod>(-1);
    EXPECT_THROW((void) rsvd.call(m, n, A.data(), m, k, state), RandLAPACK::Error);
    EXPECT_EQ(rsvd.workspace_bytes(), 0u);

    // Sizes outside [1, min(m, n)] and a null output throw as well.
    RS rs_ok;
    EXPECT_THROW((void) rs_ok.call(m, n, A.data(), m, 0, out.data(), state), RandLAPACK::Error);
    EXPECT_THROW((void) rs_ok.call(m, n, A.data(), m, n + 1, out.data(), state), RandLAPACK::Error);
    EXPECT_THROW((void) rs_ok.call(m, n, A.data(), m, k, nullptr, state), RandLAPACK::Error);
    EXPECT_THROW((void) rs_ok.call(m, n, A.data(), m - 1, k, out.data(), state), RandLAPACK::Error);
    rs_ok.options().passes_per_stab = 0;
    EXPECT_THROW((void) rs_ok.call(m, n, A.data(), m, k, out.data(), state), RandLAPACK::Error);
    EXPECT_EQ(rs_ok.workspace_bytes(), 0u);
}

// ---------------------------------------------------------------------------------------------------------
// Workspace and results: reserve covers a call, reuse matches a fresh object, results stay within the bound.
// ---------------------------------------------------------------------------------------------------------

namespace {
// After reserve, the object holds exactly what workspace_size reported, and a call grows nothing.
template <typename Driver, typename Reserve, typename Size, typename Call>
void check_reserve_covers_call(Driver& d, Reserve&& reserve, Size&& size, Call&& call) {
    const RandLAPACK::WorkspaceSize w = size();
    reserve();
    const std::size_t reserved = d.workspace_bytes();
    EXPECT_EQ(reserved, w.host_bytes + w.result_bound_bytes);
    EXPECT_EQ(w.device_bytes, 0u);
    ASSERT_EQ(call(), Status::Success);
    EXPECT_EQ(d.workspace_bytes(), reserved);
}
} // namespace

TEST(TestRSFamilyWorkspace, reserve_covers_a_call_with_diagnostics_on) {
    const int64_t m = 64, n = 48, k = 9, r = 30;
    const auto A = decaying(m, n, m, 0.8, 13);
    std::vector<double> L(m * r), R(r * n);
    RandBLAS::RNGState<RNG> g(14);
    g = RandBLAS::fill_dense(RandBLAS::DenseDist(m, r), L.data(), g);
    g = RandBLAS::fill_dense(RandBLAS::DenseDist(r, n), R.data(), g);
    Dense Lop(m, r, L.data(), m, Layout::ColMajor), Rop(r, n, R.data(), r, Layout::ColMajor);
    RandLAPACK::linops::CompositeOperator<Dense, Dense> composite(m, n, Lop, Rop);
    Dense dense_op(m, n, A.data(), m, Layout::ColMajor);
    const double norm = fro(m, n, A.data(), m);
    // ||L R||_F for the composite operand.
    std::vector<double> LR(m * n);
    blas::gemm(Layout::ColMajor, Op::NoTrans, Op::NoTrans, m, n, r, 1.0, L.data(), m, R.data(), r, 0.0, LR.data(), m);
    const double norm_c = fro(m, n, LR.data(), m);

    for (StabMethod stab : {StabMethod::cholqr, StabMethod::hqr, StabMethod::plu}) {
        for (OrthMethod orth : all_orth) {
            RSVD::Options o = rsvd_options(2, stab, orth, orth, 4, 1e-12);
            o.qb.orth_check = true;
            o.qb.cond_check = true;
            o.qb.rf.cond_check = true;
            o.qb.rf.rs.cond_check = true;

            RS rs(o.qb.rf.rs);
            std::vector<double> W(n * k);
            RandBLAS::RNGState<RNG> s(15);
            check_reserve_covers_call(rs, [&] { rs.reserve(m, n, k); }, [&] { return rs.workspace_size(m, n, k); },
                                      [&] { return rs.call(m, n, A.data(), m, k, W.data(), s); });
            EXPECT_GE(rs.info().max_cond, 1.0);

            RF rf(o.qb.rf);
            std::vector<double> Q(m * k);
            check_reserve_covers_call(rf, [&] { rf.reserve(m, n, k); }, [&] { return rf.workspace_size(m, n, k); },
                                      [&] { return rf.call(composite, k, Q.data(), s); });

            for (Deflation defl : {Deflation::explicit_copy, Deflation::implicit}) {
                o.qb.deflation = defl;
                QB qb(o.qb);
                check_reserve_covers_call(qb, [&] { qb.reserve(m, n, k); }, [&] { return qb.workspace_size(m, n, k); },
                                          [&] { return qb.call(m, n, A.data(), m, k, s); });
                QB qb_op(o.qb);
                check_reserve_covers_call(qb_op, [&] { qb_op.reserve(dense_op, k); },
                                          [&] { return qb_op.workspace_size(dense_op, k); },
                                          [&] { return qb_op.call(dense_op, norm, k, s); });
                RSVD rsvd(o);
                check_reserve_covers_call(rsvd, [&] { rsvd.reserve(m, n, k); },
                                          [&] { return rsvd.workspace_size(m, n, k); },
                                          [&] { return rsvd.call(m, n, A.data(), m, k, s); });
            }
            o.qb.deflation = Deflation::automatic;
            RSVD rsvd_c(o);
            check_reserve_covers_call(rsvd_c, [&] { rsvd_c.reserve(composite, k); },
                                      [&] { return rsvd_c.workspace_size(composite, k); },
                                      [&] { return rsvd_c.call(composite, norm_c, k, s); });
        }
    }
}

// Large, then small, then large again on one object: each call matches a fresh object at the same RNG state
// (stale workspace is poisoned with NaN in test builds, so a read of it shows), and the second large call
// grows nothing.
TEST(TestRSFamilyWorkspace, reuse_across_sizes_matches_a_fresh_object) {
    const int64_t mb = 90, nb = 70, kb = 15, ms = 30, ns = 25, ks = 4;
    const auto Ab = decaying(mb, nb, mb, 0.7, 16);
    const auto As = decaying(ms, ns, ms, 0.7, 17);
    for (Deflation defl : {Deflation::explicit_copy, Deflation::implicit}) {
        RSVD::Options o = bindings_options(2, 4, 1e-9);
        o.qb.deflation = defl;
        RSVD reused(o);
        std::size_t bytes_after_first = 0;
        for (int round = 0; round < 3; ++round) {
            const bool big = round != 1;
            const int64_t m = big ? mb : ms, n = big ? nb : ns, k = big ? kb : ks;
            const auto& A = big ? Ab : As;
            RSVD fresh(o);
            RandBLAS::RNGState<RNG> s1(18 + round), s2(18 + round);
            ASSERT_EQ(reused.call(m, n, A.data(), m, k, s1), Status::Success);
            ASSERT_EQ(fresh.call(m, n, A.data(), m, k, s2), Status::Success);
            ASSERT_EQ(reused.info().rank, fresh.info().rank);
            const int64_t r = reused.info().rank;
            EXPECT_LE(rel_diff(r, 1, reused.S().data, r, fresh.S().data, r), 1e-13);
            EXPECT_LE(rel_diff(m, r, reused.U().data, m, fresh.U().data, m), 1e-11);
            EXPECT_LE(rel_diff(n, r, reused.V().data, n, fresh.V().data, n), 1e-11);
            if (round == 0) {
                bytes_after_first = reused.workspace_bytes();
            } else if (round == 2) {
                EXPECT_EQ(reused.workspace_bytes(), bytes_after_first);
            }
        }
    }
    // RS and RF on their own.
    RF rf_reused, rf_fresh;
    std::vector<double> Q1(mb * kb), Q2(mb * kb);
    for (int round = 0; round < 3; ++round) {
        const bool big = round != 1;
        const int64_t m = big ? mb : ms, n = big ? nb : ns, k = big ? kb : ks;
        const auto& A = big ? Ab : As;
        RandBLAS::RNGState<RNG> s1(30), s2(30);
        ASSERT_EQ(rf_reused.call(m, n, A.data(), m, k, Q1.data(), s1), Status::Success);
        RF fresh;
        ASSERT_EQ(fresh.call(m, n, A.data(), m, k, Q2.data(), s2), Status::Success);
        EXPECT_LE(rel_diff(m, k, Q1.data(), m, Q2.data(), m), 1e-13);
    }
}

// Without reserve, QB's factors stay within max(block_size, 2 x the largest rank reached).
TEST(TestRSFamilyWorkspace, unreserved_results_stay_within_the_bound) {
    const int64_t m = 150, n = 100, block = 3;
    const auto A = decaying(m, n, m, 0.5, 19);
    QB qb(rsvd_options(1, StabMethod::plu, OrthMethod::hqr, OrthMethod::hqr, block, 1e-6).qb);
    int64_t largest = 0;
    for (int64_t k : {100, 7, 100}) {
        RandBLAS::RNGState<RNG> s(20);
        ASSERT_EQ(qb.call(m, n, A.data(), m, k, s), Status::Success);
        largest = std::max(largest, qb.info().rank);
        EXPECT_LT(qb.info().rank, 40);
        EXPECT_LE(qb.result_capacity(), std::max(block, 2 * largest));
    }
    qb.release_results();
    EXPECT_EQ(qb.Q().cols, 0);
    EXPECT_EQ(qb.result_capacity(), 0);
    qb.release_workspace();
    EXPECT_EQ(qb.workspace_bytes(), 0u);
}

// A moved-to object owns the factors and keeps working; the moved-from one reports none and can be called
// again; release_* empties the views.
TEST(TestRSFamilyWorkspace, moved_object_keeps_its_factors) {
    const int64_t m = 40, n = 30, k = 6;
    const auto A = decaying(m, n, m, 0.5, 21);
    RSVD a(bindings_options(2, 3, 1e-10));
    RandBLAS::RNGState<RNG> s(22);
    ASSERT_EQ(a.call(m, n, A.data(), m, k, s), Status::Success);
    const std::vector<double> S(a.S().data, a.S().data + a.info().rank);
    RSVD b(std::move(a));
    ASSERT_EQ(b.info().rank, int64_t(S.size()));
    EXPECT_TRUE(std::equal(S.begin(), S.end(), b.S().data));
    EXPECT_EQ(a.info().rank, 0);
    EXPECT_EQ(a.U().cols, 0);
    EXPECT_EQ(a.V().cols, 0);
    EXPECT_EQ(a.workspace_bytes(), 0u);
    ASSERT_EQ(b.call(m, n, A.data(), m, k, s), Status::Success);
    ASSERT_EQ(a.call(m, n, A.data(), m, k, s), Status::Success);
    EXPECT_EQ(a.info().rank, b.info().rank);
    RSVD c;
    c = std::move(b);
    EXPECT_EQ(c.info().rank, a.info().rank);
    EXPECT_EQ(b.info().rank, 0);
    EXPECT_EQ(b.S().rows, 0);

    QB q(bindings_options(2, 3, 1e-10).qb);
    ASSERT_EQ(q.call(m, n, A.data(), m, k, s), Status::Success);
    const int64_t r = q.info().rank;
    QB q2(std::move(q));
    EXPECT_EQ(q2.info().rank, r);
    EXPECT_EQ(q.info().rank, 0);
    EXPECT_EQ(q.Q().cols, 0);
    EXPECT_EQ(q.result_capacity(), 0);
    QB q3;
    q3 = std::move(q2);
    EXPECT_EQ(q3.Q().cols, r);
    EXPECT_EQ(q2.BT().cols, 0);

    c.release_results();
    EXPECT_EQ(c.U().cols, 0);
    EXPECT_EQ(c.S().rows, 0);
    c.release_workspace();
    EXPECT_EQ(c.workspace_bytes(), 0u);
}

// ---------------------------------------------------------------------------------------------------------
// Numerical outcomes that come from the input.
// ---------------------------------------------------------------------------------------------------------

// A zero matrix is factored exactly by rank 0.
TEST(TestRSFamilyStatus, zero_matrix_gives_rank_zero) {
    const int64_t m = 12, n = 9;
    std::vector<double> A(m * n, 0.0);
    RSVD rsvd(bindings_options(2, 2, 0.0));
    RandBLAS::RNGState<RNG> s;
    ASSERT_EQ(rsvd.call(m, n, A.data(), m, 4, s), Status::Success);
    EXPECT_EQ(rsvd.info().rank, 0);
    EXPECT_EQ(rsvd.info().qb.stop_reason, QBStop::tol_reached);
    QB qb;
    ASSERT_EQ(qb.call(m, n, A.data(), m, 4, s), Status::Success);
    EXPECT_EQ(qb.info().rank, 0);
}

// The range finder's CholQR fails on a zero sketch; RS's CholQR stabilization likewise, at the first pass
// or (with passes_per_stab = 2) at the last, and RF reports its row sketcher's failure. Under ASan these
// exits also show that nothing leaks.
TEST(TestRSFamilyStatus, cholqr_on_a_zero_operator_is_a_cholesky_failure) {
    const int64_t m = 12, n = 9, k = 3;
    std::vector<double> A(m * n, 0.0), out(m * k);
    Dense op(m, n, A.data(), m, Layout::ColMajor);
    RandBLAS::RNGState<RNG> s;
    for (int64_t q : {1, 2}) {
        RS::Options rs_o;
        rs_o.passes = 2;
        rs_o.passes_per_stab = q;
        rs_o.stab = StabMethod::cholqr;
        RS rs(rs_o);
        EXPECT_EQ(rs.call(op, k, out.data(), s), Status::CholeskyFailure);
        EXPECT_EQ(rs.info().passes, q);
        EXPECT_EQ(rs.call(m, n, A.data(), m, k, out.data(), s), Status::CholeskyFailure);
        RF::Options rf_o;
        rf_o.rs = rs_o;
        RF rf(rf_o);
        EXPECT_EQ(rf.call(m, n, A.data(), m, k, out.data(), s), Status::CholeskyFailure);
        EXPECT_EQ(rf.info().rs.passes, q);
    }
    RF::Options rf_o;
    rf_o.orth = OrthMethod::cholqr;
    RF rf(rf_o);
    EXPECT_EQ(rf.call(m, n, A.data(), m, k, out.data(), s), Status::CholeskyFailure);
}

namespace {
// Runs each driver's dense call on A (m x n, leading dimension lda) and returns the four statuses.
std::vector<Status> dense_statuses(int64_t m, int64_t n, const std::vector<double>& A, int64_t lda, int64_t k,
                                   bool check_finite, int64_t passes) {
    RSVD::Options o = rsvd_options(passes, StabMethod::plu, OrthMethod::hqr, OrthMethod::hqr, 2, 0.0);
    o.qb.check_finite = check_finite;
    o.qb.rf.check_finite = check_finite;
    o.qb.rf.rs.check_finite = check_finite;
    std::vector<double> out(m * k);
    RandBLAS::RNGState<RNG> s(23);
    RS rs(o.qb.rf.rs);
    RF rf(o.qb.rf);
    QB qb(o.qb);
    RSVD rsvd(o);
    return {rs.call(m, n, A.data(), lda, k, out.data(), s), rf.call(m, n, A.data(), lda, k, out.data(), s),
            qb.call(m, n, A.data(), lda, k, s), rsvd.call(m, n, A.data(), lda, k, s)};
}
} // namespace

// With check_finite (the default) a NaN or Inf anywhere in the referenced entries is reported as
// NonFiniteInput; NaN in the padding rows below m is never read.
TEST(TestRSFamilyStatus, non_finite_input_is_reported) {
    const int64_t m = 25, n = 18, lda = 28, k = 4;
    const auto clean = decaying(m, n, lda, 0.8, 24, NaN);
    for (auto s : dense_statuses(m, n, clean, lda, k, true, 2))
        EXPECT_EQ(s, Status::Success);
    // The four corners, then random entries (RandBLAS's uniform scalars lie in [-sqrt(3), sqrt(3)]).
    RandBLAS::RNGState<RNG> pick(25);
    std::vector<double> u(8);
    RandBLAS::fill_dense(RandBLAS::DenseDist(8, 1, RandBLAS::ScalarDist::Uniform), u.data(), pick);
    const int64_t corners[4][2] = {{0, 0}, {m - 1, n - 1}, {m - 1, 0}, {0, n - 1}};
    for (int trial = 0; trial < 12; ++trial) {
        int64_t i, j;
        if (trial < 4) {
            i = corners[trial][0];
            j = corners[trial][1];
        } else {
            const double x = (u[trial - 4] + std::sqrt(3.0)) / (2 * std::sqrt(3.0));
            const int64_t pos = std::clamp<int64_t>(int64_t(x * double(m * n)), 0, m * n - 1);
            i = pos % m;
            j = pos / m;
        }
        auto A = clean;
        A[i + lda * j] = trial % 2 ? Inf : NaN;
        for (auto s : dense_statuses(m, n, A, lda, k, true, 2))
            EXPECT_EQ(s, Status::NonFiniteInput) << "entry (" << i << ", " << j << ")";
    }
}

// Without the scan, a NaN that the computation reads never yields a finite Success; a zero-pass RS does not
// read A at all, so its output is finite (the boundary of the guarantee without the scan).
TEST(TestRSFamilyStatus, unscanned_non_finite_input_never_passes_as_success) {
    const int64_t m = 25, n = 18, k = 4;
    auto A = decaying(m, n, m, 0.8, 26);
    A[7 + m * 5] = NaN;
    for (int64_t passes : {1, 2, 3}) {
        const auto st = dense_statuses(m, n, A, m, k, false, passes);
        for (auto s : st)
            EXPECT_NE(s, Status::Success) << "passes " << passes;
    }
    const auto st = dense_statuses(m, n, A, m, k, false, 0);
    EXPECT_EQ(st[0], Status::Success);
    for (size_t d = 1; d < st.size(); ++d)
        EXPECT_NE(st[d], Status::Success);
}

// An operator cannot be scanned; a NaN it produces is caught in the results.
TEST(TestRSFamilyStatus, non_finite_operator_output_is_reported) {
    const int64_t m = 25, n = 18, k = 4;
    auto A = decaying(m, n, m, 0.8, 27);
    A[3 + m * 2] = Inf;
    Dense op(m, n, A.data(), m, Layout::ColMajor);
    const double norm = 1.0;
    RSVD::Options o = rsvd_options(2, StabMethod::plu, OrthMethod::hqr, OrthMethod::hqr, 2, 0.0);
    std::vector<double> out(m * k);
    RandBLAS::RNGState<RNG> s(28);
    EXPECT_EQ(RS(o.qb.rf.rs).call(op, k, out.data(), s), Status::NonFiniteResult);
    EXPECT_EQ(RF(o.qb.rf).call(op, k, out.data(), s), Status::NonFiniteResult);
    QB qb(o.qb);
    EXPECT_EQ(qb.call(op, norm, k, s), Status::NonFiniteResult);
    EXPECT_EQ(qb.info().stop_reason, QBStop::non_finite);
    RSVD rsvd(o);
    EXPECT_EQ(rsvd.call(op, norm, k, s), Status::NonFiniteResult);
    EXPECT_EQ(rsvd.info().rank, 0);
}
