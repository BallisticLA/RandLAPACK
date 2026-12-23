#include "RandLAPACK.hh"
#include "rl_blaspp.hh"
#include "rl_lapackpp.hh"
#include "rl_gen.hh"

#include <RandBLAS.hh>

#include <math.h>
#include <numeric>
#include <iostream>
#include <fstream>
#include <chrono>
#include <gtest/gtest.h>


using namespace std::chrono;

class TestOrth : public ::testing::Test
{
    protected:

    virtual void SetUp() {};

    virtual void TearDown() {};

    template <typename T>
    struct OrthTestData {
        int64_t row;
        int64_t col;
        int64_t rank;
        std::vector<T> A;
        std::vector<T> Y;
        std::vector<T> Omega;
        std::vector<T> I_ref;

        OrthTestData(
            int64_t m, int64_t n, int64_t k
        ) :
            A(m * n, 0.0),
            Y(m * k, 0.0),
            Omega(n * k, 0.0),
            I_ref(k * k, 0.0)
        {
            row = m;
            col = n;
            rank = k;
        }
    };

    template <typename T, typename RNG>
    static void sketch_and_copy_computational_helper(
        RandBLAS::RNGState<RNG> state,
        OrthTestData<T> &all_data
    ) {

        auto m = all_data.row;
        auto n = all_data.col;
        auto k = all_data.rank;

        // Fill the gaussian random matrix
        RandBLAS::DenseDist D(n, k);
        state = RandBLAS::fill_dense(D, all_data.Omega.data(), state);
        
        // Generate a reference identity
        RandLAPACK::util::eye(k, k, all_data.I_ref);

        // Y = A * Omega
        blas::gemm(Layout::ColMajor, Op::NoTrans, Op::NoTrans, m, k, n, 1.0, all_data.A.data(), m, all_data.Omega.data(), n, 0.0, all_data.Y.data(), m);
    }

    /// Tests orthogonality of a matrix Q, obtained by orthogonalizing a Gaussian sketch.
    /// Checks I - \transpose{Q}Q.
    template <typename T>
    static void test_orth_sketch(OrthTestData<T> &all_data) {

        auto m = all_data.row;
        auto k = all_data.rank;

        T* Y_dat = all_data.Y.data();
        T* I_ref_dat = all_data.I_ref.data();
        std::vector<T> R(k * k);

        // Orthonormalize sketch Y
        if(RandLAPACK::orth::cholqr(m, k, all_data.Y.data(), m, R.data()) != RandLAPACK::Status::Success) {
            EXPECT_TRUE(false) << "\nPOTRF FAILED DUE TO ILL-CONDITIONED DATA\n";
            return;
        }
        // Call the scheme twice for better orthogonality
        ASSERT_EQ(RandLAPACK::orth::cholqr(m, k, all_data.Y.data(), m, R.data()), RandLAPACK::Status::Success);
        // Q' * Q  - I = 0
        blas::syrk(Layout::ColMajor, Uplo::Upper, Op::Trans, k, m, 1.0, Y_dat, m, -1.0, I_ref_dat, k);
        T norm_fro = lapack::lansy(lapack::Norm::Fro, Uplo::Upper, k, I_ref_dat, k);


        std::cout << "FRO NORM OF Q' * Q - I: " << norm_fro << "\n";
        ASSERT_NEAR(norm_fro, 0.0, std::pow(std::numeric_limits<T>::epsilon(), 0.625));
    }
};

// PLU is a range-stabilization option inside the rangefinder/QB pipeline,
// where the sketches it receives can legitimately be numerically rank
// deficient. GETRF then reports a singular U through a positive exit code,
// but PLU discards the U-factor and keeps only the (still valid)
// row-permuted unit-lower L, so treating that exit code as a failure would
// abort perfectly recoverable runs. PLUL used to do exactly that; this test
// pins the corrected contract so the failure branch does not come back.
TEST_F(TestOrth, Test_PLUL_singular_input_is_not_an_error)
{
    int64_t m = 8;
    int64_t n = 4;
    std::vector<double> A(m * n);
    RandBLAS::RNGState state;
    RandBLAS::DenseDist D(m, n);
    RandBLAS::fill_dense(D, A.data(), state);
    // Column 2 := 0 exactly, so GETRF hits an exactly-zero pivot and
    // returns info = 3 (duplicating a column is not enough: the update
    // x - (x/y)*y leaves a tiny nonzero rounding residual as the pivot).
    std::fill(&A[2 * m], &A[3 * m], 0.0);

    std::vector<int64_t> ipiv(n);
    EXPECT_EQ(RandLAPACK::orth::plu(m, n, A.data(), m, ipiv.data()), RandLAPACK::Status::Success);

    // The output (a row-permuted unit-lower-triangular L from partial
    // pivoting) must be fully populated with finite entries of magnitude
    // at most 1.
    for (int64_t i = 0; i < m * n; ++i) {
        ASSERT_TRUE(std::isfinite(A[i]));
        ASSERT_LE(std::abs(A[i]), 1.0 + std::numeric_limits<double>::epsilon());
    }
}

TEST_F(TestOrth, Test_CholQRQ)
{
    int64_t m = 1000;
    int64_t n = 200;
    int64_t k = 200;
    auto state = RandBLAS::RNGState();
    
    OrthTestData<double> all_data(m, n, k);

    RandLAPACK::gen::mat_gen_info<double> m_info(m, n, RandLAPACK::gen::polynomial);
    m_info.cond_num = 2;
    m_info.rank = k;
    RandLAPACK::gen::mat_gen(m_info, all_data.A.data(), state);

    sketch_and_copy_computational_helper(state, all_data);
    test_orth_sketch(all_data);
}

namespace {
using RandLAPACK::Status;
namespace orth = RandLAPACK::orth;

// An m x k Gaussian matrix stored with leading dimension lda; the padding rows hold pad.
std::vector<double> padded_gaussian(int64_t m, int64_t k, int64_t lda, double pad, uint32_t key) {
    std::vector<double> A(lda * k, pad);
    std::vector<double> G(m * k);
    RandBLAS::RNGState<RandBLAS::DefaultRNG> state(key);
    RandBLAS::fill_dense(RandBLAS::DenseDist(m, k), G.data(), state);
    lapack::lacpy(MatrixType::General, m, k, G.data(), m, A.data(), lda);
    return A;
}

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
    double d = 0;
    for (size_t i = 0; i < a.size(); ++i) d = std::max(d, std::abs(a[i] - b[i]));
    return d;
}

double orthonormality_error(int64_t m, int64_t k, const double* Q, int64_t ldq) {
    std::vector<double> G(k * k);
    blas::gemm(Layout::ColMajor, Op::Trans, Op::NoTrans, k, k, m, 1.0, Q, ldq, Q, ldq, 0.0, G.data(), k);
    for (int64_t i = 0; i < k; ++i) G[i + k * i] -= 1.0;
    return lapack::lange(Norm::Fro, k, k, G.data(), k);
}
} // namespace

// Each method works on a submatrix (lda > m), leaves the padding alone and matches the packed result.
TEST_F(TestOrth, methods_honour_lda_and_match_packed_storage)
{
    const int64_t m = 40, k = 6, lda = 47;
    const double pad = -7.25;
    for (auto method : {RandLAPACK::StabMethod::cholqr, RandLAPACK::StabMethod::hqr, RandLAPACK::StabMethod::plu}) {
        auto A = padded_gaussian(m, k, lda, pad, 3);
        auto P = padded_gaussian(m, k, m, pad, 3);
        std::vector<double> work(orth::scratch_size(method, k)), work_p(orth::scratch_size(method, k));
        std::vector<int64_t> ipiv(orth::pivot_size(method, k)), ipiv_p(orth::pivot_size(method, k));
        ASSERT_EQ(orth::stabilize(method, m, k, A.data(), lda, work.data(), ipiv.data()), Status::Success);
        ASSERT_EQ(orth::stabilize(method, m, k, P.data(), m, work_p.data(), ipiv_p.data()), Status::Success);
        // BLAS may round differently for differently aligned storage, so compare to rounding.
        for (int64_t j = 0; j < k; ++j) {
            for (int64_t i = 0; i < m; ++i)
                EXPECT_NEAR(A[i + lda * j], P[i + m * j], 1e-13);
            for (int64_t i = m; i < lda; ++i)
                EXPECT_EQ(A[i + lda * j], pad);
        }
        if (method != RandLAPACK::StabMethod::plu) {
            EXPECT_LT(orthonormality_error(m, k, A.data(), lda), 1e-13);
        }
    }
}

TEST_F(TestOrth, orthonormalize_and_stabilize_dispatch)
{
    const int64_t m = 30, k = 4;
    for (auto method : {RandLAPACK::OrthMethod::cholqr, RandLAPACK::OrthMethod::hqr}) {
        auto A = padded_gaussian(m, k, m, 0.0, 5);
        std::vector<double> work(orth::scratch_size(method, k));
        ASSERT_EQ(orth::orthonormalize(method, m, k, A.data(), m, work.data()), Status::Success);
        EXPECT_LT(orthonormality_error(m, k, A.data(), m), 1e-13);
    }
    auto A = padded_gaussian(m, k, m, 0.0, 5);
    const auto A0 = A;
    EXPECT_EQ(orth::stabilize<double>(RandLAPACK::StabMethod::none, m, k, A.data(), m, nullptr, nullptr), Status::Success);
    EXPECT_EQ(A, A0);
    EXPECT_EQ(orth::scratch_size(RandLAPACK::OrthMethod::cholqr, k), k * k);
    EXPECT_EQ(orth::scratch_size(RandLAPACK::OrthMethod::hqr, k), k);
    EXPECT_EQ(orth::scratch_size(RandLAPACK::StabMethod::plu, k), 0);
    EXPECT_EQ(orth::pivot_size(RandLAPACK::StabMethod::plu, k), k);
    EXPECT_EQ(orth::scratch_size(RandLAPACK::StabMethod::none, k), 0);
}

// A zero column makes POTRF meet a zero pivot; A is left unchanged.
TEST_F(TestOrth, cholqr_reports_a_singular_gram_as_cholesky_failure)
{
    const int64_t m = 20, k = 3;
    auto A = padded_gaussian(m, k, m, 0.0, 7);
    std::fill(A.begin() + m, A.begin() + 2 * m, 0.0);
    const auto A0 = A;
    std::vector<double> R(k * k);
    EXPECT_EQ(orth::cholqr(m, k, A.data(), m, R.data()), Status::CholeskyFailure);
    EXPECT_EQ(A, A0);
}

// Some LAPACKs factor a NaN Gram without a positive info; the pivot check catches it either way.
TEST_F(TestOrth, cholqr_reports_a_non_finite_input_as_cholesky_failure)
{
    const int64_t m = 20, k = 3;
    for (double bad : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
        auto A = padded_gaussian(m, k, m, 0.0, 9);
        A[5 + m] = bad;
        std::vector<double> R(k * k);
        EXPECT_EQ(orth::cholqr(m, k, A.data(), m, R.data()), Status::CholeskyFailure);
    }
}

// Columns e_1 and 1e-8 e_2 give R = diag(1, 1e-8) exactly: cond(R) = 1e8 > 1/sqrt(eps).
TEST_F(TestOrth, cholqr_condition_check_rejects_an_ill_conditioned_factor)
{
    const int64_t m = 5, k = 2;
    std::vector<double> A(m * k, 0.0);
    A[0] = 1.0;
    A[1 + m] = 1e-8;
    const auto A0 = A;
    std::vector<double> R(k * k, std::numeric_limits<double>::quiet_NaN());
    EXPECT_EQ(orth::cholqr(m, k, A.data(), m, R.data(), true, false), Status::OrthogonalizationFailure);
    EXPECT_EQ(A, A0);
    EXPECT_EQ(orth::cholqr(m, k, A.data(), m, R.data(), false, false), Status::Success);
    EXPECT_LT(orthonormality_error(m, k, A.data(), m), 1e-15);
}

TEST_F(TestOrth, invalid_arguments_throw)
{
    std::vector<double> A(12, 1.0), work(16);
    std::vector<int64_t> ipiv(4);
    EXPECT_THROW((void) orth::cholqr(3, 4, A.data(), 3, work.data()), RandLAPACK::Error);   // m < k
    EXPECT_THROW((void) orth::hqr(4, 3, A.data(), 3, work.data()), RandLAPACK::Error);      // lda < m
    EXPECT_THROW((void) orth::plu<double>(4, 3, nullptr, 4, ipiv.data()), RandLAPACK::Error);
    EXPECT_THROW((void) orth::cholqr<double>(4, 3, A.data(), 4, nullptr), RandLAPACK::Error);
    EXPECT_THROW((void) orth::orthonormalize(static_cast<RandLAPACK::OrthMethod>(99), 4, 3, A.data(), 4, work.data()),
                 RandLAPACK::Error);
    EXPECT_THROW((void) orth::stabilize(static_cast<RandLAPACK::StabMethod>(99), 4, 3, A.data(), 4, work.data(), ipiv.data()),
                 RandLAPACK::Error);
    EXPECT_THROW(orth::scratch_size(static_cast<RandLAPACK::OrthMethod>(-1), 3), RandLAPACK::Error);
    EXPECT_EQ(orth::cholqr<double>(4, 0, nullptr, 4, nullptr), Status::Success);
}

// The orthogonalizer objects SYRF and REVD2 take forward to the functions and keep their 0/1 contract.
TEST_F(TestOrth, wrapper_objects_match_the_functions)
{
    const int64_t m = 25, k = 5;
    auto A = padded_gaussian(m, k, m, 0.0, 11);
    std::vector<double> work(k * k);
    std::vector<int64_t> ipiv(k);

    auto B = A, C = A;
    ASSERT_EQ(orth::cholqr(m, k, B.data(), m, work.data()), Status::Success);
    EXPECT_EQ(RandLAPACK::CholQRQ<double>(false, false).call(m, k, C.data()), 0);
    EXPECT_LE(max_abs_diff(B, C), 1e-14);

    B = A; C = A;
    ASSERT_EQ(orth::hqr(m, k, B.data(), m, work.data()), Status::Success);
    EXPECT_EQ(RandLAPACK::HQRQ<double>(false, false).call(m, k, C.data()), 0);
    EXPECT_LE(max_abs_diff(B, C), 1e-14);

    B = A; C = A;
    ASSERT_EQ(orth::plu(m, k, B.data(), m, ipiv.data()), Status::Success);
    EXPECT_EQ(RandLAPACK::PLUL<double>(false, false).call(m, k, C.data()), 0);
    EXPECT_LE(max_abs_diff(B, C), 1e-14);

    std::fill(C.begin(), C.end(), 0.0);
    EXPECT_EQ(RandLAPACK::CholQRQ<double>(false, false).call(m, k, C.data()), 1);
}
