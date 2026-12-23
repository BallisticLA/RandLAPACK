#include "RandLAPACK.hh"
#include "rl_blaspp.hh"
#include "rl_lapackpp.hh"
#include "rl_gen.hh"

#include <RandBLAS.hh>
#include <fstream>
#include <iomanip>
#include <gtest/gtest.h>

namespace {
using RNG = RandBLAS::DefaultRNG;
}


class TestRSVD : public ::testing::Test
{
    protected:

    virtual void SetUp() {};

    virtual void TearDown() {};

    template <typename T>
    struct RSVDTestData {
        int64_t row;
        int64_t col;
        int64_t rank;
        std::vector<T> A;
        // For results comparison
        std::vector<T> A_approx_determ;
        std::vector<T> A_approx_determ_duf;
        std::vector<T> A_k;
        std::vector<T> A_cpy;
        // For RSVD
        std::vector<T> s1;
        std::vector<T> S1;
        std::vector<T> U1;
        std::vector<T> V1;
        // For low-rank SVD
        std::vector<T> s;
        std::vector<T> S;
        std::vector<T> U;
        std::vector<T> VT;

        RSVDTestData(int64_t m, int64_t n, int64_t k) :
        A(m * n, 0.0),
        // For results comparison
        A_approx_determ(m * n, 0.0),
        A_approx_determ_duf (m * k, 0.0),
        A_k(m * n, 0.0),
        A_cpy (m * n, 0.0),

        // For RSVD
        s1(n, 0.0),
        S1(n * n, 0.0),
        U1(m * n, 0.0),
        V1(n * n, 0.0),

        // For low-rank SVD
        s(n, 0.0),
        S(n * n, 0.0),
        U(m * n, 0.0),
        VT(n * n, 0.0)
        {
            row = m;
            col = n;
            rank = k;
        }
    };

    // PLU-stabilized row sketch, CholQR orthonormalization in the range finder and in QB.
    template <typename T, typename RNG>
    static typename RandLAPACK::RSVD<T, RNG>::Options rsvd_options(
        bool verbose, bool cond_check, bool orth_check, int64_t p, int64_t passes_per_iteration,
        int64_t block_sz, T tol) {
        typename RandLAPACK::RSVD<T, RNG>::Options o;
        o.qb.rf.rs.passes = p;
        o.qb.rf.rs.passes_per_stab = passes_per_iteration;
        o.qb.rf.rs.stab = RandLAPACK::StabMethod::plu;
        o.qb.rf.rs.cond_check = cond_check;
        o.qb.rf.rs.verbose = verbose;
        o.qb.rf.orth = RandLAPACK::OrthMethod::cholqr;
        o.qb.rf.cond_check = cond_check;
        o.qb.rf.verbose = verbose;
        o.qb.orth = RandLAPACK::OrthMethod::cholqr;
        o.qb.cond_check = cond_check;
        o.qb.orth_check = orth_check;
        o.qb.verbose = verbose;
        o.qb.block_size = block_sz;
        o.qb.tol = tol;
        return o;
    }

    template <typename T>
    static void computational_helper(RSVDTestData<T> &all_data) {

        auto m = all_data.row;
        auto n = all_data.col;
        
        // Create a copy of the original matrix
        blas::copy(m * n, all_data.A.data(), 1, all_data.A_cpy.data(), 1);
        // Get low-rank SVD
        lapack::gesdd(Job::SomeVec, m, n, all_data.A_cpy.data(), m, all_data.s.data(), all_data.U.data(), m, all_data.VT.data(), n);
    }

    /// General test for RSVD:
    /// Computes the decomposition factors, then checks A-U\Sigma\transpose{V}.
    template <typename T, typename RNG>
    static void test_RSVD1_general(
        RSVDTestData<T> &all_data,
        RandLAPACK::RSVD<T, RNG> &RSVD,
        RandBLAS::RNGState<RNG> &state) {

        auto m = all_data.row;
        auto n = all_data.col;
        auto k = all_data.rank;

        T* A_approx_determ_dat = all_data.A_approx_determ.data();
        T* A_approx_determ_duf_dat = all_data.A_approx_determ_duf.data();
        T* A_k_dat = all_data.A_k.data();

        T* S1_dat  = all_data.S1.data();

        T* U_dat = all_data.U.data();
        T* s_dat = all_data.s.data();
        T* S_dat = all_data.S.data();
        T* VT_dat = all_data.VT.data();

        ASSERT_EQ(RSVD.call(m, n, all_data.A.data(), m, k, state), RandLAPACK::Status::Success);
        k = RSVD.info().rank;
        const T* U1_dat = RSVD.U().data;
        T* s1_dat = all_data.s1.data();
        std::copy(RSVD.S().data, RSVD.S().data + k, s1_dat);
        const T* V1_dat = RSVD.V().data;

        // Construnct A_approx_determ = U1 * S1 * V1^T
        // Turn vector into diagonal matrix
        RandLAPACK::util::diag(k, k, s1_dat, k, S1_dat);
        // U1 * S1 = A_approx_determ_duf
        blas::gemm(Layout::ColMajor, Op::NoTrans, Op::NoTrans, m, k, k, 1.0, U1_dat, m, S1_dat, k, 1.0, A_approx_determ_duf_dat, m);
        // A_approx_determ_duf * V1^T =  A_approx_determ
        blas::gemm(Layout::ColMajor, Op::NoTrans, Op::Trans, m, n, k, 1.0, A_approx_determ_duf_dat, m, V1_dat, n, 0.0, A_approx_determ_dat, m);

        //T norm_test_4 = lapack::lange(Norm::Fro, m, n, A_cpy_dat, m);
        //std::cout << "FRO NORM OF A_k - QB:  " << std::scientific << norm_test_4 << "\n";

        // zero out the trailing singular values
        std::fill(s_dat + k, s_dat + n, 0.0);
        RandLAPACK::util::diag(n, n, all_data.s.data(), n, all_data.S.data());

        // TEST 4: Below is A_k - A_approx_determ = A_k - QB
        blas::gemm(Layout::ColMajor, Op::NoTrans, Op::NoTrans, m, n, n, 1.0, U_dat, m, S_dat, n, 1.0, A_k_dat, m);
        // A_k * VT -  A_hat == 0
        blas::gemm(Layout::ColMajor, Op::NoTrans, Op::NoTrans, m, n, n, 1.0, A_k_dat, m, VT_dat, n, -1.0, A_approx_determ_dat, m);

        T norm_test_4 = lapack::lange(Norm::Fro, m, n, A_approx_determ_dat, m);
        std::cout << "FRO NORM OF A_k - QB:  " << std::scientific << norm_test_4 << "\n";
        //ASSERT_NEAR(norm_test_4, 0, std::pow(std::numeric_limits<T>::epsilon(), 0.625));
    }
};

TEST_F(TestRSVD, SimpleTest)
{ 
    int64_t m = 10;
    int64_t n = 10;
    int64_t k = 5;
    int64_t p = 10;
    int64_t passes_per_iteration = 1;
    int64_t block_sz = 2;
    double tol = std::pow(std::numeric_limits<double>::epsilon(), 0.5625);
    auto state = RandBLAS::RNGState();

    //Subroutine parameters
    bool verbose = false;
    bool cond_check = true;
    bool orth_check = true;

    auto all_data = new RSVDTestData<double>(m, n, k);
    RandLAPACK::RSVD<double, RNG> RSVD(rsvd_options<double, RNG>(verbose, cond_check, orth_check, p, passes_per_iteration, block_sz, tol));

    RandLAPACK::gen::mat_gen_info<double> m_info(m, n, RandLAPACK::gen::polynomial);
    m_info.cond_num = 2;
    m_info.rank = k;
    RandLAPACK::gen::mat_gen(m_info, (*all_data).A.data(), state);

    computational_helper(*all_data);
    test_RSVD1_general(*all_data, RSVD, state);

    delete all_data;
}

// ========== LinOp-based RSVD tests ==========

// LinOp RSVD produces comparable quality to raw-pointer RSVD.
TEST_F(TestRSVD, LinOpDense) {
    int64_t m = 200;
    int64_t n = 100;
    int64_t k = 20;
    int64_t p = 2;
    int64_t passes_per_iteration = 1;
    int64_t block_sz = 5;
    double tol = std::pow(std::numeric_limits<double>::epsilon(), 0.85);
    auto state = RandBLAS::RNGState();

    // Generate matrix
    double* A = new double[m * n]();
    RandLAPACK::gen::mat_gen_info<double> m_info(m, n, RandLAPACK::gen::polynomial);
    m_info.cond_num = 2;
    m_info.rank = k;
    RandLAPACK::gen::mat_gen(m_info, A, state);

    // Save a pristine copy for preservation check
    double* A_saved = new double[m * n];
    lapack::lacpy(MatrixType::General, m, n, A, m, A_saved, m);

    // Copy for raw-pointer path; both interfaces preserve the input.
    double* A_copy = new double[m * n];
    lapack::lacpy(MatrixType::General, m, n, A, m, A_copy, m);

    // Run 1: Raw-pointer RSVD
    auto state1 = RandBLAS::RNGState();
    RandLAPACK::RSVD<double, RNG> rsvd1(rsvd_options<double, RNG>(false, false, false, p, passes_per_iteration, block_sz, tol));
    ASSERT_EQ(rsvd1.call(m, n, A_copy, m, k, state1), RandLAPACK::Status::Success);
    int64_t k1 = rsvd1.info().rank;
    const double* U1 = rsvd1.U().data; const double* S1 = rsvd1.S().data; const double* V1 = rsvd1.V().data;

    // Compute ||A - U1*S1*V1^T||_F
    EXPECT_TRUE(std::equal(A_copy, A_copy + m*n, A_saved));
    // Reload the reference before forming the reconstruction error.
    lapack::lacpy(MatrixType::General, m, n, A, m, A_copy, m);
    // U1_S = U1 * diag(S1)
    double* U1_S = new double[m * k1]();
    lapack::lacpy(MatrixType::General, m, k1, U1, m, U1_S, m);
    for (int64_t i = 0; i < k1; ++i)
        blas::scal(m, S1[i], &U1_S[m * i], 1);
    // A_copy -= U1_S * V1^T
    blas::gemm(Layout::ColMajor, Op::NoTrans, Op::Trans, m, n, k1, -1.0, U1_S, m, V1, n, 1.0, A_copy, m);
    double err_raw = lapack::lange(Norm::Fro, m, n, A_copy, m);
    double norm_A = lapack::lange(Norm::Fro, m, n, A, m);
    printf("Raw-pointer RSVD: ||A - USV^T||_F / ||A||_F = %e, k=%lld\n",
           err_raw / norm_A, static_cast<long long>(k1));

    // Run 2: LinOp RSVD
    auto state2 = RandBLAS::RNGState();
    RandLAPACK::RSVD<double, RNG> rsvd2(rsvd_options<double, RNG>(false, false, false, p, passes_per_iteration, block_sz, tol));
    RandLAPACK::linops::DenseLinOp<double> A_linop(m, n, A, m, Layout::ColMajor);
    ASSERT_EQ(rsvd2.call(A_linop, norm_A, k, state2), RandLAPACK::Status::Success);
    int64_t k2 = rsvd2.info().rank;
    const double* U2 = rsvd2.U().data; const double* S2 = rsvd2.S().data; const double* V2 = rsvd2.V().data;

    // Compute ||A - U2*S2*V2^T||_F
    double* A_check = new double[m * n];
    lapack::lacpy(MatrixType::General, m, n, A, m, A_check, m);
    double* U2_S = new double[m * k2]();
    lapack::lacpy(MatrixType::General, m, k2, U2, m, U2_S, m);
    for (int64_t i = 0; i < k2; ++i)
        blas::scal(m, S2[i], &U2_S[m * i], 1);
    blas::gemm(Layout::ColMajor, Op::NoTrans, Op::Trans, m, n, k2, -1.0, U2_S, m, V2, n, 1.0, A_check, m);
    double err_linop = lapack::lange(Norm::Fro, m, n, A_check, m);
    printf("LinOp RSVD:       ||A - USV^T||_F / ||A||_F = %e, k=%lld\n",
           err_linop / norm_A, static_cast<long long>(k2));

    // Both should achieve good quality
    ASSERT_LE(err_raw / norm_A, 1e-10);
    ASSERT_LE(err_linop / norm_A, 1e-10);

    // Verify A was NOT modified by LinOp path
    // A_saved was made before any RSVD call
    blas::axpy(m * n, -1.0, A_saved, 1, A, 1);
    double preservation_err = lapack::lange(Norm::Fro, m, n, A, m);
    printf("A preservation: ||A_after - A_before||_F = %e\n", preservation_err);
    ASSERT_EQ(preservation_err, 0.0);

    // Cleanup. A must be freed here and not earlier: it is aliased into A_linop above and
    // is destructively modified in place by the axpy preservation check just above.
    delete[] A; delete[] A_saved; delete[] A_copy; delete[] A_check;
    delete[] U1_S; delete[] U2_S;
}
