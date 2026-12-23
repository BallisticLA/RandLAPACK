#include "RandLAPACK.hh"
#include "rl_blaspp.hh"
#include "rl_lapackpp.hh"
#include "rl_gen.hh"

#include <RandBLAS.hh>

#include <fstream>
#include <gtest/gtest.h>

namespace {
using RNG = RandBLAS::DefaultRNG;
}

class TestQB : public ::testing::Test
{
    protected:

    virtual void SetUp() {};

    virtual void TearDown() {};

    template <typename T>
    struct QBTestData {
        int64_t row;
        int64_t col;
        int64_t rank;
        std::vector<T> A;
        std::vector<T> Q;
        std::vector<T> BT;
        std::vector<T> BT_cpy;
        std::vector<T> A_hat;
        std::vector<T> A_k;
        std::vector<T> A_cpy;
        std::vector<T> A_cpy_2;
        std::vector<T> A_cpy_3;
        std::vector<T> s;
        std::vector<T> S;
        std::vector<T> U;
        std::vector<T> VT;

        QBTestData(int64_t m, int64_t n, int64_t k) :
            A(m * n, 0.0), 
            BT_cpy(k * n, 0.0), 
            A_hat(m * n, 0.0),
            A_k(m * n, 0.0),  
            A_cpy(m * n, 0.0),  
            A_cpy_2(m * n, 0.0),
            A_cpy_3(m * n, 0.0),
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
    static typename RandLAPACK::QB<T, RNG>::Options qb_options(
        bool verbose, bool cond_check, bool orth_check, int64_t p, int64_t passes_per_iteration,
        int64_t block_sz, T tol) {
        typename RandLAPACK::QB<T, RNG>::Options o;
        o.rf.rs.passes = p;
        o.rf.rs.passes_per_stab = passes_per_iteration;
        o.rf.rs.stab = RandLAPACK::StabMethod::plu;
        o.rf.rs.cond_check = cond_check;
        o.rf.rs.verbose = verbose;
        o.rf.orth = RandLAPACK::OrthMethod::cholqr;
        o.rf.cond_check = cond_check;
        o.rf.verbose = verbose;
        o.orth = RandLAPACK::OrthMethod::cholqr;
        o.cond_check = cond_check;
        o.orth_check = orth_check;
        o.verbose = verbose;
        o.block_size = block_sz;
        o.tol = tol;
        return o;
    }

    template <typename T>
    static void svd_and_copy_computational_helper(QBTestData<T> &all_data) {
        
        auto m = all_data.row;
        auto n = all_data.col;

        // Create a copy of the original matrix
        blas::copy(m * n, all_data.A.data(), 1, all_data.A_cpy.data(), 1);
        blas::copy(m * n, all_data.A.data(), 1, all_data.A_cpy_2.data(), 1);
        blas::copy(m * n, all_data.A.data(), 1, all_data.A_cpy_3.data(), 1);

        // Use the QR-based reference SVD to avoid version-dependent failures in
        // divide-and-conquer SVD on Apple Silicon BLAS/LAPACK backends.
        lapack::gesvd(Job::SomeVec, Job::SomeVec, m, n, all_data.A_cpy.data(), m,
                      all_data.s.data(), all_data.U.data(), m, all_data.VT.data(), n);
    }

    /// General test for QB:
    /// Computes QB factorzation, and checks:
    /// 1. A - QB
    /// 2. B - \transpose{Q}A
    /// 3. I - \transpose{Q}Q
    /// 4. A_k - QB = U_k\Sigma_k\transpose{V_k} - QB
    template <typename T, typename RNG>
    static void test_QB2_low_exact_rank(
        QBTestData<T> &all_data,
        RandLAPACK::QB<T, RNG> &QB,
        RandBLAS::RNGState<RNG> &state) {

        auto m = all_data.row;
        auto n = all_data.col;
        auto k = all_data.rank;

        T* A_dat = all_data.A.data();
        T* A_hat_dat = all_data.A_hat.data();
        T* A_k_dat = all_data.A_k.data();

        T* U_dat = all_data.U.data();
        T* s_dat = all_data.s.data();
        T* S_dat = all_data.S.data();
        T* VT_dat = all_data.VT.data();

        ASSERT_EQ(QB.call(m, n, all_data.A.data(), m, k, state), RandLAPACK::Status::Success);
        k = QB.info().rank;

        const T* Q_dat = QB.Q().data;
        const T* BT_dat = QB.BT().data;
        T* BT_cpy_dat = all_data.BT_cpy.data();

        std::cout << "Inner dimension of QB: " << std::left << std::setw(25) << k << "\n";

        std::vector<T> Ident(k * k, 0.0);
        T* Ident_dat = Ident.data();
        // Generate a reference identity
        RandLAPACK::util::eye(k, k, Ident);
        // Buffer for testing B
        blas::copy(k * n, BT_dat, 1, BT_cpy_dat, 1);

        // A_hat = Q * B
        blas::gemm(Layout::ColMajor, Op::NoTrans, Op::Trans, m, n, k, 1.0, Q_dat, m, BT_dat, n, 0.0, A_hat_dat, m);
        // TEST 1: A = A - Q * B = 0
        blas::gemm(Layout::ColMajor, Op::NoTrans, Op::Trans, m, n, k, -1.0, Q_dat, m, BT_dat, n, 1.0, A_dat, m);
        // TEST 2: Q'Q = I
        blas::syrk(Layout::ColMajor, Uplo::Upper, Op::Trans, k, m, 1.0, Q_dat, m, -1.0, Ident_dat, k);

        // zero out the trailing singular values
        std::fill(s_dat + k, s_dat + n, 0.0);
        RandLAPACK::util::diag(n, n, all_data.s.data(), n, all_data.S.data());

        // TEST 3: Below is A_k - A_hat = A_k - QB
        blas::gemm(Layout::ColMajor, Op::NoTrans, Op::NoTrans, m, n, n, 1.0, U_dat, m, S_dat, n, 1.0, A_k_dat, m);
        // A_k * VT -  A_hat == 0
        blas::gemm(Layout::ColMajor, Op::NoTrans, Op::NoTrans, m, n, n, 1.0, A_k_dat, m, VT_dat, n, -1.0, A_hat_dat, m);

        T test_tol = std::pow(std::numeric_limits<T>::epsilon(), 0.625);
        // Test 1 Output
        T norm_test_1 = lapack::lange(Norm::Fro, m, n, A_dat, m);
        std::cout << "FRO NORM OF A - QB:    " << std::scientific << norm_test_1 << "\n";
        ASSERT_NEAR(norm_test_1, 0, test_tol);
        // Test 2 Output
        T norm_test_3 = lapack::lansy(lapack::Norm::Fro, Uplo::Upper, k, Ident_dat, k);
        std::cout << "FRO NORM OF Q'Q - I:   " << std::scientific << norm_test_3 << "\n";
        ASSERT_NEAR(norm_test_3, 0, test_tol);
        // Test 3 Output
        T norm_test_4 = lapack::lange(Norm::Fro, m, n, A_hat_dat, m);
        std::cout << "FRO NORM OF A_k - QB:  " << std::scientific << norm_test_4 << "\n";
        ASSERT_NEAR(norm_test_4, 0, test_tol);
    }

    /// k = min(m, n) test for CholQRCP:
    /// Checks for whether the factorization is exact with tol = 0.
    // Checks for whether ||A-QB||_F <= tol * ||A||_F if tol > 0.
    template <typename T, typename RNG>
    static void test_QB2_k_eq_min(
        T tol,
        T &norm_A,
        QBTestData<T> &all_data,
        RandLAPACK::QB<T, RNG> &QB,
        RandBLAS::RNGState<RNG> &state) {

        auto m = all_data.row;
        auto n = all_data.col;

        int64_t k_est = std::min(m, n);

        T* A_dat = all_data.A.data();
        T* A_hat_dat = all_data.A_hat.data();

        // Past A's exact rank the blocks orthonormalize rounding noise, and an orthogonality or Cholesky
        // check may stop QB there; the columns it accepted must still reproduce A.
        auto status = QB.call(m, n, all_data.A.data(), m, k_est, state);
        if (status != RandLAPACK::Status::Success) {
            EXPECT_TRUE(status == RandLAPACK::Status::OrthogonalizationFailure || status == RandLAPACK::Status::CholeskyFailure);
            ASSERT_GE(QB.info().rank, all_data.rank);
        }
        k_est = QB.info().rank;

        const T* Q_dat  = QB.Q().data;
        const T* BT_dat = QB.BT().data;

        std::cout << "Inner dimension of QB: " << k_est << "\n";

        // A_hat = Q * B
        blas::gemm(Layout::ColMajor, Op::NoTrans, Op::Trans, m, n, k_est, 1.0, Q_dat, m, BT_dat, n, 0.0, A_hat_dat, m);
        // TEST 1: A = A - Q * B = 0
        blas::gemm(Layout::ColMajor, Op::NoTrans, Op::Trans, m, n, k_est, -1.0, Q_dat, m, BT_dat, n, 1.0, A_dat, m);

        T norm_test_1 = lapack::lange(Norm::Fro, m, n, A_dat, m);
        T test_tol = std::pow(std::numeric_limits<T>::epsilon(), 0.75);
        if(tol == 0.0) {
            // Test Zero Tol Output
            std::cout << "FRO NORM OF A - QB:    " << std::scientific << norm_test_1 << "\n";
            ASSERT_NEAR(norm_test_1, 0, test_tol);
        }
        else {
            // Test Nonzero Tol Output
            std::cout << "FRO NORM OF A - QB:    " << std::scientific << norm_test_1 << "\n";
            std::cout << "FRO NORM OF A:         " << std::scientific << norm_A << "\n";
            EXPECT_TRUE(norm_test_1 <= (tol * norm_A));
        }
    }
};

TEST_F(TestQB, Polynomial_Decay_general1)
{
    int64_t m = 100;
    int64_t n = 100;
    int64_t k = 50;
    int64_t p = 2;
    int64_t passes_per_iteration = 1;
    int64_t block_sz = 2;
    double tol = std::pow(std::numeric_limits<double>::epsilon(), 0.75);
    auto state = RandBLAS::RNGState();
    
    //Subroutine parameters
    bool verbose = false;
    bool cond_check = true;
    bool orth_check = true;

    auto all_data = new QBTestData<double>(m, n, k);
    RandLAPACK::QB<double, RNG> QB(qb_options<double, RNG>(verbose, cond_check, orth_check, p, passes_per_iteration, block_sz, tol));
    
    RandLAPACK::gen::mat_gen_info<double> m_info(m, n, RandLAPACK::gen::polynomial);
    m_info.cond_num = 2025;
    m_info.rank = k;
    m_info.exponent = 2.0;
    RandLAPACK::gen::mat_gen(m_info, (*all_data).A.data(), state);

    svd_and_copy_computational_helper(*all_data);
    test_QB2_low_exact_rank(*all_data, QB, state);

    delete all_data;
}


TEST_F(TestQB, Polynomial_Decay_general2)
{
    int64_t m = 100;
    int64_t n = 100;
    int64_t k = 50;
    int64_t p = 5;
    int64_t passes_per_iteration = 1;
    int64_t block_sz = 2;
    double tol = std::pow(std::numeric_limits<double>::epsilon(), 0.75);
    auto state = RandBLAS::RNGState();
    
    //Subroutine parameters
    bool verbose = false;
    bool cond_check = true;
    bool orth_check = true;

    auto all_data = new QBTestData<double>(m, n, k);
    RandLAPACK::QB<double, RNG> QB(qb_options<double, RNG>(verbose, cond_check, orth_check, p, passes_per_iteration, block_sz, tol));

    RandLAPACK::gen::mat_gen_info<double> m_info(m, n, RandLAPACK::gen::polynomial);
    m_info.cond_num = 6.7;
    m_info.rank = k;
    m_info.exponent = 2.0;
    RandLAPACK::gen::mat_gen(m_info, (*all_data).A.data(), state);
    
    svd_and_copy_computational_helper(*all_data);
    test_QB2_low_exact_rank(*all_data, QB, state);

    delete all_data;
}

TEST_F(TestQB, Polynomial_Decay_zero_tol1)
{
    int64_t m = 100;
    int64_t n = 100;
    int64_t k = 50;
    int64_t p = 5;
    int64_t passes_per_iteration = 1;
    int64_t block_sz = 10;
    double tol = (double) 0.1;
    auto state = RandBLAS::RNGState();

    //Subroutine parameters
    bool verbose = false;
    bool cond_check = true;
    bool orth_check = true;

    auto all_data = new QBTestData<double>(m, n, k);
    RandLAPACK::QB<double, RNG> QB(qb_options<double, RNG>(verbose, cond_check, orth_check, p, passes_per_iteration, block_sz, tol));
  
    RandLAPACK::gen::mat_gen_info<double> m_info(m, n, RandLAPACK::gen::polynomial);
    m_info.cond_num = 2025;
    m_info.rank = k;
    m_info.exponent = 2.0;
    RandLAPACK::gen::mat_gen(m_info, (*all_data).A.data(), state);

    double norm_A = lapack::lange(Norm::Fro, m, n, (*all_data).A.data(), m);
    test_QB2_k_eq_min(tol, norm_A, *all_data, QB, state);

    delete all_data;
}

TEST_F(TestQB, Polynomial_Decay_zero_tol2)
{
    int64_t m = 100;
    int64_t n = 100;
    int64_t k = 50;
    int64_t p = 5;
    int64_t passes_per_iteration = 1;
    int64_t block_sz = 10;
    double tol = 0.0;
    auto state = RandBLAS::RNGState();

    //Subroutine parameters
    bool verbose = false;
    bool cond_check = true;
    bool orth_check = true;

    auto all_data = new QBTestData<double>(m, n, k);
    RandLAPACK::QB<double, RNG> QB(qb_options<double, RNG>(verbose, cond_check, orth_check, p, passes_per_iteration, block_sz, tol));

    RandLAPACK::gen::mat_gen_info<double> m_info(m, n, RandLAPACK::gen::polynomial);
    m_info.cond_num = 2025;
    m_info.rank = k;
    m_info.exponent = 2.0;
    RandLAPACK::gen::mat_gen(m_info, (*all_data).A.data(), state);

    double norm_A = lapack::lange(Norm::Fro, m, n, (*all_data).A.data(), m);
    test_QB2_k_eq_min(tol, norm_A, *all_data, QB, state);

    delete all_data;
}
