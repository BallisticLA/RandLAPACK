#include "RandLAPACK.hh"
#include "rl_blaspp.hh"
#include "rl_lapackpp.hh"
#include "rl_gen.hh"

#include <RandBLAS.hh>

#include <fstream>
#include <gtest/gtest.h>

class TestRF : public ::testing::Test
{
    protected:

    virtual void SetUp() {};

    virtual void TearDown() {};

    template <typename T>
    struct RFTestData {
        int64_t row;
        int64_t col;
        int64_t rank;
        std::vector<T> A;
        std::vector<T> A_cpy;
        std::vector<T> Q;
        std::vector<T> Buf1;
        std::vector<T> Buf2;
        std::vector<T> Q_cpy;
        std::vector<T> Q_hat_cpy;

        RFTestData(int64_t m, int64_t n, int64_t k) :
        A(m * n, 0.0), 
        A_cpy(m * n, 0.0),
        Q(m * k, 0.0), 
        Buf1(k * n, 0.0), 
        Buf2(n * m, 0.0), 
        Q_cpy(m * k, 0.0), 
        Q_hat_cpy(m * n, 0.0) 
        {
            row = m;
            col = n;
            rank = k;
        }
    };

    // PLU-stabilized row sketch, Householder orthonormalization.
    template <typename T, typename RNG>
    static typename RandLAPACK::RF<T, RNG>::Options rf_options(
        bool verbose, bool cond_check, int64_t p, int64_t passes_per_iteration) {
        typename RandLAPACK::RF<T, RNG>::Options o;
        o.rs.passes = p;
        o.rs.passes_per_stab = passes_per_iteration;
        o.rs.stab = RandLAPACK::StabMethod::plu;
        o.rs.cond_check = cond_check;
        o.rs.verbose = verbose;
        o.orth = RandLAPACK::OrthMethod::hqr;
        o.cond_check = cond_check;
        o.verbose = verbose;
        return o;
    }

    template <typename T>
    static void orth_and_copy_computational_helper(RFTestData<T> &all_data) {
        
        auto m = all_data.row;
        auto n = all_data.col;

        lapack::lacpy(MatrixType::General, m, n, all_data.A.data(), m, all_data.A_cpy.data(), m);
        
        std::vector<T> tau(n);
        ASSERT_EQ(RandLAPACK::orth::hqr(m, n, all_data.A_cpy.data(), m, tau.data()), RandLAPACK::Status::Success);

        lapack::lacpy(MatrixType::General, m, n, all_data.A_cpy.data(), m, all_data.Q_hat_cpy.data(), m);
    }

    /// General test for QB:
    /// Computes QB factorzation, and checks:
    /// 1. A - QB
    /// 2. B - \transpose{Q}A
    /// 3. I - \transpose{Q}Q
    /// 4. A_k - QB = U_k\Sigma_k\transpose{V_k} - QB
    template <typename T, typename RNG>
    static void test_RF_general(
        RFTestData<T> &all_data,
        RandLAPACK::RF<T, RNG> &RF,
        RandBLAS::RNGState<RNG> &state) {

        auto m = all_data.row;
        auto n = all_data.col;
        auto k = all_data.rank;

        ASSERT_EQ(RF.call(m, n, all_data.A.data(), m, k, all_data.Q.data(), state), RandLAPACK::Status::Success);

        // Reassing pointers because Q, B have been resized
        T* Q_dat = all_data.Q.data();
        T* Q_cpy_dat = all_data.Q_cpy.data();
        T* Buf1_dat = all_data.Buf1.data();
        T* Buf2_dat = all_data.Buf2.data();
        T* Q_hat_dat = all_data.A_cpy.data();
        T* Q_hat_cpy_dat = all_data.Q_hat_cpy.data();

        lapack::lacpy(MatrixType::General, m, k, Q_dat, m, Q_cpy_dat, m);

        std::vector<T> Ident(k * k, 0.0);
        T* Ident_dat = Ident.data();
        // Generate a reference identity
        RandLAPACK::util::eye(k, k, Ident);

        // TEST 1: Q'Q = I
        blas::syrk(Layout::ColMajor, Uplo::Upper, Op::Trans, k, m, 1.0, Q_dat, m, -1.0, Ident_dat, k);

        // TEST 2:
        // Q' * Q_hat = Buf1
        blas::gemm(Layout::ColMajor, Op::Trans, Op::NoTrans, k, n, m, 1.0, Q_dat, m, Q_hat_dat, m, 0.0, Buf1_dat, k);
        // Q * Buf1 - Q_hat
        blas::gemm(Layout::ColMajor, Op::NoTrans, Op::NoTrans, m, k, k, 1.0, Q_dat, m, Buf1_dat, k, -1.0, Q_hat_cpy_dat, m);

        // Q_hat' * Q = Buf2
        blas::gemm(Layout::ColMajor, Op::Trans, Op::NoTrans, n, k, m, 1.0, Q_hat_dat, m, Q_dat, m, 0.0, Buf2_dat, n);
        // Q_hat * Buf2 - Q
        blas::gemm(Layout::ColMajor, Op::NoTrans, Op::NoTrans, m, k, n, 1.0, Q_hat_dat, m, Buf2_dat, n, -1.0, Q_cpy_dat, m);

        T test_tol = std::pow(std::numeric_limits<T>::epsilon(), 0.625);
        // Test 1 Output
        T norm_test_1 = lapack::lansy(lapack::Norm::Fro, Uplo::Upper, k, Ident_dat, k);
        std::cout << "FRO NORM OF Q'Q - I:   " << std::scientific << norm_test_1 << "\n";
        ASSERT_NEAR(norm_test_1, 0, test_tol);

        // Test 1 Output
        T norm1_test_2 = lapack::lange(Norm::Fro, m, n, Q_hat_cpy_dat, m);
        T norm2_test_2 = lapack::lange(Norm::Fro, m, k, Q_cpy_dat, m);
        std::cout << "FRO NORM OF QQ' * Q_hat - Q_hat:   " << std::scientific << norm1_test_2 << "\n";
        std::cout << "FRO NORM OF Q_hat Q_hat' * Q = Q:   " << std::scientific << norm2_test_2 << "\n";
        ASSERT_NEAR(std::min(norm1_test_2, norm2_test_2), 0, test_tol);
    }
};

TEST_F(TestRF, Polynomial_Decay_general1)
{
    int64_t m = 100;
    int64_t n = 100;
    int64_t k = 100;
    int64_t p = 5;
    int64_t passes_per_iteration = 1;
    auto state = RandBLAS::RNGState();

    //Subroutine parameters
    bool verbose = false;
    bool cond_check = true;

    auto all_data = new RFTestData<double>(m, n, k);
    RandLAPACK::RF<double, r123::Philox4x32> RF(rf_options<double, r123::Philox4x32>(verbose, cond_check, p, passes_per_iteration));
    
    RandLAPACK::gen::mat_gen_info<double> m_info(m, n, RandLAPACK::gen::polynomial);
    m_info.cond_num = 2025;
    m_info.rank = k;
    m_info.exponent = 2.0;
    RandLAPACK::gen::mat_gen(m_info, (*all_data).A.data(), state);

    orth_and_copy_computational_helper(*all_data);
    
    test_RF_general(*all_data, RF, state);

    delete all_data;
}

TEST_F(TestRF, Polynomial_Decay_general2)
{
    int64_t m = 100;
    int64_t n = 100;
    int64_t k = 50;
    int64_t p = 5;
    int64_t passes_per_iteration = 1;
    auto state = RandBLAS::RNGState();

    //Subroutine parameters
    bool verbose = false;
    bool cond_check = true;

    auto all_data = new RFTestData<double>(m, n, k);
    RandLAPACK::RF<double, r123::Philox4x32> RF(rf_options<double, r123::Philox4x32>(verbose, cond_check, p, passes_per_iteration));
    
    RandLAPACK::gen::mat_gen_info<double> m_info(m, n, RandLAPACK::gen::polynomial);
    m_info.cond_num = 2025;
    m_info.rank = k;
    m_info.exponent = 2.0;
    RandLAPACK::gen::mat_gen(m_info, (*all_data).A.data(), state);

    orth_and_copy_computational_helper(*all_data);
    
    test_RF_general(*all_data, RF, state);

    delete all_data;
}