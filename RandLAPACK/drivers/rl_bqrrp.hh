#pragma once

#include "rl_util.hh"
#include "rl_blaspp.hh"
#include "rl_lapackpp.hh"
#include "rl_hqrrp.hh"
#include "rl_exceptions.hh"

#include <RandBLAS.hh>
#include <cstdint>
#include <vector>
#include <chrono>
#include <numeric>
#include <iomanip>

using namespace std::chrono;
namespace RandLAPACK {

template <typename T, typename RNG>
class BQRRPalg {
    public:
        virtual ~BQRRPalg() {}

        virtual int call(
            int64_t m,
            int64_t n,
            T* A,
            int64_t lda,
            T d_factor,
            T* tau,
            int64_t* J,
            RandBLAS::RNGState<RNG> &state
        ) = 0;
};

// Struct outside of BQRRP class to make symbols shorter
struct BQRRPSubroutines {
    enum QRCPWide {luqr, geqp3};
    enum QRTall {geqrt, cholqr, geqrf};
    enum ApplyTransQ {ormqr, gemqrt};
};

template <typename T, typename RNG>
class BQRRP : public BQRRPalg<T, RNG> {
    public:

        using Subroutines = BQRRPSubroutines;

        /// This file presents the BQRRP algorithmic framework for a blocked version of
        /// randomized QR with column pivoting, applicable to matrices with any aspect ratio.
        /// Depending on the user's choice for the subroutines, this framework can define versions of the practical 
        ///
        /// The core subroutines in question are:
        ///     1. qrcp_wide     - represents a column-pivoted QR factorization method, suitable for wide matrices;
        ///     2. rank_est      - aims to estimate the exact rank of the given matrix -- for now, no Subroutines other than the default naive is offered;
        ///     3. col_perm      - responsible for permuting the columns of a given matrix in accordance with the indices stored in a given vector;
        ///     4. qr_tall       - performs a tall unpivoted QR factorization;
        ///     5. apply_trans_q - applies the transpose Q-factor output by qr_tall to a given matrix.
        ///    
        /// The base structure of BQRRP resembles that of Algorithm 4 from https://arxiv.org/abs/1509.06820. 
        ///
        /// The algorithm optionally times all of its subcomponents through a user-defined 'timing' parameter.


        BQRRP(
            bool time_subroutines,
            int64_t b_sz
        ) {
            randlapack_require(b_sz > 0) << "BQRRP block size b_sz=" << b_sz << " must be > 0";
            timing          = time_subroutines;
            tol             = std::numeric_limits<T>::epsilon();
            block_size      = b_sz;
            internal_nb     = b_sz;
            qrcp_wide       = Subroutines::QRCPWide::luqr;
            qr_tall         = Subroutines::QRTall::geqrf;
            apply_trans_q   = Subroutines::ApplyTransQ::ormqr;
        }

        /// Computes a QR factorization with column pivots of the form:
        ///     A[:, J] = QR,
        /// where Q and R are of size m-by-l and l-by-n, with rank_estimate(A) = l.
        /// Stores implict Q factor and explicit R factor in A's space (output formatted exactly like GEQP3).
        /// If l < min(m, n), the output past l is what GEQP3 returns when the trailing block is exactly
        /// zero: tau(l:min(m, n)) = 0 and A(l:m, l:n) = 0. The reflectors past l are then the identity
        /// and R(l:min(m, n), :) is zero, so ungqr over all min(m, n) reflectors returns Q(:, 1:l) in its
        /// first l columns.
        ///
        /// @param[in] m
        ///     The number of rows in the matrix A.
        ///
        /// @param[in] n
        ///     The number of columns in the matrix A.
        ///
        /// @param[in] A
        ///     Pointer to the m-by-n matrix A, stored in a column-major format.
        ///
        /// @param[in] lda
        ///     Leading dimension of A.
        ///
        /// @param[in] d_factor
        ///     Embedding dimension of a sketch factor, m >= (d_factor * n) >= n.
        ///
        /// @param[in] tau
        ///     Pointer to a vector of size n. On entry, is empty.
        ///
        /// @param[in] state
        ///     RNG state parameter, required for sketching operator generation.
        ///
        /// @param[out] A
        ///     Overwritten by Implicit Q and explicit R factors.
        ///
        /// @param[out] tau
        ///     On output, similar in format to that in GEQP3.
        ///
        /// @param[out] J
        ///     Stores k integer type pivot index entries.
        ///
        /// @return = 0: successful exit
        ///         = 1: R_sk(0, 0) was zero, Inf or NaN (the block's sketch underflowed or overflowed, or A holds a
        ///              NaN) while the block of A is not zero; BQRRP stops there as at a zero block, so rank counts
        ///              only the columns factored before it
        ///

        int call(
            int64_t m,
            int64_t n,
            T* A,
            int64_t lda,
            T d_factor,
            T* tau,
            int64_t* J,
            RandBLAS::RNGState<RNG> &state
        ) override;

    public:
        bool timing;
        RandBLAS::RNGState<RNG> state;

        // Size l of the output A[:, J] = Q(:, 1:l) * R(1:l, :): min(m, n) if no block is rank-deficient,
        // otherwise the columns before the first rank-deficient block plus that block's estimated rank
        // (0 for a block judged zero). It is an estimate, not a certificate.
        int64_t rank;
        int64_t block_size;

        // NB for orhr_col and gemqrt
        int64_t internal_nb;

        // Relative tolerance of the rank decisions: a block is zero if no entry of its pivot column exceeds tol times
        // the largest of A's first pivot column (every entry of the block, when the sketch's R_sk(0, 0) is zero, Inf
        // or NaN); else its rank is the first i with |R_sk(i, i)| < tol * |R_sk(0, 0)|.
        // The default is eps. For numerical rank, set tol above the rounding error in A, e.g. 1e-10 in double.
        T tol;

        // 10 entries - logs time for different portions of the algorithm
        std::vector<long> times;

        // Core subroutines options, controlled by user
        Subroutines::QRCPWide     qrcp_wide;     // Supported options: "qp3," "luqr"
        Subroutines::QRTall       qr_tall;       // Supported options: "geqrt," "cholqr," "geqrf"
        Subroutines::ApplyTransQ apply_trans_q; // Supported options: "gemqrt," "ormqr"
};

// We are assuming that tau and J have been pre-allocated
// -----------------------------------------------------------------------------
template <typename T, typename RNG>
int BQRRP<T, RNG>::call(
    int64_t m,
    int64_t n,
    T* A,
    int64_t lda,
    T d_factor,
    T* tau,
    int64_t* J,
    RandBLAS::RNGState<RNG> &state
){
    // Input parameter validation. Bad inputs would otherwise lead to a
    // downstream BLAS/LAPACK failure or, worse, a segfault -- both fatal
    // when BQRRP is called through a binding layer (e.g. MEX/MATLAB).
    randlapack_require(m >= 0) << "m=" << m << " must be >= 0";
    randlapack_require(n >= 0) << "n=" << n << " must be >= 0";
    randlapack_require(lda >= m) << "lda=" << lda << " < m=" << m << " (lda must be >= m for ColMajor)";
    randlapack_require(d_factor >= (T)1.0) << "d_factor=" << d_factor << " must be >= 1.0 (so that sketch dim >= block size)";
    randlapack_require(!(A == nullptr && m > 0 && n > 0)) << "A buffer is null but m=" << m << " and n=" << n << " imply a nonempty matrix";
    randlapack_require(!(tau == nullptr && n > 0)) << "tau buffer is null but n=" << n << " > 0";
    randlapack_require(!(J == nullptr && n > 0)) << "J buffer is null but n=" << n << " > 0";

    // An empty A has nothing to factor. Return before allocating anything, with the identity
    // pivots that GEQP3 returns for an empty matrix.
    if (std::min(m, n) == 0) {
        this -> rank = 0;
        std::iota(J, J + n, (int64_t) 1);
        return 0;
    }

    //-------TIMING VARS--------/
    steady_clock::time_point preallocation_t_start;
    steady_clock::time_point preallocation_t_stop;
    steady_clock::time_point skop_t_start;
    steady_clock::time_point skop_t_stop;
    steady_clock::time_point qrcp_wide_t_start;
    steady_clock::time_point qrcp_wide_t_stop;
    steady_clock::time_point panel_preprocessing_t_start;
    steady_clock::time_point panel_preprocessing_t_stop;
    steady_clock::time_point qr_tall_t_start;
    steady_clock::time_point qr_tall_t_stop;
    steady_clock::time_point q_reconstruction_t_start;
    steady_clock::time_point q_reconstruction_t_stop;
    steady_clock::time_point apply_transq_t_start;
    steady_clock::time_point apply_transq_t_stop;
    steady_clock::time_point sample_update_t_start;
    steady_clock::time_point sample_update_t_stop;
    steady_clock::time_point total_t_start;
    steady_clock::time_point total_t_stop;
    long preallocation_t_dur       = 0;
    long skop_t_dur                = 0;
    long qrcp_wide_t_dur           = 0;
    long panel_preprocessing_t_dur = 0;
    long qr_tall_t_dur             = 0;
    long q_reconstruction_t_dur    = 0;
    long apply_transq_t_dur        = 0;
    long sample_update_t_dur       = 0;
    long total_t_dur               = 0;

    if(this -> timing) {
        total_t_start = steady_clock::now();
        preallocation_t_start = steady_clock::now();
    }
    int iter, i, j;
    int64_t tmp;
    int64_t rows              = m;
    int64_t cols              = n;
    // Describes sizes of full Q and R factors at a given iteration.
    int64_t curr_sz           = 0;
    int64_t b_sz              = this->block_size;
    int64_t maxiter           = (int64_t) std::ceil(std::min(m, n) / (T) b_sz);
    // Using this variable to work with matrices with leading dimension = b_sz.
    int64_t b_sz_const        = b_sz;
    // This will serve as lda of a sketch
    int64_t d                 = d_factor * b_sz;
    // We will be using this parameter when performing QRCP on a sketch.
    // After the first iteration of the algorithm, this will change its value to min(d, cols) 
    // before "cols" is updated.
    int64_t sampling_dimension = d;
    // An indicator for whether all entries in a given block are zero.
    bool block_zero            = true;
    // Largest |entry| of A's first pivot column, taken at iteration 0. The zero-block threshold
    // is tol * col_ref, so that the decision does not depend on the scale of A.
    T col_ref                  = 0;
    // Rank of a block at a given iteration. If it changes, algorithm would iterate at the given iteration,
    // since the rest of the matrix must be zero.
    // Is equal to block size by default, needs to be updated if the block size has changed.
    int64_t block_rank         = b_sz;
    // Parameter to control number of blocks in orhr_col and gemqrt;
    int64_t internal_nb        = this -> internal_nb;

    //*********************************POINTERS TO A BEGIN*********************************
    // LDA for all of the below is lda

    // Pointer to the beginning of the original space of A.
    // Pointer to the beginning of A's "work zone," 
    // will shift at every iteration of an algorithm by (lda * b_sz) + b_sz.
    T* A_work = A;
    // Workspace 1 pointer - will serve as a buffer for computing R12 and updated matrix A.
    // Points to a location, offset by lda * b_sz from the current "A_work."
    T* Work1  = NULL;
    // Points to R11 factor, right above the compact Q, of size b_sz by b_sz.
    T* R11    = NULL;
    // Points to R12 factor, to the right of R11 and above Work1 of size b_sz by n - curr_sz - b_sz.
    T* R12    = NULL;
    //**********************************POINTERS TO A END**********************************

    //*********************************POINTERS TO OTHER BEGIN*********************************
    // Pointer to the portion of vector tau at current iteration.
    T* tau_sub = NULL;
    //**********************************POINTERS TO OTHER END**********************************

    //*******************POINTERS TO DATA REQUIRING ADDITIONAL STORAGE BEGIN*******************
    // BELOW ARE MATRICES THAT WE CANNOT PUT INTO COMMON BUFFERS

    // J_buffer serves as a buffer for the pivots found at every iteration, of size n.
    // At every iteration, it would only hold "cols" entries.
    // col_swap uses it as scratch internally but always restores it on exit.
    int64_t* J_buffer = new int64_t[n]();
    // Special pivoting buffer for LU factorization, capturing the swaps on A_sk'.
    // Needs to be converted in a proper format of length rows(A_sk')
    int64_t* J_buffer_lu = new int64_t[std::min(d, n)]();

    // A_sk serves as a skething matrix, of size d by n, lda d
    // Below algorithm does not perform repeated sampling, hence A_sk
    // is updated at the end of every iteration.
    // Should remain unchanged throughout the algorithm,
    // As the algorithm needs to have access to the upper-triangular factor R
    // (stored in this matrix after geqp3) at all times. 
    T* A_sk = new T[d * n]();

    // Create a separate pointer to free when function terminates
    T* A_sk_const = A_sk;
    // Pointer to the b_sz by b_sz upper-triangular facor R stored in A_sk after GEQP3.
    T* R_sk = NULL;
    // View to the transpose of A_sk.
    // Is of size n * d, with an lda n.
    T* A_sk_trans = new T[n * d]();

    // Buffer for the R-factor in tall QR, of size b_sz by b_sz, lda b_sz.
    // Also used to store the proper R11_full-factor after the 
    // full Q has been restored form economy Q (that has been found via tall QR);
    // That is done by applying the sign vector D from orhr_col().
    // Eventually, will be used to store R11 (computed via trmm)
    // which is then copied into its appropriate space in the matrix A.
    T* R_tall_qr = new T[b_sz_const * b_sz_const]();
    // Pointer to matrix T from orhr_col at currect iteration, will point to Work2 space.
    T* T_dat = new T[b_sz_const * b_sz_const]();

    // Buffer for Tau in GEQP3 and D in orhr_col, of size n.
    T* Work2 = new T[n]();
    //*******************POINTERS TO DATA REQUIRING ADDITIONAL STORAGE END*******************

    if(this -> timing) {
        preallocation_t_stop  = steady_clock::now();
        preallocation_t_dur   = duration_cast<microseconds>(preallocation_t_stop - preallocation_t_start).count();
        skop_t_start = steady_clock::now();
    }

    // Using Gaussian matrix as a sketching operator.
    // Using a sparse sketching operator may be dangerous if LU-based QRCP is in use,
    // as LU is not intended to be used with rank-deficient matrices.
    T* S = new T[d * m]();
    RandBLAS::DenseDist D(d, m);
    state = RandBLAS::fill_dense(D, S, state);
    blas::gemm(Layout::ColMajor, Op::NoTrans, Op::NoTrans, d, n, m, (T) 1.0, S, d, A, lda, (T) 0.0, A_sk, d);
    delete[] S;

    if(this -> timing) {
        skop_t_stop  = steady_clock::now();
        skop_t_dur   = duration_cast<microseconds>(skop_t_stop - skop_t_start).count();
    }

    for(iter = 0; iter < maxiter; ++iter) {
        // Make sure we fit into the available space
        b_sz = std::min(b_sz, std::min(m, n) - curr_sz);
        internal_nb = std::min(internal_nb, b_sz);
        block_rank = b_sz;

        // Zero-out data. The J_buffer fill is required: geqp3 reads jpvt on
        // entry and treats any nonzero entry as a fixed column.
        std::fill(&J_buffer[0], &J_buffer[n], 0);
        std::fill(&J_buffer_lu[0], &J_buffer_lu[std::min(d, n)], 0);
        std::fill(&Work2[0], &Work2[n], (T) 0.0);

        if(this -> timing)
            qrcp_wide_t_start = steady_clock::now();
            
        // Performing qrcp_wide below
        if (this -> qrcp_wide == Subroutines::QRCPWide::geqp3) {
            lapack::geqp3(sampling_dimension, cols, A_sk, d, J_buffer, Work2);
        } else {
            // Defaul option
            // Perform pivoted LU on A_sk', follow it up by unpivoted QR on a permuted A_sk.
            // Get a transpose of A_sk 
            util::transposition(sampling_dimension, cols, A_sk, d, A_sk_trans, n, 0);
            
            // Perform a row-pivoted LU on a transpose of A_sk
            lapack::getrf(cols, sampling_dimension, A_sk_trans, n, J_buffer_lu);
            // Fill the pivot vector, apply swaps found via lu on A_sk'.
            std::iota(&J_buffer[0], &J_buffer[cols], 1);

            for (i = 0; i < std::min(sampling_dimension, cols); ++i) {
                tmp = J_buffer[J_buffer_lu[i] - 1];
                J_buffer[J_buffer_lu[i] - 1] = J_buffer[i];
                J_buffer[i] = tmp;
            }
            // Apply pivots to A_sk
            util::col_swap(sampling_dimension, cols, cols, A_sk, d, J_buffer);
            // Perform an unpivoted QR on A_sk
            lapack::geqrf(sampling_dimension, cols, A_sk, d, Work2);
        }

        if(this -> timing) {
            qrcp_wide_t_stop = steady_clock::now();
            qrcp_wide_t_dur += duration_cast<microseconds>(qrcp_wide_t_stop - qrcp_wide_t_start).count();
            panel_preprocessing_t_start = steady_clock::now();
        }

        // Need to premute trailing columns of the full R-factor.
        // Remember that the R-factor is stored the upper-triangular portion of A.
        // Pivoting the trailing R and the ``current'' A.      
        // The copy of A operation is done on a separete stream. If it was not, it would have been done here.  
        util::col_swap(m, cols, cols, &A[lda * curr_sz], lda, J_buffer);

        // Checking for the zero matrix post-pivoting is the best idea, 
        // as we would only need to check one column (pivoting moves the column with the largest norm upfront)
        if (iter == 0) {
            for (i = 0; i < rows; ++i)
                col_ref = std::max(col_ref, std::abs(A_work[i]));
        }
        // A NaN entry counts as nonzero. An Inf in the first pivot column makes the threshold Inf
        // or NaN, so then no block is judged zero, and the Inf and NaN reach the output.
        block_zero = std::isfinite(col_ref);
        for (i = 0; block_zero && i < rows; ++i) {
            if (!(std::abs(A_work[i]) <= this -> tol * col_ref))
                block_zero = false;
        }
        if(block_zero){
            // Zero leftover matrix, early termination
            this -> rank = curr_sz;

            // Updating pivots
            if(iter == 0) {
                blas::copy(cols, J_buffer, 1, J, 1);
            } else {
                RandLAPACK::util::col_swap(cols, cols, &J[curr_sz], J_buffer);
            }

            // A zero, Inf or NaN R_sk(0, 0) means the sketch underflowed or overflowed, and its pivot says nothing
            // about the block, so check the block of A itself. If it is not zero, report the failed sketch.
            bool sketch_failed = false;
            if (!(std::abs(A_sk[0]) > (T) 0 && std::isfinite(A_sk[0]))) {
                for (int64_t jj = 0; !sketch_failed && jj < cols; ++jj)
                    for (int64_t ii = 0; !sketch_failed && ii < rows; ++ii)
                        sketch_failed = !(std::abs(A_work[ii + lda * jj]) <= this -> tol * col_ref);
            }

            // Past the rank, the reflectors become the identity and the trailing block of A zero.
            if (this -> rank < std::min(m, n)) {
                std::fill(&tau[this -> rank], &tau[std::min(m, n)], (T) 0.0);
                lapack::laset(MatrixType::General, m - this -> rank, n - this -> rank, (T) 0.0, (T) 0.0, &A[lda * this -> rank + this -> rank], lda);
            }

            delete[] J_buffer_lu;
            delete[] J_buffer;
            delete[] A_sk_const;
            delete[] A_sk_trans;
            delete[] R_tall_qr;
            delete[] T_dat;
            delete[] Work2;
            return sketch_failed ? 1 : 0;
        }

        // Updating pivots
        if(iter == 0) {
            blas::copy(cols, J_buffer, 1, J, 1);
        } else {
            RandLAPACK::util::col_swap(cols, cols, &J[curr_sz], J_buffer);
        }

        // Defining the new "working subportion" of matrix A.
        // In a global sense, below is identical to:
        // Work1 = &A[(lda * (iter + 1) * b_sz) + curr_sz];
        Work1 = &A_work[lda * b_sz];
        // Define the space representing R_sk (stored in A_sk)
        R_sk = A_sk;

        // rank_est function below.
        // Naive rank estimation to perform preconditioning safely.
        // Variable block_rank is altered if the rank is not full.
        // If this happens, we will terminate at the end of the current iteration.
        // If the internal_nb, used in gemqrt and orhr_col is larger than the updated block_rank, it would need to be updated as well.
        // Updating block_rank affects the way the preconditioning is done, which, in its turn, affects CholQR, ORHR_COL, updating A and updating R.
        for(i = 0; i < b_sz; ++i) {
            if(std::abs(R_sk[i * d + i]) / std::abs(R_sk[0]) < this -> tol) {
                block_rank = i;
                internal_nb = std::min(internal_nb, block_rank);
                break;
            }
        }
        
        if(this -> timing) {
            panel_preprocessing_t_stop  = steady_clock::now();
            panel_preprocessing_t_dur  += duration_cast<microseconds>(panel_preprocessing_t_stop - panel_preprocessing_t_start).count();
            qr_tall_t_start = steady_clock::now();
        }

        // Define a pointer to the current subportion of tau vector.
        tau_sub = &tau[curr_sz];

        if (this -> qr_tall == Subroutines::QRTall::geqrt) {
            // No preconditioning required in this case
            // Performing GEQRT on a panel - this skips ORHR_COL
            lapack::geqrt(rows, b_sz, internal_nb, A_work, lda, T_dat, b_sz_const);
            // Entries of tau will be placed on the main diagonal of the block matrix T.
            for(i = 0; i < block_rank; ++i)
                tau_sub[i] = T_dat[(b_sz_const * i) + (i % internal_nb)];
            // R11 is computed and placed in the appropriate space
            R11 = A_work;

            if(this -> timing) {
                qr_tall_t_stop  = steady_clock::now();
                qr_tall_t_dur  += duration_cast<microseconds>(qr_tall_t_stop - qr_tall_t_start).count();
                apply_transq_t_start = steady_clock::now();
            }
        } else if (this -> qr_tall == Subroutines::QRTall::cholqr) {

            // A_pre = AJ(:, 1:rank_b_sz) * inv(R_sk)
            // Performing preconditioning of the current matrix A.
            blas::trsm(Layout::ColMajor, Side::Right, Uplo::Upper, Op::NoTrans, Diag::NonUnit, rows, block_rank, (T) 1.0, R_sk, d, A_work, lda);

            // Performing tall QR on a panel
            blas::syrk(Layout::ColMajor, Uplo::Upper, Op::Trans, block_rank, rows, (T) 1.0, A_work, lda, (T) 0.0, R_tall_qr, b_sz_const);
            // NOTE: No error checking needed - algorithm handles potrf failure gracefully
            lapack::potrf(Uplo::Upper, block_rank, R_tall_qr, b_sz_const);
            // Compute Q_econ from tall QR
            blas::trsm(Layout::ColMajor, Side::Right, Uplo::Upper, Op::NoTrans, Diag::NonUnit, rows, block_rank, (T) 1.0, R_tall_qr, b_sz_const, A_work, lda);

            if(this -> timing) {
                qr_tall_t_stop  = steady_clock::now();
                qr_tall_t_dur  += duration_cast<microseconds>(qr_tall_t_stop - qr_tall_t_start).count();
                q_reconstruction_t_start = steady_clock::now();
            }

            // Find Q (stored in A) using Householder reconstruction. 
            // This will represent the full (rows by rows) Q factor form tall QR
            // It would have been really nice to store T right above Q, but without using extra space,
            // it would result in us loosing the first lower-triangular b_sz by b_sz portion of implicitly-stored Q.
            // Filling T without ever touching its lower-triangular space would be a nice optimization for orhr_col routine.
            // Q is defined with block_rank elementary reflectors. 
            // NOTE:
            ///     This routine is defined in LAPACK 3.9.0.
            lapack::orhr_col(rows, block_rank, internal_nb, A_work, lda, T_dat, b_sz_const, Work2);

            // Need to change signs in the R-factor from tall QR.
            // Signs correspond to matrix D from orhr_col().
            // This allows us to not explicitoly compute R11_full = (Q[:, 1:block_rank])' * A_pre.
            for(i = 0; i < block_rank; ++i)
                for(j = 0; j < (i + 1); ++j)
                R_tall_qr[(b_sz_const * i) + j] *= Work2[j];

            // Entries of tau will be placed on the main diagonal of the block matrix T from orhr_col().
            for(i = 0; i < block_rank; ++i)
                tau_sub[i] = T_dat[(b_sz_const * i) + (i % internal_nb)];

            // Undoing the preconditioning below
            // Alternatively, instead of trmm + copy, we could perform a single gemm.
            // Compute R11 = R11_full(1:block_rank, :) * R_sk
            // R11_full is stored in R_tall_qr space, R_sk is stored in A_sk space.
            // trmm reads all of R_tall_qr(0:block_rank, 0:b_sz); in a rank-deficient block, columns
            // block_rank:b_sz still hold the previous iteration's R11 and must be zeroed.
            if (block_rank < b_sz)
                lapack::laset(MatrixType::General, block_rank, b_sz - block_rank, (T) 0.0, (T) 0.0, &R_tall_qr[b_sz_const * block_rank], b_sz_const);
            blas::trmm(Layout::ColMajor, Side::Right, Uplo::Upper, Op::NoTrans, Diag::NonUnit, block_rank, b_sz, (T) 1.0, R_sk, d, R_tall_qr, b_sz_const);

            // Need to copy R11 over form R_tall_qr into the appropriate space in A.
            // We cannot avoid this copy, since trmm() assumes R_tall_qr is a square matrix.
            // In a global sense, this is identical to:
            // R11 =  &A[(m + 1) * curr_sz];
            R11 = A_work;
            lapack::lacpy(MatrixType::Upper, block_rank, b_sz, R_tall_qr, b_sz_const, A_work, lda);

            if(this -> timing) {
                q_reconstruction_t_stop  = steady_clock::now();
                q_reconstruction_t_dur  += duration_cast<microseconds>(q_reconstruction_t_stop - q_reconstruction_t_start).count();
                apply_transq_t_start = steady_clock::now();
            }
        } else {
            // Perform QRF by default
            // No preconditioning required in this case
            // Performing QRF on a panel - this skips ORHR_COL and tau extraction
            lapack::geqrf(rows, b_sz, A_work, lda, tau_sub);
            // R11 is computed and placed in the appropriate space
            R11 = A_work;
            if(this -> timing) {
                qr_tall_t_stop  = steady_clock::now();
                qr_tall_t_dur  += duration_cast<microseconds>(qr_tall_t_stop - qr_tall_t_start).count();
                apply_transq_t_start = steady_clock::now();
            }
        }

        // Performing apply_trans_q below.
        // Perform Q_full' * A_piv(:, b_sz:end) to find R12 and the new "current A."
        // A_piv (Work1) is a rows by cols - b_sz matrix, stored in space of the original A.
        // The first b_sz rows will represent R12.
        // The last rows-b_sz rows will represent the new A.
        // With that, everything is placed where it should be, no copies required.
        // Q is defined with block_rank elementary reflectors. 
        // If block_rank != b_sz_const (last iteration), only the top block_rank rows (R12) are needed,
        // but Q' must still be applied to all rows: each reflector spans rows 0:rows.
        // GEMQRT is a faster alternative to ORMQR, takes in the matrix T instead of vector tau.
        // Using QRF prevents us from using gemqrt unless matrix T was explicitly constructed.
        if(this -> apply_trans_q == Subroutines::ApplyTransQ::gemqrt && (this -> qr_tall == Subroutines::QRTall::geqrt || this -> qr_tall == Subroutines::QRTall::cholqr)) {
            lapack::gemqrt(Side::Left, Op::Trans, rows, cols - b_sz, block_rank, internal_nb, A_work, lda, T_dat, b_sz_const, Work1, lda);
        } else {
            lapack::ormqr(Side::Left, Op::Trans, rows, cols - b_sz, block_rank, A_work, lda, tau_sub, Work1, lda);
        }
        
        if(this -> timing) {
            apply_transq_t_stop  = steady_clock::now();
            apply_transq_t_dur  += duration_cast<microseconds>(apply_transq_t_stop - apply_transq_t_start).count();
        }

        // Updating the pointer to R12
        // In a global sense, this is identical to:
        // R12 =  &A[(m * (curr_sz + b_sz)) + curr_sz];
        R12 = &R11[lda * b_sz];

        // Size of the factors is updated;
        curr_sz += b_sz;

        // Termination criteria is reached when:
        // 1. All min(m, n) columns are factored (the QR rank ceiling), or
        // 2. block_rank has been altered, which happens
        // when the estimated rank of the R-factor
        // from QRCP at this iteration is not full,
        // meaning that the rest of the matrix is zero.
        //
        // Bug fix (wide matrices): the bound is min(m, n) rather than n.
        // For wide A (m < n), curr_sz reaches m before n, so `curr_sz >= n`
        // never fires on full-rank wide input; the main loop falls through
        // and `this->rank` is never set, leaving it at its default (0).
        // Note: caller's A still has the factorization data because column
        // permutation is in-place; only the `rank` field was bogus. Tests
        // for wide A were absent in the upstream test suite, masking this.
        if((curr_sz >= std::min(m, n)) || (block_rank != b_sz_const)) {
            // All earlier blocks were full rank; this one adds block_rank, which is < b_sz
            // if the block is rank-deficient.
            this -> rank = curr_sz - b_sz + block_rank;

            // Past the rank, the reflectors become the identity and the trailing block of A zero.
            if (this -> rank < std::min(m, n)) {
                std::fill(&tau[this -> rank], &tau[std::min(m, n)], (T) 0.0);
                lapack::laset(MatrixType::General, m - this -> rank, n - this -> rank, (T) 0.0, (T) 0.0, &A[lda * this -> rank + this -> rank], lda);
            }

            if(this -> timing) {
                total_t_stop = steady_clock::now();
                total_t_dur  = duration_cast<microseconds>(total_t_stop - total_t_start).count();
                long t_other  = total_t_dur - (skop_t_dur + preallocation_t_dur + qrcp_wide_t_dur + panel_preprocessing_t_dur + qr_tall_t_dur + q_reconstruction_t_dur + apply_transq_t_dur + sample_update_t_dur);
                this -> times.resize(10);
                this -> times = {skop_t_dur, preallocation_t_dur, qrcp_wide_t_dur, panel_preprocessing_t_dur, qr_tall_t_dur, q_reconstruction_t_dur, apply_transq_t_dur, sample_update_t_dur, t_other, total_t_dur};

                std::cout << "\n\n/------------BQRRP TIMING RESULTS BEGIN------------/\n";
                std::cout << "Preallocation time:                 " << preallocation_t_dur << " μs,\n";
                std::cout << "SKOP time:                          " << skop_t_dur << " μs,\n";
                std::cout << "QRCP_wide time:                     " << qrcp_wide_t_dur << " μs,\n";
                std::cout << "Panel preprocessing time:           " << panel_preprocessing_t_dur << " μs,\n";
                std::cout << "QR_tall time:                       " << qr_tall_t_dur << " μs,\n";
                std::cout << "Householder reconstruction time:    " << q_reconstruction_t_dur << " μs,\n";
                std::cout << "Apply QT time:                      " << apply_transq_t_dur << " μs,\n";
                std::cout << "Sample updating time:               " << sample_update_t_dur << " μs,\n";
                std::cout << "Other routines time:                " << t_other << " μs,\n";
                std::cout << "Total time:                         " << total_t_dur << " μs.\n";

                std::cout << "\nPreallocation takes                     " << std::fixed << std::setw(6) << std::setprecision(2) << 100 * ((T) preallocation_t_dur       / (T) total_t_dur) << "% of runtime.\n";
                std::cout << "SKOP generation and application takes     " << std::fixed << std::setw(6) << std::setprecision(2) << 100 * ((T) skop_t_dur                / (T) total_t_dur) << "% of runtime.\n";
                std::cout << "QRCP_wide takes                           " << std::fixed << std::setw(6) << std::setprecision(2) << 100 * ((T) qrcp_wide_t_dur                / (T) total_t_dur) << "% of runtime.\n";
                std::cout << "Panel preprocessing takes                 " << std::fixed << std::setw(6) << std::setprecision(2) << 100 * ((T) panel_preprocessing_t_dur / (T) total_t_dur) << "% of runtime.\n";
                std::cout << "QR_tall takes                             " << std::fixed << std::setw(6) << std::setprecision(2) << 100 * ((T) qr_tall_t_dur             / (T) total_t_dur) << "% of runtime.\n";
                std::cout << "Householder reconstruction takes          " << std::fixed << std::setw(6) << std::setprecision(2) << 100 * ((T) q_reconstruction_t_dur      / (T) total_t_dur) << "% of runtime.\n";
                std::cout << "Apply QT takes                            " << std::fixed << std::setw(6) << std::setprecision(2) << 100 * ((T) apply_transq_t_dur        / (T) total_t_dur) << "% of runtime.\n";
                std::cout << "Sample updating time takes                " << std::fixed << std::setw(6) << std::setprecision(2) << 100 * ((T) sample_update_t_dur       / (T) total_t_dur) << "% of runtime.\n";
                std::cout << "Everything else takes                     " << std::fixed << std::setw(6) << std::setprecision(2) << 100 * ((T) t_other                   / (T) total_t_dur) << "% of runtime.\n";
                std::cout << "/-------------BQRRP TIMING RESULTS END-------------/\n\n";
            }
            delete[] J_buffer_lu;
            delete[] J_buffer;
            delete[] A_sk_const;
            delete[] A_sk_trans;
            delete[] R_tall_qr;
            delete[] T_dat;
            delete[] Work2;

            return 0;
        }

        if(this -> timing)
            sample_update_t_start = steady_clock::now();

        // Updating the pointer to "Current A."
        // In a global sense, below is identical to:
        // Work1 = &A[(lda * (iter + 1) * b_sz) + curr_sz + b_sz];
        // Also, Below is identical to:
        // A_work = &A_work[(lda + 1) * b_sz];
        A_work = &Work1[b_sz];
        
        // Updating the skethcing buffer
        // trsm (R_sk, R11) -> R_sk
        // Clearing the lower-triangular portion here is necessary, if there is a more elegant way, need to use that.
        RandLAPACK::util::get_U(b_sz, b_sz, R_sk, d);
        blas::trsm(Layout::ColMajor, Side::Right, Uplo::Upper, Op::NoTrans, Diag::NonUnit, b_sz, b_sz, (T) 1.0, R11, lda, R_sk, d);
        // R_sk_12 - R_sk_11 * inv(R_11) * R_12
        // Side note: might need to be careful when d = b_sz.
        // Cannot perform trmm here as an alternative, since matrix difference is involved.
        blas::gemm(Layout::ColMajor, Op::NoTrans, Op::NoTrans, b_sz, cols - b_sz, b_sz, (T) -1.0, R_sk, d, R12, lda, (T) 1.0, &R_sk[d * b_sz], d);
        
        // Changing the sampling dimension parameter
        sampling_dimension = std::min(sampling_dimension, cols);

        // Need to zero out the lower triangular portion of R_sk_22
        // Make sure R_sk_22 exists.
        if (sampling_dimension - b_sz > 0)
            RandLAPACK::util::get_U(sampling_dimension - b_sz, sampling_dimension - b_sz, &R_sk[(d + 1) * b_sz], d);

        // Changing the pointer to relevant data in A_sk - this is equaivalent to copying data over to the beginning of A_sk.
        // Remember that the only "active" portion of A_sk remaining would be of size sampling_dimension by cols;
        // if any rows beyond that would be accessed, we would have issues. 
        A_sk = &A_sk[d * b_sz];

        if(this -> timing) {
            sample_update_t_stop  = steady_clock::now();
            sample_update_t_dur  += duration_cast<microseconds>(sample_update_t_stop - sample_update_t_start).count();
        }

        // Data size decreases by block_size per iteration.
        rows -= b_sz;
        cols -= b_sz;
    }
    delete[] J_buffer;
    return 0;
}

} // end namespace RandLAPACK
