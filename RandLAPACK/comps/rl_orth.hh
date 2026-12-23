#pragma once

#include "rl_blaspp.hh"
#include "rl_lapackpp.hh"
#include "rl_util.hh"
#include "rl_exceptions.hh"
#include "rl_memory.hh"
#include "rl_status.hh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace RandLAPACK {

/// How a basis is orthonormalized (the range finder's output, QB's new blocks).
enum class OrthMethod {
    cholqr,  ///< Cholesky QR: one SYRK, POTRF and TRSM. Fails on a numerically rank-deficient input.
    hqr      ///< Householder QR (GEQRF, then UNGQR forms Q).
};

/// How the iterates of a power iteration are kept well conditioned between passes.
enum class StabMethod {
    none,    ///< no stabilization
    cholqr,  ///< as OrthMethod::cholqr
    hqr,     ///< as OrthMethod::hqr
    plu      ///< LU with partial pivoting, keeping the row-permuted unit lower factor; not orthonormal
};

namespace orth {

inline void validate(OrthMethod method) {
    randlapack_require(method == OrthMethod::cholqr || method == OrthMethod::hqr)
        << "invalid OrthMethod value " << static_cast<int>(method);
}

inline void validate(StabMethod method) {
    randlapack_require(method == StabMethod::none || method == StabMethod::cholqr
                       || method == StabMethod::hqr || method == StabMethod::plu)
        << "invalid StabMethod value " << static_cast<int>(method);
}

/// Elements of T scratch that orthonormalize needs for k columns.
inline int64_t scratch_size(OrthMethod method, int64_t k) {
    validate(method);
    return method == OrthMethod::cholqr ? util::checked_mul(k, k) : k;
}

/// Elements of T scratch that stabilize needs for k columns.
inline int64_t scratch_size(StabMethod method, int64_t k) {
    validate(method);
    if (method == StabMethod::cholqr) return util::checked_mul(k, k);
    return method == StabMethod::hqr ? k : 0;
}

/// Pivots that stabilize needs for k columns.
inline int64_t pivot_size(StabMethod method, int64_t k) {
    validate(method);
    return method == StabMethod::plu ? k : 0;
}

namespace internal {
template <typename T>
void check_args(int64_t m, int64_t k, const T* A, int64_t lda) {
    randlapack_require(k >= 0 && m >= k) << "need m >= k >= 0, got m=" << m << ", k=" << k;
    randlapack_require(lda >= std::max<int64_t>(1, m)) << "lda=" << lda << " < max(1, m=" << m << ")";
    randlapack_require(k == 0 || A != nullptr) << "A is null";
}
} // namespace internal

/// Overwrites the m-by-k matrix A (m >= k, leading dimension lda) with the Q factor of its Cholesky QR.
/// R is k*k scratch and holds the triangular factor on return.
///
/// Returns CholeskyFailure when POTRF meets a nonpositive or non-finite pivot (A is then unchanged).
/// With cond_check, also returns OrthogonalizationFailure, leaving A unchanged, when cond(R) exceeds
/// 1/sqrt(eps): Q would then be far from orthonormal. verbose prints that condition number.
template <typename T>
Status cholqr(int64_t m, int64_t k, T* A, int64_t lda, T* R, bool cond_check = false, bool verbose = false) {
    internal::check_args(m, k, A, lda);
    if (k == 0) return Status::Success;
    randlapack_require(R != nullptr) << "scratch R is null";
    blas::syrk(Layout::ColMajor, Uplo::Upper, Op::Trans, k, m, (T) 1.0, A, lda, (T) 0.0, R, k);
    if (lapack::potrf(Uplo::Upper, k, R, k) != 0)
        return Status::CholeskyFailure;
    // Some LAPACKs factor a NaN Gram without reporting it.
    for (int64_t j = 0; j < k; ++j)
        if (!std::isfinite(R[j + j * k]))
            return Status::CholeskyFailure;
    if (cond_check) {
        // cond_num_check reads the whole square; POTRF left the strict lower triangle unset.
        util::get_U(k, k, R, k);
        if (util::cond_num_check(k, k, R, verbose) > (1 / std::sqrt(std::numeric_limits<T>::epsilon())))
            return Status::OrthogonalizationFailure;
    }
    blas::trsm(Layout::ColMajor, Side::Right, Uplo::Upper, Op::NoTrans, Diag::NonUnit, m, k, (T) 1.0, R, k, A, lda);
    return Status::Success;
}

/// Overwrites the m-by-k matrix A (m >= k, leading dimension lda) with the Q factor of its Householder
/// QR. tau is k scratch.
template <typename T>
Status hqr(int64_t m, int64_t k, T* A, int64_t lda, T* tau) {
    internal::check_args(m, k, A, lda);
    if (k == 0) return Status::Success;
    randlapack_require(tau != nullptr) << "scratch tau is null";
    lapack::geqrf(m, k, A, lda, tau);
    lapack::ungqr(m, k, k, A, lda, tau);
    return Status::Success;
}

/// Overwrites the m-by-k matrix A (m >= k, leading dimension lda) with the row-permuted unit lower
/// factor P*L of its partially pivoted LU. ipiv is k scratch. The columns span A's range but are not
/// orthonormal.
template <typename T>
Status plu(int64_t m, int64_t k, T* A, int64_t lda, int64_t* ipiv) {
    internal::check_args(m, k, A, lda);
    if (k == 0) return Status::Success;
    randlapack_require(ipiv != nullptr) << "scratch ipiv is null";
    // A positive GETRF info means U is singular; U is discarded and L remains valid, so it is not a
    // failure here. LAPACK++ throws for a negative info.
    lapack::getrf(m, k, A, lda, ipiv);
    lapack::laset(lapack::MatrixType::Upper, m, k, (T) 0.0, (T) 1.0, A, lda);
    lapack::laswp(k, A, lda, 1, k, ipiv, 1);
    return Status::Success;
}

/// Orthonormalizes the m-by-k matrix A in place with method; work holds scratch_size(method, k)
/// elements. cond_check and verbose apply to cholqr.
template <typename T>
Status orthonormalize(OrthMethod method, int64_t m, int64_t k, T* A, int64_t lda, T* work,
                      bool cond_check = false, bool verbose = false) {
    validate(method);
    if (method == OrthMethod::cholqr)
        return cholqr(m, k, A, lda, work, cond_check, verbose);
    return hqr(m, k, A, lda, work);
}

/// Stabilizes the m-by-k matrix A in place with method; work holds scratch_size(method, k) elements
/// and ipiv pivot_size(method, k). cond_check and verbose apply to cholqr.
template <typename T>
Status stabilize(StabMethod method, int64_t m, int64_t k, T* A, int64_t lda, T* work, int64_t* ipiv,
                 bool cond_check = false, bool verbose = false) {
    validate(method);
    switch (method) {
        case StabMethod::cholqr: return cholqr(m, k, A, lda, work, cond_check, verbose);
        case StabMethod::hqr:    return hqr(m, k, A, lda, work);
        case StabMethod::plu:    return plu(m, k, A, lda, ipiv);
        default:                 return Status::Success;
    }
}

} // namespace orth

template <typename T>
class Stabilization {
    public:
        virtual ~Stabilization() {}

        virtual int call(
            int64_t m,
            int64_t k,
            T* A
        ) = 0;
};

// Orthogonalizer objects for SYRF, REVD2 and the Nystrom preconditioner, which take one as a template
// argument. Each call allocates its scratch and returns 0 on success, 1 otherwise; new code calls the
// functions in RandLAPACK::orth.

/// Cholesky QR, Q factor only (orth::cholqr).
template <typename T>
class CholQRQ : public Stabilization<T> {
    public:
        CholQRQ(bool c_check, bool verb) : cond_check(c_check), verbose(verb) {}

        int call(int64_t m, int64_t k, T* A) override {
            auto R = util::make_buffer<T>(util::checked_mul(k, k));
            return orth::cholqr(m, k, A, m, R.get(), cond_check, verbose) == Status::Success ? 0 : 1;
        }

        bool cond_check;
        bool verbose;
};

/// Householder QR, Q factor only (orth::hqr).
template <typename T>
class HQRQ : public Stabilization<T> {
    public:
        HQRQ(bool c_check, bool verb) : cond_check(c_check), verbose(verb) {}

        int call(int64_t m, int64_t k, T* A) override {
            auto tau = util::make_buffer<T>(k);
            return orth::hqr(m, k, A, m, tau.get()) == Status::Success ? 0 : 1;
        }

        bool cond_check;
        bool verbose;
};

/// Partially pivoted LU, row-permuted L factor only (orth::plu).
template <typename T>
class PLUL : public Stabilization<T> {
    public:
        PLUL(bool c_check, bool verb) : cond_check(c_check), verbose(verb) {}

        int call(int64_t m, int64_t k, T* A) override {
            auto ipiv = util::make_buffer<int64_t>(k);
            return orth::plu(m, k, A, m, ipiv.get()) == Status::Success ? 0 : 1;
        }

        bool cond_check;
        bool verbose;
};

} // end namespace RandLAPACK
