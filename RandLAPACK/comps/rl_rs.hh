#pragma once

#include "rl_orth.hh"
#include "rl_blaspp.hh"
#include "rl_lapackpp.hh"
#include "rl_util.hh"
#include "rl_concepts.hh"
#include "rl_dense_linop.hh"
#include "rl_exceptions.hh"
#include "rl_memory.hh"
#include "rl_status.hh"

#include <RandBLAS.hh>
#include <algorithm>
#include <cstdint>

namespace RandLAPACK {

template <typename T, typename RNG> class RF;

/// Row sketcher: returns an n-by-k matrix Omega for sketching the m-by-n matrix A as Y = A * Omega,
/// with range(Omega) well aligned with A's leading right singular vectors. It takes options.passes
/// steps of a power method that starts from a Gaussian matrix and applies A and A^T in turn,
/// stabilizing the iterate every options.passes_per_stab applications ("the RandLAPACK book",
/// Algorithm 8).
///
/// This is [ZM:2020, Algorithm 3.3] stopped one step early, so that it returns Omega rather than an
/// orthonormal basis for Y, with three differences: any number of passes over A is allowed, including
/// zero; the stabilization method is an option ([ZM:2020] uses LU); and so is the number of passes
/// between stabilizations.
///
/// One implementation serves dense matrices and linear operators: the dense call wraps A in a
/// DenseLinOp.
template <typename T, typename RNG = RandBLAS::DefaultRNG>
class RS {
    public:
        struct Options {
            int64_t passes = 2;                ///< applications of A or A^T; 0 returns the random start
            int64_t passes_per_stab = 1;       ///< stabilize after every this many applications
            StabMethod stab = StabMethod::plu;
            bool cond_check = false;           ///< record each iterate's condition number in info() (an
                                               ///< SVD per pass); fails a CholQR stabilization whose
                                               ///< factor has condition number above 1/sqrt(eps)
            bool check_finite = true;          ///< scan a dense A passed to call for NaN and Inf
            bool verbose = false;              ///< print the condition numbers cond_check computes
        };

        struct Info {
            int64_t passes = 0;  ///< applications of A or A^T the last call completed
            T max_cond = 0;      ///< with cond_check, the largest iterate condition number seen
        };

        RS() = default;
        explicit RS(const Options& opts) : opts_(opts) {}

        Options& options() noexcept { return opts_; }
        const Options& options() const noexcept { return opts_; }
        const Info& info() const noexcept { return info_; }

        /// Writes Omega, n-by-k column-major with leading dimension n, for the m-by-n column-major matrix A
        /// (leading dimension lda); 1 <= k <= min(m, n). A is not modified. Advances state.
        ///
        /// Returns NonFiniteInput when check_finite finds NaN or Inf in A, the stabilizer's status when it
        /// fails (CholQR: CholeskyFailure or, with cond_check, OrthogonalizationFailure), and
        /// NonFiniteResult when Omega is not finite. Throws Error for invalid arguments or options.
        Status call(int64_t m, int64_t n, const T* A, int64_t lda, int64_t k, T* Omega,
                    RandBLAS::RNGState<RNG>& state) {
            validate(opts_);
            check_dims(m, n, k, Omega);
            randlapack_require(A != nullptr) << "A is null";
            linops::DenseLinOp<T> A_op(m, n, A, lda, Layout::ColMajor);
            info_ = Info{};
            if (opts_.check_finite && !util::all_finite(m, n, A, lda))
                return Status::NonFiniteInput;
            return finish(run(opts_, A_op, k, Omega, state), n, k, Omega);
        }

        /// As the dense call, for a linear operator applied in column-major layout. A is not modified.
        template <linops::LinearOperator LinOp>
        Status call(LinOp& A, int64_t k, T* Omega, RandBLAS::RNGState<RNG>& state) {
            validate(opts_);
            check_dims(A.n_rows, A.n_cols, k, Omega);
            info_ = Info{};
            return finish(run(opts_, A, k, Omega, state), A.n_cols, k, Omega);
        }

        /// Workspace for a call with these dimensions and the current options.
        WorkspaceSize workspace_size(int64_t m, int64_t n, int64_t k) const {
            validate(opts_);
            return bytes(sizes(m, n, k, opts_));
        }

        /// Allocates the workspace for calls up to these dimensions with the current options.
        void reserve(int64_t m, int64_t n, int64_t k) { reserve(opts_, m, n, k); }

        void release_workspace() noexcept {
            omega1_.release();
            stab_work_.release();
            ipiv_.release();
        }

        /// Bytes of workspace this object holds.
        std::size_t workspace_bytes() const noexcept {
            return sizeof(T) * static_cast<std::size_t>(omega1_.capacity() + stab_work_.capacity())
                 + sizeof(int64_t) * static_cast<std::size_t>(ipiv_.capacity());
        }

    private:
        template <typename, typename> friend class RF;

        struct Sizes {
            int64_t omega1 = 0;  ///< the m-by-k iterate
            int64_t stab = 0;    ///< stabilizer scratch
            int64_t ipiv = 0;    ///< stabilizer pivots
        };

        static void validate(const Options& o) {
            randlapack_require(o.passes >= 0) << "passes=" << o.passes << " must be >= 0";
            randlapack_require(o.passes_per_stab > 0) << "passes_per_stab=" << o.passes_per_stab << " must be > 0";
            orth::validate(o.stab);
        }

        static void check_dims(int64_t m, int64_t n, int64_t k, const T* Omega) {
            randlapack_require(k >= 1 && k <= std::min(m, n))
                << "sketch size k=" << k << " must lie in [1, min(m=" << m << ", n=" << n << ")]";
            randlapack_require(Omega != nullptr) << "Omega is null";
        }

        static Sizes sizes(int64_t m, int64_t n, int64_t k, const Options& o) {
            (void) n;
            Sizes s;
            if (o.passes > 0)
                s.omega1 = util::checked_mul(m, k);
            if (o.passes >= o.passes_per_stab) {
                s.stab = orth::scratch_size(o.stab, k);
                s.ipiv = orth::pivot_size(o.stab, k);
            }
            return s;
        }

        static WorkspaceSize bytes(const Sizes& s) {
            WorkspaceSize w;
            w.host_bytes = sizeof(T) * static_cast<std::size_t>(s.omega1 + s.stab)
                         + sizeof(int64_t) * static_cast<std::size_t>(s.ipiv);
            return w;
        }

        void reserve(const Options& o, int64_t m, int64_t n, int64_t k) {
            Sizes s = sizes(m, n, k, o);
            omega1_.ensure(s.omega1);
            stab_work_.ensure(s.stab);
            ipiv_.ensure(s.ipiv);
        }

        Status finish(Status status, int64_t n, int64_t k, const T* Omega) const {
            if (status == Status::Success && !util::all_finite(n, k, Omega, n))
                return Status::NonFiniteResult;
            return status;
        }

        // The algorithm, shared by both entry points and by RF. o is the caller's options (RF passes its
        // own nested ones); A is applied in column-major layout and never scanned here.
        template <linops::LinearOperator LinOp>
        Status run(const Options& o, LinOp& A, int64_t k, T* Omega, RandBLAS::RNGState<RNG>& state) {
            const int64_t m = A.n_rows;
            const int64_t n = A.n_cols;
            const int64_t p = o.passes;
            const int64_t q = o.passes_per_stab;
            int64_t& p_done = info_.passes;
            p_done = 0;
            info_.max_cond = 0;

            const Sizes s = sizes(m, n, k, o);
            T* Omega_1 = omega1_.ensure(s.omega1);
            T* stab_work = stab_work_.ensure(s.stab);
            int64_t* ipiv = ipiv_.ensure(s.ipiv);

            auto record_cond = [&](int64_t rows, const T* X) {
                if (o.cond_check)
                    info_.max_cond = std::max(info_.max_cond, util::cond_num_check(rows, k, X, o.verbose));
            };
            auto stabilize = [&](int64_t rows, T* X) {
                if (p_done % q != 0)
                    return Status::Success;
                return orth::stabilize(o.stab, rows, k, X, rows, stab_work, ipiv, o.cond_check, o.verbose);
            };

            if (p % 2 == 0) {
                RandBLAS::DenseDist D(n, k);
                state = RandBLAS::fill_dense(D, Omega, state);
            } else {
                RandBLAS::DenseDist D(m, k);
                state = RandBLAS::fill_dense(D, Omega_1, state);

                // Omega = A' * Omega_1
                A(Layout::ColMajor, Op::Trans, Op::NoTrans, n, k, m, (T) 1.0, Omega_1, m, (T) 0.0, Omega, n);
                ++p_done;
                if (Status st = stabilize(n, Omega); st != Status::Success)
                    return st;
            }

            while (p - p_done > 0) {
                // Omega_1 = A * Omega
                A(Layout::ColMajor, Op::NoTrans, Op::NoTrans, m, k, n, (T) 1.0, Omega, n, (T) 0.0, Omega_1, m);
                ++p_done;
                record_cond(m, Omega_1);
                if (Status st = stabilize(m, Omega_1); st != Status::Success)
                    return st;

                // Omega = A' * Omega_1
                A(Layout::ColMajor, Op::Trans, Op::NoTrans, n, k, m, (T) 1.0, Omega_1, m, (T) 0.0, Omega, n);
                ++p_done;
                record_cond(n, Omega);
                if (Status st = stabilize(n, Omega); st != Status::Success)
                    return st;
            }
            return Status::Success;
        }

        Options opts_;
        Info info_;
        util::GrowBuffer<T> omega1_;
        util::GrowBuffer<T> stab_work_;
        util::GrowBuffer<int64_t> ipiv_;
};

} // end namespace RandLAPACK
