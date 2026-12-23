#pragma once

#include "rl_rs.hh"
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

template <typename T, typename RNG> class QB;

/// Range finder: returns an m-by-k matrix Q with orthonormal columns whose range approximates A's
/// leading left singular subspace; range(Q) lies in range(A) if rank(A) >= k and contains it otherwise.
/// It computes Q = orth(A * Omega) with Omega from an RS row sketcher ("the RandLAPACK book",
/// Algorithm 9). This is [HMT:2011, Algorithms 4.3 and 4.4], with the subspace iteration structured as
/// in [ZM:2020, Algorithm 3.3] so that any number of passes over A is allowed.
///
/// One implementation serves dense matrices and linear operators: the dense call wraps A in a
/// DenseLinOp.
template <typename T, typename RNG = RandBLAS::DefaultRNG>
class RF {
    public:
        struct Options {
            typename RS<T, RNG>::Options rs;   ///< the row sketcher (its check_finite is not used here)
            OrthMethod orth = OrthMethod::hqr; ///< orthonormalizes A * Omega
            bool cond_check = false;           ///< record cond(A * Omega) in info() (an SVD); fails a
                                               ///< CholQR whose factor has condition number above 1/sqrt(eps)
            bool check_finite = true;          ///< scan a dense A passed to call for NaN and Inf
            bool verbose = false;              ///< print the condition number cond_check computes
        };

        struct Info {
            typename RS<T, RNG>::Info rs;  ///< the row sketcher's part of the last call
            T cond = 0;                    ///< with cond_check, cond(A * Omega)
        };

        RF() = default;
        explicit RF(const Options& opts) : opts_(opts) {}

        Options& options() noexcept { return opts_; }
        const Options& options() const noexcept { return opts_; }
        Info info() const noexcept { return Info{rs_.info(), cond_}; }

        /// Writes Q, m-by-k column-major with leading dimension m and orthonormal columns, for the m-by-n
        /// column-major matrix A (leading dimension lda); 1 <= k <= min(m, n). A is not modified. Advances
        /// state.
        ///
        /// Returns NonFiniteInput when check_finite finds NaN or Inf in A, the row sketcher's or the
        /// orthonormalization's status when either fails (CholQR: CholeskyFailure or, with cond_check,
        /// OrthogonalizationFailure), and NonFiniteResult when Q is not finite. Throws Error for invalid
        /// arguments or options.
        Status call(int64_t m, int64_t n, const T* A, int64_t lda, int64_t k, T* Q,
                    RandBLAS::RNGState<RNG>& state) {
            validate(opts_);
            check_dims(m, n, k, Q);
            randlapack_require(A != nullptr) << "A is null";
            linops::DenseLinOp<T> A_op(m, n, A, lda, Layout::ColMajor);
            reset_info();
            if (opts_.check_finite && !util::all_finite(m, n, A, lda))
                return Status::NonFiniteInput;
            return finish(run(opts_, A_op, k, Q, state), m, k, Q);
        }

        /// As the dense call, for a linear operator applied in column-major layout. A is not modified.
        template <linops::LinearOperator LinOp>
        Status call(LinOp& A, int64_t k, T* Q, RandBLAS::RNGState<RNG>& state) {
            validate(opts_);
            check_dims(A.n_rows, A.n_cols, k, Q);
            reset_info();
            return finish(run(opts_, A, k, Q, state), A.n_rows, k, Q);
        }

        /// Workspace for a call with these dimensions and the current options.
        WorkspaceSize workspace_size(int64_t m, int64_t n, int64_t k) const {
            validate(opts_);
            return total_bytes(opts_, m, n, k);
        }

        /// Allocates the workspace for calls up to these dimensions with the current options.
        void reserve(int64_t m, int64_t n, int64_t k) { reserve(opts_, m, n, k); }

        void release_workspace() noexcept {
            omega_.release();
            orth_work_.release();
            rs_.release_workspace();
        }

        /// Bytes of workspace this object holds, its row sketcher's included.
        std::size_t workspace_bytes() const noexcept {
            return sizeof(T) * static_cast<std::size_t>(omega_.capacity() + orth_work_.capacity())
                 + rs_.workspace_bytes();
        }

    private:
        template <typename, typename> friend class QB;

        struct Sizes {
            int64_t omega = 0;  ///< the row sketch, n-by-k
            int64_t orth = 0;   ///< orthonormalization scratch
        };

        static void validate(const Options& o) {
            RS<T, RNG>::validate(o.rs);
            orth::validate(o.orth);
        }

        static void check_dims(int64_t m, int64_t n, int64_t k, const T* Q) {
            randlapack_require(k >= 1 && k <= std::min(m, n))
                << "range finder rank k=" << k << " must lie in [1, min(m=" << m << ", n=" << n << ")]";
            randlapack_require(Q != nullptr) << "Q is null";
        }

        static Sizes sizes(int64_t m, int64_t n, int64_t k, const Options& o) {
            (void) m;
            return Sizes{util::checked_mul(n, k), orth::scratch_size(o.orth, k)};
        }

        static WorkspaceSize total_bytes(const Options& o, int64_t m, int64_t n, int64_t k) {
            const Sizes s = sizes(m, n, k, o);
            WorkspaceSize w = RS<T, RNG>::bytes(RS<T, RNG>::sizes(m, n, k, o.rs));
            w.host_bytes += sizeof(T) * static_cast<std::size_t>(s.omega + s.orth);
            return w;
        }

        void reserve(const Options& o, int64_t m, int64_t n, int64_t k) {
            const Sizes s = sizes(m, n, k, o);
            omega_.ensure(s.omega);
            orth_work_.ensure(s.orth);
            rs_.reserve(o.rs, m, n, k);
        }

        void reset_info() {
            rs_.info_ = typename RS<T, RNG>::Info{};
            cond_ = 0;
        }

        Status finish(Status status, int64_t m, int64_t k, const T* Q) const {
            if (status == Status::Success && !util::all_finite(m, k, Q, m))
                return Status::NonFiniteResult;
            return status;
        }

        // The algorithm, shared by both entry points and by QB. o is the caller's options (QB passes its
        // own nested ones); A is applied in column-major layout and never scanned here.
        template <linops::LinearOperator LinOp>
        Status run(const Options& o, LinOp& A, int64_t k, T* Q, RandBLAS::RNGState<RNG>& state) {
            const int64_t m = A.n_rows;
            const int64_t n = A.n_cols;
            const Sizes s = sizes(m, n, k, o);
            T* Omega = omega_.ensure(s.omega);
            T* orth_work = orth_work_.ensure(s.orth);
            cond_ = 0;

            if (Status st = rs_.run(o.rs, A, k, Omega, state); st != Status::Success)
                return st;

            // Q = orth(A * Omega)
            A(Layout::ColMajor, Op::NoTrans, Op::NoTrans, m, k, n, (T) 1.0, Omega, n, (T) 0.0, Q, m);
            if (o.cond_check)
                cond_ = util::cond_num_check(m, k, Q, o.verbose);
            return orth::orthonormalize(o.orth, m, k, Q, m, orth_work, o.cond_check, o.verbose);
        }

        Options opts_;
        T cond_ = 0;
        RS<T, RNG> rs_;
        util::GrowBuffer<T> omega_;
        util::GrowBuffer<T> orth_work_;
};

} // end namespace RandLAPACK
