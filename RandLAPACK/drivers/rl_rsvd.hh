#pragma once

#include "rl_qb.hh"
#include "rl_blaspp.hh"
#include "rl_lapackpp.hh"
#include "rl_util.hh"
#include "rl_concepts.hh"
#include "rl_exceptions.hh"
#include "rl_memory.hh"
#include "rl_status.hh"

#include <RandBLAS.hh>
#include <algorithm>
#include <cstdint>
#include <utility>

namespace RandLAPACK {

/// Randomized truncated SVD, A ~ U diag(S) V^T with U m-by-r and V n-by-r orthonormal, from a QB
/// factorization: B = Q^T A is small, so its SVD is computed directly, and U is Q times B's left singular
/// vectors.
///
/// One implementation serves dense matrices and linear operators. The factors are owned by this object
/// and read through U(), S() and V(); r is the rank QB reached, at most the bound k given to call.
template <typename T, typename RNG = RandBLAS::DefaultRNG>
class RSVD {
    public:
        struct Options {
            typename QB<T, RNG>::Options qb;  ///< the QB factorization: block size, tolerance, deflation, ...
        };

        struct Info {
            typename QB<T, RNG>::Info qb;  ///< how QB stopped, and the rank it accepted
            int64_t rank = 0;              ///< singular triplets in U, S and V (0 unless the call succeeded)
            int64_t svd_info = 0;          ///< GESDD's info; positive when its iteration did not converge
        };

        RSVD() = default;
        explicit RSVD(const Options& opts) : opts_(opts) {}

        /// A moved-from RSVD keeps its options and holds no factors or workspace.
        RSVD(RSVD&& other) noexcept
            : opts_(other.opts_), info_(std::exchange(other.info_, Info{})), m_(std::exchange(other.m_, 0)),
              n_(std::exchange(other.n_, 0)), qb_(std::move(other.qb_)), W_(std::move(other.W_)),
              U_(std::move(other.U_)), S_(std::move(other.S_)), V_(std::move(other.V_)) {}

        RSVD& operator=(RSVD&& other) noexcept {
            if (this != &other) {
                opts_ = other.opts_;
                info_ = std::exchange(other.info_, Info{});
                m_ = std::exchange(other.m_, 0);
                n_ = std::exchange(other.n_, 0);
                qb_ = std::move(other.qb_);
                W_ = std::move(other.W_);
                U_ = std::move(other.U_);
                S_ = std::move(other.S_);
                V_ = std::move(other.V_);
            }
            return *this;
        }

        Options& options() noexcept { return opts_; }
        const Options& options() const noexcept { return opts_; }
        const Info& info() const noexcept { return info_; }

        /// U, m-by-info().rank.
        MatrixView<T> U() const noexcept { return {U_.data(), m_, m_, info_.rank}; }
        /// The singular values, info().rank of them in decreasing order (one column).
        MatrixView<T> S() const noexcept { return {S_.data(), info_.rank, info_.rank, 1}; }
        /// V (not transposed), n-by-info().rank.
        MatrixView<T> V() const noexcept { return {V_.data(), n_, n_, info_.rank}; }

        /// Computes the factors for the m-by-n column-major matrix A (leading dimension lda), with rank
        /// bound 1 <= k <= min(m, n). A is not modified. Advances state.
        ///
        /// Returns Success whenever QB did (info().qb.stop_reason says why it stopped; a zero A gives rank
        /// 0), QB's status when it failed (U, S and V are then empty), and NotConverged when GESDD did not
        /// converge (info().svd_info > 0). Throws Error for invalid arguments or options; lapack::Error
        /// from GESDD propagates.
        Status call(int64_t m, int64_t n, const T* A, int64_t lda, int64_t k, RandBLAS::RNGState<RNG>& state) {
            QB<T, RNG>::validate(opts_.qb);
            QB<T, RNG>::check_dims(m, n, k);
            QB<T, RNG>::check_dense(m, A, lda);
            start(m, n);
            return svd(qb_.run_dense(opts_.qb, m, n, A, lda, k, state));
        }

        /// As the dense call, for a linear operator applied in column-major layout, with norm_A = ||A||_F
        /// (positive and finite) supplied by the caller. A is not modified.
        template <linops::LinearOperator LinOp>
        Status call(LinOp& A, T norm_A, int64_t k, RandBLAS::RNGState<RNG>& state) {
            QB<T, RNG>::validate(opts_.qb);
            QB<T, RNG>::check_dims(A.n_rows, A.n_cols, k);
            const Deflation defl = QB<T, RNG>::resolve(opts_.qb.deflation, A);
            QB<T, RNG>::check_norm(norm_A);
            start(A.n_rows, A.n_cols);
            return svd(qb_.run(opts_.qb, A, norm_A, k, defl, state));
        }

        /// Workspace for a dense call with these dimensions and the current options, QB's factors
        /// included; result_bound_bytes bounds U, S and V at rank k.
        WorkspaceSize workspace_size(int64_t m, int64_t n, int64_t k) const {
            QB<T, RNG>::validate(opts_.qb);
            return total_bytes(m, n, k, QB<T, RNG>::resolve_dense(opts_.qb.deflation));
        }

        /// Workspace for an operator call on A with rank bound k and the current options.
        template <linops::LinearOperator LinOp>
        WorkspaceSize workspace_size(const LinOp& A, int64_t k) const {
            QB<T, RNG>::validate(opts_.qb);
            return total_bytes(A.n_rows, A.n_cols, k, QB<T, RNG>::resolve(opts_.qb.deflation, A));
        }

        /// Allocates the workspace and the factors for dense calls up to these dimensions and rank k.
        void reserve(int64_t m, int64_t n, int64_t k) {
            QB<T, RNG>::validate(opts_.qb);
            reserve(m, n, k, QB<T, RNG>::resolve_dense(opts_.qb.deflation));
        }

        /// Allocates the workspace and the factors for operator calls on A up to rank k.
        template <linops::LinearOperator LinOp>
        void reserve(const LinOp& A, int64_t k) {
            QB<T, RNG>::validate(opts_.qb);
            reserve(A.n_rows, A.n_cols, k, QB<T, RNG>::resolve(opts_.qb.deflation, A));
        }

        /// Frees the workspace, QB's factors included.
        void release_workspace() noexcept {
            W_.release();
            qb_.release_workspace();
            qb_.release_results();
        }

        /// Frees U, S and V; their views become empty.
        void release_results() noexcept {
            U_.release();
            S_.release();
            V_.release();
            info_.rank = 0;
        }

        /// Bytes this object holds, workspace and factors, QB's included.
        std::size_t workspace_bytes() const noexcept {
            return sizeof(T) * static_cast<std::size_t>(W_.capacity() + U_.capacity() + S_.capacity() + V_.capacity())
                 + qb_.workspace_bytes();
        }

    private:
        struct Sizes {
            int64_t w = 0;  ///< GESDD's k-by-k right factor
            int64_t u = 0;  ///< U
            int64_t s = 0;  ///< the singular values
            int64_t v = 0;  ///< V
        };

        // Every buffer's size for rank r; the call uses the rank QB reached, workspace_size and reserve the bound.
        static Sizes sizes(int64_t m, int64_t n, int64_t r) {
            return Sizes{util::checked_mul(r, r), util::checked_mul(m, r), r, util::checked_mul(n, r)};
        }

        WorkspaceSize total_bytes(int64_t m, int64_t n, int64_t k, Deflation defl) const {
            QB<T, RNG>::check_dims(m, n, k);
            // QB's factors are this object's workspace.
            const WorkspaceSize qb = QB<T, RNG>::total_bytes(opts_.qb, m, n, k, defl);
            const Sizes s = sizes(m, n, k);
            WorkspaceSize w;
            w.host_bytes = qb.host_bytes + qb.result_bound_bytes + sizeof(T) * static_cast<std::size_t>(s.w);
            w.result_bound_bytes = sizeof(T) * static_cast<std::size_t>(s.u + s.s + s.v);
            return w;
        }

        void reserve(int64_t m, int64_t n, int64_t k, Deflation defl) {
            QB<T, RNG>::check_dims(m, n, k);
            qb_.reserve(opts_.qb, m, n, k, defl);
            const Sizes s = sizes(m, n, k);
            W_.ensure(s.w);
            // Keep the current factors, so views taken before reserve stay readable until the next call.
            U_.grow(std::max(s.u, U_.capacity()), U_.capacity());
            S_.grow(std::max(s.s, S_.capacity()), S_.capacity());
            V_.grow(std::max(s.v, V_.capacity()), V_.capacity());
        }

        void start(int64_t m, int64_t n) {
            m_ = m;
            n_ = n;
            info_ = Info{};
        }

        // The SVD of B, computed in place on QB's B^T, which is therefore not valid afterwards.
        Status svd(Status qb_status) {
            info_.qb = qb_.info();
            if (qb_status != Status::Success)
                return qb_status;
            const int64_t m = m_;
            const int64_t n = n_;
            const int64_t k = info_.qb.rank;
            if (k == 0)
                return Status::Success;

            const Sizes s = sizes(m, n, k);
            T* W = W_.ensure(s.w);
            T* U = U_.ensure(s.u);
            T* S = S_.ensure(s.s);
            T* V = V_.ensure(s.v);
            // LAPACK++ throws lapack::Error for a negative info; a positive one means the divide and
            // conquer iteration did not converge.
            info_.svd_info = RL_TEST_FAULT("rsvd.gesdd") ? 1
                : lapack::gesdd(Job::SomeVec, n, k, qb_.BT_.data(), n, S, V, n, W, k);
            if (info_.svd_info > 0)
                return Status::NotConverged;
            // B^T = V diag(S) W with W k-by-k, so B = W^T diag(S) V^T and U = Q W^T.
            blas::gemm(Layout::ColMajor, Op::NoTrans, Op::Trans, m, k, k, (T) 1.0, qb_.Q_.data(), m, W, k, (T) 0.0, U, m);
            info_.rank = k;
            return Status::Success;
        }

        Options opts_;
        Info info_;
        int64_t m_ = 0;
        int64_t n_ = 0;
        QB<T, RNG> qb_;
        util::GrowBuffer<T> W_;
        util::GrowBuffer<T> U_;  ///< result: U, m-by-rank, leading dimension m
        util::GrowBuffer<T> S_;  ///< result: the singular values
        util::GrowBuffer<T> V_;  ///< result: V, n-by-rank, leading dimension n
};

} // end namespace RandLAPACK
