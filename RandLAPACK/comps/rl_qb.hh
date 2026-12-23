#pragma once

#include "rl_orth.hh"
#include "rl_rf.hh"
#include "rl_blaspp.hh"
#include "rl_lapackpp.hh"
#include "rl_util.hh"
#include "rl_concepts.hh"
#include "rl_dense_linop.hh"
#include "rl_downdatable_linop.hh"
#include "rl_exceptions.hh"
#include "rl_memory.hh"
#include "rl_status.hh"

#include <RandBLAS.hh>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

namespace RandLAPACK {

template <typename T, typename RNG> class RSVD;

/// How QB removes the accepted blocks from A before sketching the next one.
enum class Deflation {
    automatic,      ///< explicit_copy from the dense entry point, implicit from the operator one
    explicit_copy,  ///< copy A once (m*n extra memory) and subtract each Q_i B_i (2mnb flops per block);
                    ///< needs dense storage
    implicit        ///< apply A - Q B through the operator (about 2(m+n)rb extra flops per application at
                    ///< accepted rank r); cheaper than explicit_copy while r < mn/((p+2)(m+n))
};

/// Why QB's last call stopped. The first three come with Status::Success and a usable factorization of
/// the accepted rank; the others name the stage that failed.
enum class QBStop {
    none,                 ///< no call has completed
    tol_reached,          ///< the error estimate fell below tol
    error_grew,           ///< the error estimate grew (round-off); the block that raised it is dropped
    rank_limit,           ///< k columns were accepted without reaching tol
    range_finder,         ///< the range finder failed
    block_orthogonality,  ///< a new block was not orthonormal (orth_check)
    reorthogonalization,  ///< reorthonormalizing a block against the basis failed
    basis_orthogonality,  ///< the accumulated basis was not orthonormal (orth_check)
    non_finite            ///< the input or a result held NaN or Inf
};

/// Blocked randomized QB factorization: A ~ Q B with Q m-by-r orthonormal and B r-by-n, built b columns at a
/// time until ||A - Q B||_F <= tol ||A||_F (estimated) or r reaches k ("the RandLAPACK book",
/// Algorithm 11). This is a variant of [YGL:2018, Algorithm 2] that allows subspace iteration within each
/// block, through the RF range finder.
///
/// One implementation serves dense matrices and linear operators; options.deflation chooses how accepted
/// blocks are removed from A. The factors are owned by this object and read through Q() and BT(); they grow
/// with the rank reached, so a k that is only a bound does not cost k columns of storage.
template <typename T, typename RNG = RandBLAS::DefaultRNG>
class QB {
    public:
        struct Options {
            typename RF<T, RNG>::Options rf;     ///< the range finder (its check_finite is not used here)
            int64_t block_size = 32;             ///< columns added per block; the last may be narrower
            T tol = 0;                           ///< target ||A - Q B||_F / ||A||_F; raised to 100 eps at least
            OrthMethod orth = OrthMethod::hqr;   ///< reorthonormalizes each new block against the basis
            Deflation deflation = Deflation::automatic;
            bool orth_check = false;             ///< check that each new block and the basis are orthonormal
            bool cond_check = false;             ///< fail a CholQR reorthonormalization whose factor has
                                                 ///< condition number above 1/sqrt(eps)
            bool check_finite = true;            ///< scan a dense A passed to call for NaN and Inf
            bool verbose = false;                ///< print the diagnostics orth_check and cond_check compute
        };

        struct Info {
            QBStop stop_reason = QBStop::none;
            int64_t rank = 0;  ///< columns of Q and B accepted by the last call
        };

        QB() = default;
        explicit QB(const Options& opts) : opts_(opts) {}

        /// A moved-from QB keeps its options and holds no factors or workspace.
        QB(QB&& other) noexcept
            : opts_(other.opts_), info_(std::exchange(other.info_, Info{})), m_(std::exchange(other.m_, 0)),
              n_(std::exchange(other.n_, 0)), rf_(std::move(other.rf_)), A_copy_(std::move(other.A_copy_)),
              QtQi_(std::move(other.QtQi_)), orth_work_(std::move(other.orth_work_)), Q_(std::move(other.Q_)),
              BT_(std::move(other.BT_)) {}

        QB& operator=(QB&& other) noexcept {
            if (this != &other) {
                opts_ = other.opts_;
                info_ = std::exchange(other.info_, Info{});
                m_ = std::exchange(other.m_, 0);
                n_ = std::exchange(other.n_, 0);
                rf_ = std::move(other.rf_);
                A_copy_ = std::move(other.A_copy_);
                QtQi_ = std::move(other.QtQi_);
                orth_work_ = std::move(other.orth_work_);
                Q_ = std::move(other.Q_);
                BT_ = std::move(other.BT_);
            }
            return *this;
        }

        Options& options() noexcept { return opts_; }
        const Options& options() const noexcept { return opts_; }
        const Info& info() const noexcept { return info_; }

        /// Q, m-by-info().rank with orthonormal columns.
        MatrixView<T> Q() const noexcept { return {Q_.data(), m_, m_, info_.rank}; }
        /// B transposed, n-by-info().rank.
        MatrixView<T> BT() const noexcept { return {BT_.data(), n_, n_, info_.rank}; }

        /// Columns of Q and B^T allocated at the last call's dimensions.
        int64_t result_capacity() const noexcept {
            return (m_ == 0 || n_ == 0) ? 0 : std::min(Q_.capacity() / m_, BT_.capacity() / n_);
        }

        /// Factors the m-by-n column-major matrix A (leading dimension lda), with rank bound
        /// 1 <= k <= min(m, n). ||A||_F is computed here. A is not modified. Advances state.
        ///
        /// Returns Success when the error estimate fell below tol, grew, or k columns were accepted
        /// (info().stop_reason says which); a zero A gives rank 0. Returns NonFiniteInput when check_finite
        /// finds NaN or Inf in A. Otherwise returns the failing stage's status, with info().stop_reason naming
        /// the stage: the range finder's or the reorthonormalization's status, OrthogonalizationFailure from
        /// orth_check, or NonFiniteResult. The factors of the info().rank accepted columns remain readable
        /// after any return. Throws Error for invalid arguments or options.
        Status call(int64_t m, int64_t n, const T* A, int64_t lda, int64_t k, RandBLAS::RNGState<RNG>& state) {
            validate(opts_);
            check_dims(m, n, k);
            check_dense(m, A, lda);
            return run_dense(opts_, m, n, A, lda, k, state);
        }

        /// As the dense call, for a linear operator applied in column-major layout, with norm_A = ||A||_F
        /// (positive and finite) supplied by the caller. Deflation::explicit_copy requires a column-major
        /// DenseLinOp. A is not modified.
        template <linops::LinearOperator LinOp>
        Status call(LinOp& A, T norm_A, int64_t k, RandBLAS::RNGState<RNG>& state) {
            validate(opts_);
            check_dims(A.n_rows, A.n_cols, k);
            const Deflation defl = resolve(opts_.deflation, A);
            check_norm(norm_A);
            return run(opts_, A, norm_A, k, defl, state);
        }

        /// Workspace for a dense call with these dimensions and the current options; result_bound_bytes
        /// bounds Q and B at rank k.
        WorkspaceSize workspace_size(int64_t m, int64_t n, int64_t k) const {
            validate(opts_);
            return total_bytes(opts_, m, n, k, resolve_dense(opts_.deflation));
        }

        /// Workspace for an operator call on A with rank bound k and the current options.
        template <linops::LinearOperator LinOp>
        WorkspaceSize workspace_size(const LinOp& A, int64_t k) const {
            validate(opts_);
            return total_bytes(opts_, A.n_rows, A.n_cols, k, resolve(opts_.deflation, A));
        }

        /// Allocates the workspace and the factors for dense calls up to these dimensions and rank k.
        void reserve(int64_t m, int64_t n, int64_t k) {
            validate(opts_);
            reserve(opts_, m, n, k, resolve_dense(opts_.deflation));
        }

        /// Allocates the workspace and the factors for operator calls on A up to rank k.
        template <linops::LinearOperator LinOp>
        void reserve(const LinOp& A, int64_t k) {
            validate(opts_);
            reserve(opts_, A.n_rows, A.n_cols, k, resolve(opts_.deflation, A));
        }

        void release_workspace() noexcept {
            A_copy_.release();
            QtQi_.release();
            orth_work_.release();
            rf_.release_workspace();
        }

        /// Frees Q and B; their views become empty.
        void release_results() noexcept {
            Q_.release();
            BT_.release();
            info_.rank = 0;
        }

        /// Bytes this object holds, workspace and factors, its range finder's included.
        std::size_t workspace_bytes() const noexcept {
            return sizeof(T) * static_cast<std::size_t>(A_copy_.capacity() + QtQi_.capacity()
                                                        + orth_work_.capacity() + Q_.capacity() + BT_.capacity())
                 + rf_.workspace_bytes();
        }

    private:
        template <typename, typename> friend class RSVD;

        struct Sizes {
            int64_t a_copy = 0;  ///< the deflated copy of A (explicit_copy)
            int64_t qtqi = 0;    ///< Q^T Q_i for a block ending at column cols, leading dimension cols
            int64_t orth = 0;    ///< reorthonormalization scratch for a block of b columns
            int64_t q = 0;       ///< Q with cols columns
            int64_t bt = 0;      ///< B^T with cols columns
        };

        static void validate(const Options& o) {
            RF<T, RNG>::validate(o.rf);
            randlapack_require(o.block_size > 0) << "block_size=" << o.block_size << " must be > 0";
            randlapack_require(std::isfinite(o.tol) && o.tol >= T(0)) << "tol=" << o.tol << " must be finite and >= 0";
            orth::validate(o.orth);
            randlapack_require(o.deflation == Deflation::automatic || o.deflation == Deflation::explicit_copy
                               || o.deflation == Deflation::implicit)
                << "invalid Deflation value " << static_cast<int>(o.deflation);
        }

        static void check_dims(int64_t m, int64_t n, int64_t k) {
            randlapack_require(k >= 1 && k <= std::min(m, n))
                << "rank bound k=" << k << " must lie in [1, min(m=" << m << ", n=" << n << ")]";
        }

        static void check_dense(int64_t m, const T* A, int64_t lda) {
            randlapack_require(A != nullptr) << "A is null";
            randlapack_require(lda >= std::max<int64_t>(1, m)) << "lda=" << lda << " < max(1, m=" << m << ")";
        }

        static void check_norm(T norm_A) {
            randlapack_require(std::isfinite(norm_A) && norm_A > T(0))
                << "norm_A=" << norm_A << " must be the positive, finite Frobenius norm of A";
        }

        static Deflation resolve_dense(Deflation d) {
            return d == Deflation::automatic ? Deflation::explicit_copy : d;
        }

        template <typename LinOp>
        static Deflation resolve(Deflation d, const LinOp& A) {
            if (d == Deflation::automatic)
                return Deflation::implicit;
            if (d == Deflation::explicit_copy) {
                if constexpr (std::is_same_v<LinOp, linops::DenseLinOp<T>>)
                    randlapack_require(A.buff_layout == Layout::ColMajor)
                        << "explicit_copy deflation needs a column-major DenseLinOp";
                else
                    throw Error("explicit_copy deflation needs a DenseLinOp; use implicit for other operators");
            }
            return d;
        }

        static int64_t block_width(const Options& o, int64_t k) { return std::min(o.block_size, k); }

        // Every buffer's size, for factors of cols columns built in blocks of b. The call takes each block's
        // sizes from here; at cols = k and b = block_width they bound the whole call, for workspace_size and
        // reserve.
        static Sizes sizes(int64_t m, int64_t n, int64_t cols, int64_t b, const Options& o, Deflation defl) {
            Sizes s;
            if (defl == Deflation::explicit_copy)
                s.a_copy = util::checked_mul(m, n);
            if (cols > b)
                s.qtqi = util::checked_mul(cols, b);
            s.orth = orth::scratch_size(o.orth, b);
            s.q = util::checked_mul(m, cols);
            s.bt = util::checked_mul(n, cols);
            return s;
        }

        static WorkspaceSize total_bytes(const Options& o, int64_t m, int64_t n, int64_t k, Deflation defl) {
            check_dims(m, n, k);
            const Sizes s = sizes(m, n, k, block_width(o, k), o, defl);
            WorkspaceSize w = RF<T, RNG>::total_bytes(o.rf, m, n, block_width(o, k));
            w.host_bytes += sizeof(T) * static_cast<std::size_t>(s.a_copy + s.qtqi + s.orth);
            w.result_bound_bytes = sizeof(T) * static_cast<std::size_t>(s.q + s.bt);
            return w;
        }

        void reserve(const Options& o, int64_t m, int64_t n, int64_t k, Deflation defl) {
            check_dims(m, n, k);
            const Sizes s = sizes(m, n, k, block_width(o, k), o, defl);
            A_copy_.ensure(s.a_copy);
            QtQi_.ensure(s.qtqi);
            orth_work_.ensure(s.orth);
            rf_.reserve(o.rf, m, n, block_width(o, k));
            // Keep factors a call might still read, so a view taken before reserve stays valid until the
            // next call.
            Q_.grow(std::max(s.q, Q_.capacity()), Q_.capacity());
            BT_.grow(std::max(s.bt, BT_.capacity()), BT_.capacity());
        }

        // Dense entry, shared with RSVD: scan, compute the norm, wrap A and run. Arguments are checked.
        Status run_dense(const Options& o, int64_t m, int64_t n, const T* A, int64_t lda, int64_t k,
                         RandBLAS::RNGState<RNG>& state) {
            linops::DenseLinOp<T> A_op(m, n, A, lda, Layout::ColMajor);
            start(m, n);
            if (o.check_finite && !util::all_finite(m, n, A, lda))
                return stop(QBStop::non_finite, Status::NonFiniteInput);
            const T norm_A = lapack::lange(Norm::Fro, m, n, A, lda);
            if (!std::isfinite(norm_A))
                return stop(QBStop::non_finite, Status::NonFiniteResult);
            if (norm_A == T(0))
                return stop(QBStop::tol_reached, Status::Success);
            return run(o, A_op, norm_A, k, resolve_dense(o.deflation), state);
        }

        void start(int64_t m, int64_t n) {
            m_ = m;
            n_ = n;
            info_ = Info{};
        }

        Status stop(QBStop reason, Status status) {
            info_.stop_reason = reason;
            return status;
        }

        // The algorithm, shared by both entry points and by RSVD. defl is resolved (explicit_copy only with
        // a column-major DenseLinOp); A is applied in column-major layout.
        template <linops::LinearOperator LinOp>
        Status run(const Options& o, LinOp& A, T norm_A, int64_t k, Deflation defl, RandBLAS::RNGState<RNG>& state) {
            const int64_t m = A.n_rows;
            const int64_t n = A.n_cols;
            start(m, n);
            const Sizes s = sizes(m, n, k, block_width(o, k), o, defl);
            orth_work_.ensure(s.orth);
            if (defl == Deflation::explicit_copy) {
                if constexpr (std::is_same_v<LinOp, linops::DenseLinOp<T>>) {
                    T* A_cpy = A_copy_.ensure(s.a_copy);
                    lapack::lacpy(MatrixType::General, m, n, A.A_buff, A.lda, A_cpy, m);
                    linops::DenseLinOp<T> A_work(m, n, A_cpy, m, Layout::ColMajor);
                    // A_cpy -= Q_i B_i, for the block accepted before the one about to start.
                    auto deflate = [&](int64_t curr, int64_t b_prev) {
                        if (curr == 0) return;
                        blas::gemm(Layout::ColMajor, Op::NoTrans, Op::Trans, m, n, b_prev, (T) -1.0,
                                   Q_.data() + m * (curr - b_prev), m, BT_.data() + n * (curr - b_prev), n,
                                   (T) 1.0, A_cpy, m);
                    };
                    return blocks(o, defl, A_work, norm_A, k, deflate, state);
                }
            }
            // A - Q B through views of the accepted factors, refreshed wherever the storage now lives.
            linops::DowndatableLinOp<T, LinOp> A_work(A, k);
            auto deflate = [&](int64_t curr, int64_t) { A_work.set_factors(Q_.data(), BT_.data(), curr); };
            return blocks(o, defl, A_work, norm_A, k, deflate, state);
        }

        // The blocked loop. deflate(curr_sz, b_prev) removes the accepted blocks from A_work before each block.
        template <typename WorkOp, typename Deflate>
        Status blocks(const Options& o, Deflation defl, WorkOp& A_work, T norm_A, int64_t k, Deflate&& deflate,
                      RandBLAS::RNGState<RNG>& state) {
            const int64_t m = A_work.n_rows;
            const int64_t n = A_work.n_cols;
            const T tol = std::max(o.tol, 100 * std::numeric_limits<T>::epsilon());
            int64_t b_sz = block_width(o, k);
            int64_t b_prev = 0;
            int64_t curr_sz = 0;
            T norm_B = 0.0;
            T prev_err = 0.0;
            T approx_err = 0.0;
            T* orth_work = orth_work_.data();
            int64_t& rank = info_.rank;

            while (curr_sz < k) {
                b_sz = std::min(b_sz, k - curr_sz);
                const int64_t next_sz = curr_sz + b_sz;

                // Q and B^T grow geometrically, capped at k columns.
                const Sizes need = sizes(m, n, next_sz, b_sz, o, defl);
                if (need.q > Q_.capacity() || need.bt > BT_.capacity()) {
                    const int64_t cols = std::min(k, std::max(next_sz, 2 * result_capacity()));
                    const Sizes grown = sizes(m, n, cols, b_sz, o, defl);
                    Q_.grow(grown.q, m * curr_sz);
                    BT_.grow(grown.bt, n * curr_sz);
                }
                deflate(curr_sz, b_prev);
                T* Q = Q_.data();
                T* Q_i = Q + m * curr_sz;
                T* BT_i = BT_.data() + n * curr_sz;

                if (Status st = rf_.run(o.rf, A_work, b_sz, Q_i, state); st != Status::Success)
                    return stop(QBStop::range_finder, st);

                if (o.orth_check && (RL_TEST_FAULT("qb.block_orthogonality") || util::orthogonality_check(m, b_sz, Q_i, o.verbose)))
                    return stop(QBStop::block_orthogonality, Status::OrthogonalizationFailure);

                if (curr_sz != 0) {
                    // Q_i = orth(Q_i - Q (Q' Q_i))
                    T* QtQi = QtQi_.ensure(need.qtqi);
                    blas::gemm(Layout::ColMajor, Op::Trans, Op::NoTrans, curr_sz, b_sz, m, (T) 1.0, Q, m, Q_i, m, (T) 0.0, QtQi, next_sz);
                    blas::gemm(Layout::ColMajor, Op::NoTrans, Op::NoTrans, m, b_sz, curr_sz, (T) -1.0, Q, m, QtQi, next_sz, (T) 1.0, Q_i, m);
                    Status st = RL_TEST_FAULT("qb.reorthogonalization") ? Status::CholeskyFailure
                        : orth::orthonormalize(o.orth, m, b_sz, Q_i, m, orth_work, o.cond_check, o.verbose);
                    if (st != Status::Success)
                        return stop(QBStop::reorthogonalization, st);
                }

                // B_i' = A_work' * Q_i
                A_work(Layout::ColMajor, Op::Trans, Op::NoTrans, n, b_sz, m, (T) 1.0, Q_i, m, (T) 0.0, BT_i, n);

                const T norm_B_i = lapack::lange(Norm::Fro, n, b_sz, BT_i, n);
                if (!std::isfinite(norm_B_i))
                    return stop(QBStop::non_finite, Status::NonFiniteResult);
                norm_B = std::hypot(norm_B, norm_B_i);
                prev_err = approx_err;
                approx_err = std::sqrt(std::abs(norm_A - norm_B)) * (std::sqrt(norm_A + norm_B) / norm_A);

                // Round-off has taken over: keep the blocks before this one.
                if ((curr_sz > 0) && (approx_err > prev_err))
                    return finish(QBStop::error_grew);

                if (o.orth_check && (RL_TEST_FAULT("qb.basis_orthogonality") || util::orthogonality_check(m, next_sz, Q, o.verbose)))
                    return stop(QBStop::basis_orthogonality, Status::OrthogonalizationFailure);

                curr_sz = next_sz;
                rank = curr_sz;
                b_prev = b_sz;

                if (approx_err < tol)
                    return finish(QBStop::tol_reached);
            }
            return finish(QBStop::rank_limit);
        }

        // A usable stop: the accepted factors must be finite.
        Status finish(QBStop reason) {
            const int64_t r = info_.rank;
            if (!util::all_finite(m_, r, Q_.data(), m_) || !util::all_finite(n_, r, BT_.data(), n_))
                return stop(QBStop::non_finite, Status::NonFiniteResult);
            return stop(reason, Status::Success);
        }

        Options opts_;
        Info info_;
        int64_t m_ = 0;
        int64_t n_ = 0;
        RF<T, RNG> rf_;
        util::GrowBuffer<T> A_copy_;
        util::GrowBuffer<T> QtQi_;
        util::GrowBuffer<T> orth_work_;
        util::GrowBuffer<T> Q_;   ///< result: Q, m-by-rank, leading dimension m
        util::GrowBuffer<T> BT_;  ///< result: B^T, n-by-rank, leading dimension n
};

} // end namespace RandLAPACK
