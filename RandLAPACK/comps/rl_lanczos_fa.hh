#pragma once

#include "rl_blaspp.hh"
#include "rl_lapackpp.hh"
#include "rl_linops.hh"
#include "rl_util.hh"
#include "rl_memory.hh"

#include <RandBLAS.hh>
#include <chrono>
#include <cstdint>
#include <concepts>
#include <algorithm>
#include <cmath>
#include <limits>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace RandLAPACK {


namespace detail {
// Shared run+apply timing wrapper for the two Lanczos-FA classes. LanczosFA
// (scalar) and BlockLanczosFA expose the same run_lanczos / apply_f / timing /
// times / _t_matvec_us surface and are used interchangeably as the LanczosFA_t
// template parameter, so their combined-call bodies are identical; this factors
// that body out rather than duplicating it. Templated on the concrete class
// (LFA) to avoid a CRTP base for an 18-line wrapper.
template <typename T, typename LFA, linops::SymmetricLinearOperator SLO,
          std::invocable<T> F>
void lanczos_fa_timed_call(LFA& self, SLO& A, const T* B,
                           int64_t n, int64_t s, F f, int64_t d, T* out) {
    using namespace std::chrono;
    self._t_matvec_us = 0;
    self._t_reorth_us = 0;
    steady_clock::time_point t_total_start, t_lanczos_end, t_end;
    if (self.timing) t_total_start = steady_clock::now();
    self.run_lanczos(A, B, n, s, d);
    if (self.timing) t_lanczos_end = steady_clock::now();
    self.apply_f(f, n, s, d, out);
    if (self.timing) {
        t_end = steady_clock::now();
        long total_us   = duration_cast<microseconds>(t_end         - t_total_start).count();
        long lanczos_us = duration_cast<microseconds>(t_lanczos_end - t_total_start).count();
        long apply_f_us = duration_cast<microseconds>(t_end         - t_lanczos_end).count();
        long rest_us    = total_us - lanczos_us - apply_f_us;
        self.times = {self._t_matvec_us, lanczos_us, apply_f_us, rest_us, total_us, self._t_reorth_us};
    }
}
} // namespace detail


/// d-step scalar Lanczos-FA for matrix function application f(A)B.
/// Approximates f(A)B column by column: each column of B gets its own scalar
/// (single-vector) Krylov subspace of dimension d, run independently. This is
/// the per-column counterpart to BlockLanczosFA, which instead builds a single
/// joint block Krylov subspace (see rl_lanczos_fa_block.hh) and is BLAS-3
/// throughout; the two are numerically distinct algorithms.
/// See: T. Chen, "A Lanczos-FA algorithm for matrix function approximation" (2022).
///
/// Targets A ⪰ 0: Ritz values are clamped to ≥ 0 before f is applied, since a
/// Ritz value of −O(ε‖A‖) is routine for PSD A with a near-null space
/// (especially at reorth = 0) and would NaN e.g. sqrt. f must be finite at 0
/// (use log(x+1), never raw log): a breakdown or a zero input column produces
/// f(0)·0 products, which are NaN for f(0) = ±inf.
///
/// Pseudocode (batched scalar Lanczos-FA; Chen's single-vector algorithm run
/// on all s columns at once, matvecs batched into one GEMM per step). Code
/// blocks in run_lanczos / apply_f are tagged [line N] against this listing:
///    (1)  for j = 1..s:  normb[j] ← ‖B[:,j]‖;  q_{1,j} ← B[:,j] / normb[j]
///    (2)  W ← A·[q_{1,1} … q_{1,s}]                    (1 batch matvec)
///    (3)  for j:  α_{1,j} ← q_{1,j}·W[:,j]
///    (4)  for i = 1..d−1:                              (three-term recurrence)
///    (5)      for j:  r_j ← W[:,j] − α_{i,j}·q_{i,j} − β_{i,j}·q_{i−1,j}
///    (6)      if reorth:  for j:  project r_j ⟂ span{q_{1,j} … q_{i,j}}
///    (7)      for j:  β_{i+1,j} ← ‖r_j‖;  q_{i+1,j} ← r_j / β_{i+1,j}
///    (8)      W ← A·[q_{i+1,1} … q_{i+1,s}]            (1 batch matvec)
///    (9)      for j:  α_{i+1,j} ← q_{i+1,j}·W[:,j]
///   (10)  for j = 1..s:                                (reconstruction, parallel)
///   (11)      (S_j, Θ_j) ← eig( tridiag(α_{·,j}, β_{·,j}) )
///   (12)      F[:,j] ← normb[j] · Q_j · S_j · diag(f(Θ_j)) · S_j[0,:]ᵀ
/// Implementation note: line 5's β-subtraction is fused into line 8 of the
/// *previous* iteration (K_new = A·q_{i+1} − β_{i+1}·q_i), so each loop body
/// starts from the partial three-term and only subtracts the α part.
///
/// @tparam T    Floating-point scalar type.
template <typename T>
class LanczosFA {
public:
    // ---- Ritz clamp diagnostic (observability only; nothing branches on it) ----
    // This class targets A >= 0 and clamps negative Ritz values to zero before applying f,
    // because a value of -O(eps*||A||) would make sqrt or log NaN. The clamp is correct and
    // stays exactly as it was; what was missing is any way to tell that it fired. A run with
    // many clamped values has lost orthogonality, and its quadrature is being rescued rather
    // than converging, which is indistinguishable from a healthy run in every number we
    // currently export.
    int64_t ritz_clamped = 0;

    /// Reorthogonalization control.
    ///  true  = full (project out all previous Krylov vectors after each step).
    ///  false = none (vanilla Lanczos, per Persson's reference implementation).
    /// Lanczos-FA tolerates loss of orthogonality better than eigenvalue
    /// Lanczos (Paige-Greenbaum theory), so vanilla often works in practice.
    /// Full reorthogonalization is the safe default for a numerical library.
    bool reorth = true;

    // Non-owning views into the grow-only buffers below.
    // Dimension key: n = operator dimension, s = number of RHS vectors (columns of B),
    //                d = number of Lanczos steps.
    //
    // K:     (d+1) × n × s - Krylov basis blocks.
    //   Layout: K[step * n*s + col * n + row] = row-th entry of step-th basis vector for column col.
    //   Storing steps as contiguous n×s slices keeps each batch matvec contiguous,
    //   while the per-column stride (n*s) lets apply() use strided gemv for reconstruction.
    // alpha: s × d         - tridiagonal diagonals, alpha[j*d + i] = α_{i,j}.
    // beta:  s × (d-1)     - tridiagonal subdiagonals, beta[j*(d-1) + i] = β_{i+1,j}.
    //   lapack::stevd expects the diagonal and subdiagonal as separate arrays,
    //   so alpha and beta are stored separately rather than interleaved.
    // normb: s             - column norms of B before normalization.
    T* K = nullptr;
    T* alpha = nullptr;
    T* beta = nullptr;
    T* normb = nullptr;
    T* workspace = nullptr;

    bool timing = false;
    std::vector<long> times;   // populated after call() when timing==true
    // Slots: matvec, run_lanczos, apply_f, rest, total, reorth
    long _t_matvec_us = 0;     // accumulated in run_lanczos() when timing==true
    // FULL reorthogonalization is O(d^2 n s) against the recurrence's O(d n s),
    // and is the entire difference between this oracle and the basis-free
    // LanczosQFA (measured 926 vs 446 ms at n=3000, d=207). Time it explicitly
    // so that cost is a reported number rather than something inferred by
    // differencing two tiers.
    long _t_reorth_us = 0;

    LanczosFA()                            = default;
    LanczosFA(const LanczosFA&)            = delete;
    LanczosFA& operator=(const LanczosFA&) = delete;

private:
    util::GrowBuffer<T> K_storage, alpha_storage, beta_storage, normb_storage, workspace_storage;
    int64_t run_n = 0, run_s = 0, run_d = 0;

    static void normalize(int64_t n, T* x, T norm) {
        // The reciprocal of a positive subnormal can overflow.
        if (norm < std::numeric_limits<T>::min()) {
            for (int64_t i = 0; i < n; ++i) x[i] /= norm;
        } else {
            blas::scal(n, T(1) / norm, x, 1);
        }
    }

public:
    // ------------------------------------------------------------------
    /// Run the d-step scalar (per-column) Lanczos recurrence on B.
    /// Fills K, alpha, beta, normb from B (n×s column-major).
    /// Calls A exactly d times, each application to an n×s matrix.
    ///
    /// @param[in]  A    SymmetricLinearOperator - matvec oracle.
    /// @param[in]  B    n×s input matrix (column-major); not modified.
    /// @param[in]  n    Dimension of A.
    /// @param[in]  s    Number of right-hand sides (Hutchinson samples).
    /// @param[in]  d    Number of Lanczos steps.
    template <linops::SymmetricLinearOperator SLO>
    void run_lanczos(SLO& A, const T* B, int64_t n, int64_t s, int64_t d) {
        run_n = 0;  // Invalidate the previous basis before any operation can fail.
        if (n <= 0 || n != A.dim || d == std::numeric_limits<int64_t>::max())
            throw std::invalid_argument("Lanczos: invalid operator dimension or depth");
        using namespace std::chrono;
        steady_clock::time_point _mv_t0, _mv_t1;
        _t_matvec_us = 0;
        _t_reorth_us = 0;

        if (d < 1) throw std::invalid_argument("LanczosFA: depth d must be >= 1.");
        if (s < 1) throw std::invalid_argument("LanczosFA: column count s must be >= 1.");

        // [setup] Grow buffers if needed (not a pseudocode line).
        K = K_storage.ensure(util::checked_mul(d + 1, util::checked_mul(n, s)));
        alpha = alpha_storage.ensure(d * s);
        if (d > 1) beta = beta_storage.ensure((d - 1) * s);
        normb = normb_storage.ensure(s);

        // [line 1] for j: normb[j] ← ‖B[:,j]‖;  q_{1,j} ← B[:,j] / normb[j]
        //   (column-normalize B into K[:,:,0])
        T* K0 = K;
        lapack::lacpy(lapack::MatrixType::General, n, s, B, n, K0, n);
#pragma omp parallel for schedule(static)
        for (int64_t j = 0; j < s; ++j) {
            T nrm = blas::nrm2(n, K0 + j * n, 1);
            normb[j] = nrm;
            // Zero input column: skip normalization; normb[j]=0 so apply_f outputs zero.
            if (nrm > (T)0)
                normalize(n, K0 + j * n, nrm);
        }

        // [line 2] W ← A·Q₁  (1 batch matvec: K[:,:,1] = A * K[:,:,0])
        T* K1 = K + n * s;
        if (this->timing) _mv_t0 = steady_clock::now();
        A(Layout::ColMajor, s, (T)1.0, K0, n, (T)0.0, K1, n);
        if (this->timing) { _mv_t1 = steady_clock::now(); _t_matvec_us += duration_cast<microseconds>(_mv_t1 - _mv_t0).count(); }

        // [line 3] for j: α_{1,j} ← q_{1,j}·W[:,j] - s independent inner
        //   products, one tridiagonal diagonal entry per column.
#pragma omp parallel for schedule(static)
        for (int64_t j = 0; j < s; ++j)
            alpha[j * d + 0] = blas::dot(n, K1 + j * n, 1, K0 + j * n, 1);

        // [line 4] for i = 1..d−1 - main Lanczos loop (three-term recurrence).
        // At the start of iteration i:
        //   K[:,:,i]   = A*q_i - β_i*q_{i-1}  (partial three-term: line 5's β
        //                part was fused into line 8 of the previous iteration)
        //   K[:,:,i+1] is free workspace
        // This iteration runs lines 5-9 of the class-doc pseudocode.
        // All per-column loops below are independent across j and parallelized.
        for (int64_t i = 0; i < d - 1; ++i) {
            T* K_prev = K + i * n * s;           // K[:,:,i] = q_i (normalized)
            T* K_curr = K + (i + 1) * n * s;     // K[:,:,i+1] = partial (A*q_i - β_i*q_{i-1})
            T* K_new  = K + (i + 2) * n * s;     // K[:,:,i+2] = workspace for A*q_{i+1}

            // [line 5] r_j ← W[:,j] − α_{i,j}·q_{i,j} − β_{i,j}·q_{i−1,j}:
            // complete the three-term with K_curr -= α_i * K_prev (the β part
            // is already in K_curr, fused with the previous iteration's matvec).
            // Each column has a different scalar α_{i,j}, so GEMM would cost O(n·s²); axpy is optimal.
#pragma omp parallel for schedule(static)
            for (int64_t j = 0; j < s; ++j)
                blas::axpy(n, -alpha[j * d + i], K_prev + j * n, 1, K_curr + j * n, 1);

            // [line 6] if reorth: project r_j ⟂ span{q_{1,j} … q_{i,j}}
            // (full reorthogonalization: project K_curr[:,j] out of all q_0..q_i).
            // Outer loop over j is parallel (columns are independent); inner prev-loop is
            // sequential per column (each projection modifies K_curr[:,j] in place).
            int64_t reorth_steps = reorth ? (i + 1) : 0;
            std::chrono::steady_clock::time_point _r0;
            if (timing) _r0 = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(static)
            for (int64_t j = 0; j < s; ++j) {
                for (int64_t prev = 0; prev < reorth_steps; ++prev) {
                    T* K_p = K + prev * n * s;
                    T coeff = blas::dot(n, K_curr + j * n, 1, K_p + j * n, 1);
                    blas::axpy(n, -coeff, K_p + j * n, 1, K_curr + j * n, 1);
                }
            }
            if (timing) _t_reorth_us += std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - _r0).count();

            // [line 7] for j: β_{i+1,j} ← ‖r_j‖;  q_{i+1,j} ← r_j / β_{i+1,j}
            // A norm at or below eps·|α| means the Krylov basis has collapsed
            // for that column: a tiny-but-nonzero β is the normal floating-
            // point signature of an invariant subspace, and dividing through
            // would continue the recurrence on amplified roundoff. Store β
            // (the tridiagonal subdiagonal entry) and skip normalization;
            // stevd handles a (near-)zero subdiagonal correctly (the blocks
            // decouple into independent sub-problems).
#pragma omp parallel for schedule(static)
            for (int64_t j = 0; j < s; ++j) {
                T nrm = blas::nrm2(n, K_curr + j * n, 1);
                beta[j * (d - 1) + i] = nrm;
                if (nrm > std::numeric_limits<T>::epsilon() * std::abs(alpha[j * d + i]))
                    normalize(n, K_curr + j * n, nrm);
            }

            // [line 8] W ← A·Q_{i+1} (1 batch matvec), fused with the β part of
            // the next iteration's line 5: K_new = A*q_{i+1} - β_{i+1}*q_i.
            // Different β per column - same reasoning as line 5, axpy is optimal.
            if (this->timing) _mv_t0 = steady_clock::now();
            A(Layout::ColMajor, s, (T)1.0, K_curr, n, (T)0.0, K_new, n);
            if (this->timing) { _mv_t1 = steady_clock::now(); _t_matvec_us += duration_cast<microseconds>(_mv_t1 - _mv_t0).count(); }
#pragma omp parallel for schedule(static)
            for (int64_t j = 0; j < s; ++j)
                blas::axpy(n, -beta[j * (d - 1) + i], K_prev + j * n, 1, K_new + j * n, 1);

            // [line 9] for j: α_{i+1,j} ← q_{i+1,j}·W[:,j]
            // This dots against K_new, which already had β·q_i subtracted;
            // LanczosQFA dots against a clean A·q. Both are legitimate, so the
            // two oracles differ at roundoff even at identical depth.
#pragma omp parallel for schedule(static)
            for (int64_t j = 0; j < s; ++j)
                alpha[j * d + (i + 1)] = blas::dot(n, K_new + j * n, 1, K_curr + j * n, 1);
        }
        run_n = n;
        run_s = s;
        run_d = d;
    }

    // ------------------------------------------------------------------
    /// Evaluate f(A)B from precomputed Krylov data (K, alpha, beta, normb) -
    /// lines 10-12 of the class-doc pseudocode.
    /// Per column j: eigendecompose T_j = S_j diag(θ_j) S_j^T via lapack::stev, then:
    ///   out[:,j] = normb[j] * Q_j * S_j * diag(f(θ_j)) * S_j[0,:]^T
    /// where Q_j is the n×d Lanczos basis stored in K and S_j[0,:] is the first row
    /// of the eigenvector matrix (Chen 2022, eq. 2.3).
    /// Per-column stev calls are independent - parallelized with OpenMP.
    ///
    /// @tparam F    Callable as T(T) - lambda, function pointer, or functor.
    ///              std::invocable<T> (C++20) enforces this at the call site.
    /// @param[in]  f    Instance of F applied elementwise to tridiagonal eigenvalues θ.
    /// @param[in]  n    Dimension of A.
    /// @param[in]  s    Number of right-hand sides.
    /// @param[in]  d    Number of Lanczos steps (tridiagonal size).
    /// @param[out] out  n×s output matrix (column-major); overwritten.
    template <std::invocable<T> F>
    void apply_f(F f, int64_t n, int64_t s, int64_t d, T* out) {
        if (run_n == 0 || n != run_n || s != run_s || d != run_d)
            throw std::invalid_argument("LanczosFA::apply_f: no matching Lanczos basis");
        // Per-thread workspace: alpha_j(d) + beta_j(d-1) + Z_j(d*d) + c_j(d) + v_j(d) = d^2 + 4d - 1
        int64_t workspace_per_thread = util::checked_mul(d, d + 4) - 1;
        int nthreads = 1;
#ifdef _OPENMP
        nthreads = omp_get_max_threads();
#endif
        workspace = workspace_storage.ensure(util::checked_mul(nthreads, workspace_per_thread));

        // [line 10] for j = 1..s - s independent d×d eigenproblems, parallel.
        auto evaluate = [&](int64_t j) {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            T* base    = workspace + tid * workspace_per_thread;
            T* alpha_j = base;
            T* beta_j  = alpha_j + d;
            // At d == 1 this makes Z_j alias beta_j; that is safe only because
            // stevd never references its E array when N == 1.
            T* Z_j     = beta_j  + std::max(d - 1, (int64_t)0);
            T* c_j     = Z_j     + d * d;
            T* v_j     = c_j     + d;

            // Copy per-column tridiagonal entries into per-thread workspace.
            // stevd overwrites its alpha/beta arrays in-place (they become eigenvalues
            // and workspace), so we must work on copies - otherwise the member alpha/beta
            // would be destroyed and a second apply_f call (with a different f) would
            // produce garbage without re-running run_lanczos.
            // alpha[j*d .. j*d+d-1] and beta[j*(d-1) .. j*(d-1)+(d-2)] are flat 1D
            // vectors of length d and d-1, not 2D matrices - blas::copy is correct here;
            // lacpy is for 2D matrices with distinct leading dimensions.
            blas::copy(d, alpha + j * d, 1, alpha_j, 1);
            if (d > 1)
                blas::copy(d - 1, beta + j * (d - 1), 1, beta_j, 1);

            // [line 11] (S_j, Θ_j) ← eig( tridiag(α_{·,j}, β_{·,j}) ):
            // d×d tridiagonal eigendecomposition T_j = Z_j * diag(θ) * Z_j^T.
            // alpha_j → eigenvalues θ (ascending); Z_j → eigenvectors (column-major)
            // Nonzero info means stevd did not converge and alpha_j/Z_j hold
            // garbage; fail loudly rather than reconstruct from it.
            const int64_t info = lapack::stevd(lapack::Job::Vec, d, alpha_j, beta_j, Z_j, d);
            if (info != 0)
                throw std::runtime_error("LanczosFA: stevd failed at depth "
                    + std::to_string(d) + " (info = " + std::to_string(info) + ").");

            // [line 12, in three kernels] F[:,j] ← normb[j] · Q_j · S_j · diag(f(Θ_j)) · S_j[0,:]ᵀ
            //
            // (12a) c_j[i] = f(θ_i) * S_j[0, i]
            // In column-major Z_j (d×d): entry (row=0, col=i) = Z_j[i*d + 0]
            // θ clamped to ≥ 0 before f (A ⪰ 0 by assumption; a Ritz value of
            // −O(ε‖A‖) would NaN e.g. sqrt), matching LanczosQFA::quad_e1 and
            // BlockLanczosFA.
            for (int64_t i = 0; i < d; ++i) {
                if (alpha_j[i] < (T)0) {
#pragma omp atomic
                    this->ritz_clamped += 1;
                }
                c_j[i] = f(std::max(alpha_j[i], (T)0)) * Z_j[i * d + 0];
            }

            // (12b) v_j = Z_j * c_j  (d×d matrix times d-vector)
            blas::gemv(Layout::ColMajor, Op::NoTrans, d, d,
                       (T)1.0, Z_j, d, c_j, 1, (T)0.0, v_j, 1);

            // (12c) out[:,j] = normb[j] * Q_j * v_j
            // Q_j is n×d with column stride n*s (strided view into K buffer)
            blas::gemv(Layout::ColMajor, Op::NoTrans, n, d,
                       normb[j], K + j * n, n * s, v_j, 1, (T)0.0, out + j * n, 1);
        };
        // Exceptions must leave the OpenMP region on the calling thread.
        std::exception_ptr failure;
#pragma omp parallel for schedule(static)
        for (int64_t j = 0; j < s; ++j) {
            try {
                evaluate(j);
            } catch (...) {
#pragma omp critical(rl_fa_evaluation_failure)
                { if (!failure) failure = std::current_exception(); }
            }
        }
        if (failure) std::rethrow_exception(failure);
    }

    // ------------------------------------------------------------------
    /// Combined run + apply: compute f(A)B in one call.
    ///
    /// @param[in]  A    SymmetricLinearOperator.
    /// @param[in]  B    n×s input matrix (column-major).
    /// @param[in]  n    Dimension of A.
    /// @param[in]  s    Number of right-hand sides.
    /// @param[in]  f    Scalar function T→T.
    /// @param[in]  d    Lanczos steps.
    /// @param[out] out  n×s output, overwritten with f(A)B approximation.
    template <linops::SymmetricLinearOperator SLO, std::invocable<T> F>
    void call(SLO& A, const T* B, int64_t n, int64_t s, F f, int64_t d, T* out) {
        detail::lanczos_fa_timed_call<T>(*this, A, B, n, s, f, d, out);
    }
};


} // end namespace RandLAPACK
