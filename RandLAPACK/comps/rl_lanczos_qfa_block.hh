#pragma once

#include "rl_blaspp.hh"
#include "rl_lapackpp.hh"
#include "rl_linops.hh"
#include "rl_util.hh"
#include "rl_memory.hh"
#include "rl_lanczos_fa_block.hh"

#include <RandBLAS.hh>
#include <chrono>
#include <cstdint>
#include <concepts>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace RandLAPACK {


/// Adaptive stopping rule for BlockLanczosQFA (used only when `adaptive`).
enum class BlockQFAStop : int {
    Window = 0,  ///< legacy heuristic: relative change of tr(M_k) over a delay window
    Radau  = 1   ///< certified: block Gauss vs Gauss-Radau bracket on tr(M_k)
};

/// Which value BlockLanczosQFA returns when the Radau certificate is active.
enum class BlockQFAReturn : int {
    Gauss    = 0,  ///< the plain block Gauss value (matches the scalar oracle's default)
    Midpoint = 1   ///< (M_U + M_L)/2 - for operator-monotone f the two quadratures err on
                   ///< opposite sides, so the midpoint halves the one-sided Gauss bias for free
};

/// Denominator used by the certified Radau bracket test in `radau_bracket_check`
/// (app-blanczos.tex, Thm adaptive-stopping): |tr(M_U) − tr(M_L)| ≤ adaptive_rtol · scale.
enum class BlockQFAScale : int {
    MaxBoth   = 0,  ///< scale = max(|tr_U|, |tr_L|, tiny) - our deliberate conservative
                    ///< default: robust even outside the operator-monotone regime, where
                    ///< tr_L can exceed tr_U and a Gauss-only scale would understate it.
    GaussSide = 1   ///< scale = max(|tr_U|, tiny) - the theorem's stated form, ε·tr(L_t)
                    ///< on the Gauss side. Coincides with MaxBoth whenever tr_U ≥ tr_L,
                    ///< which holds throughout for PSD A and operator-monotone f ≥ 0
                    ///< (Golub–Meurant: Gauss upper-bounds Radau-at-0 in that regime).
};

/// d-step block Lanczos-QFA: the *quadrature form* Bᵀ f(A) B (s×s), NOT the
/// vector block f(A)B. By the Gauss-quadrature identity
///   gᵢᵀ · LanczosFA(A, f, gᵢ) = Lanczos-QFA(A, f, gᵢ),
/// the funNyström++ Phase-2 term tr(Ω₂ᵀ f(A) Ω₂) can be formed WITHOUT ever
/// materializing f(A)·Ω₂.
///
/// Cost vs BlockLanczosFA: identical recurrence (same d matvecs, same T_k) and
/// the same (d·s)-sized syevd of T_k, but the reconstruction replaces the
/// O(n·d·s²) mapback  out = Q_basis·f(T_k)·E₁·R₀  (BlockLanczosFA line 11d)
/// with an O(d·s³) small-matrix computation and NO n×s output. With B = Q₀·R₀
/// (the initial block QR) and the block basis orthonormal (Q₀ᵀ Q_p = δ_{0p} I),
///   Bᵀ f(A) B ≈ R₀ᵀ · [f(T_k)]_{1:s,1:s} · R₀,
/// the top-left s×s block of f(T_k) sandwiched by R₀.
///
/// Adaptive depth (optional, `adaptive = true`) with two stopping rules:
///
/// stop_rule = Radau (default) - CERTIFIED block Gauss/Gauss-Radau bracket.
///   At check depth t form the plain block Gauss value tr(M_U) from T_t, and
///   the Gauss-Radau value tr(M_L) from T̂_t: T_t with its bottom-right
///   diagonal block replaced by
///     Â_t = B_{t−1} · (T_{t−1}⁻¹ evaluated at its trailing s×s corner) · B_{t−1}ᵀ
///         = B_{t−1} · D_{t−1}⁻¹ · B_{t−1}ᵀ  =  A_t − D_t,
///   which pins s quadrature nodes at 0. Here D_i is the block-LDLᵀ pivot of
///   T_i, maintained by the O(s³)-per-step recurrence
///     D_1 = A_1,   D_i = A_i − B_{i−1} D_{i−1}⁻¹ B_{i−1}ᵀ,
///   the exact block analogue of the scalar pivot trick in LanczosQFA
///   (α̂_t = α_t − d_t): with T_{t−1} = L D Lᵀ and L unit-lower
///   block-bidiagonal, forward substitution on the trailing block-column of
///   the identity gives Eᵀ T_{t−1}⁻¹ E = D_{t−1}⁻¹ exactly - no (t·s)-sized
///   solve is ever formed. For the operator-monotone f this class targets,
///   Gauss and Radau-at-0 err on opposite sides (Golub–Meurant), so
///   the gap bounds the trace error in exact arithmetic. The stopping test
///   compares that gap with adaptive_rtol times the selected scale. For a
///   nonnegative bracket and rtol < 1, the relative error with respect to the
///   true trace is bounded by rtol / (1 - rtol) when the floor is inactive.
///   GaussSide scales by |tr_U| and MaxBoth by max(|tr_U|, |tr_L|), both
///   floored at the smallest normal number. A failed Cholesky means T is
///   not positive definite - indefinite A or breakdown - and disables the
///   certificate for the rest of the run: the recurrence runs to the cap and
///   the result is reported UNcertified rather than dividing by a bad pivot,
///   the same policy as the scalar class. The bracket is also evaluated once
///   AT the cap when the ladder skipped it, so a bracket that closes between
///   the last ladder check and the cap is still reported certified (the
///   scalar class historically missed this).
///
/// stop_rule = Window - legacy heuristic, kept selectable: stop at the first
///   check where |tr(M_k) − tr(M_{k−δ})| ≤ rtol · |tr(M_k)| over a delay
///   window δ. No certificate; certified stays false.
///
/// Check cadence: util::qfa_check_due (shared with the scalar oracle) - a
/// ~1.5× geometric ladder by default, fixed stride for check_every > 1. Each
/// check costs syevd work of size (t·s) and zero matvecs.
///
/// The recurrence is reused from a held BlockLanczosFA instance (single-sourced,
/// so the reorth switch and matvec accounting stay in one place); only T_blk and
/// the initial factor R₀ are read here. The Krylov basis K_big is built by the
/// recurrence but never read by the reconstruction, which is exactly the mapback
/// QFA avoids. (The recurrence still allocates and fills K_big; with reorth = 0
/// only three n×s blocks of it are mathematically needed - an accepted
/// memory-over-speed tradeoff of reusing the FA recurrence unchanged.)
///
/// @tparam T  Floating-point scalar type.
template <typename T>
class BlockLanczosQFA {
public:
    /// Reorthogonalization control (forwarded to the recurrence).
    ///  true = full block reorthogonalization; false = none.
    bool reorth = true;

    // ---- adaptive depth controls (used only when `adaptive`) --------------
    bool           adaptive      = false;                ///< choose depth online
    BlockQFAStop   stop_rule     = BlockQFAStop::Radau;  ///< certificate variant
    BlockQFAReturn return_mode   = BlockQFAReturn::Gauss;///< value returned on a certified stop
    BlockQFAScale  stop_scale    = BlockQFAScale::MaxBoth;///< Radau bracket denominator (see BlockQFAScale)
    T              adaptive_rtol = (T)1e-2;              ///< Radau: relative bracket width; Window: relative change
    int64_t        check_every   = 1;                    ///< 1 = geometric ladder; >1 = fixed stride

    // Window-rule knobs (stop_rule = Window only). First convergence test
    // fires after adaptive_delay+1 checks at or past adaptive_min; since
    // checks follow the check-cadence ladder (util::qfa_check_due), not
    // every depth, the corresponding d_used floor is generally deeper than
    // adaptive_min + adaptive_delay. delay=2 was chosen empirically
    // (2026-07-10) under dense per-step checking, before the ladder gate was
    // applied to this branch: across easy-to-moderate spectra it matched
    // delay=5's accuracy exactly while stopping ~3 steps sooner; not
    // reverified against the ladder-gated cadence. Named constants so
    // callers that reuse an instance across calls can RESTORE them rather
    // than relying on fresh construction.
    static constexpr int64_t default_adaptive_delay = 2;
    static constexpr int64_t default_adaptive_min   = 2;
    int64_t adaptive_delay  = default_adaptive_delay;  ///< δ: compare depth k against k − δ checks
    int64_t adaptive_min    = default_adaptive_min;    ///< do not test convergence before this depth

    // ---- outputs of the last call -----------------------------------------
    int64_t d_used    = 0;      ///< block steps actually used
    int64_t matvecs   = 0;      ///< A column-applications spent: s per block step = s·d_used
    bool    certified = false;  ///< Radau bracket closed within adaptive_rtol
    T       tr_U      = (T)0;   ///< final block Gauss trace (tr of the Gauss M)
    T       tr_L      = (T)0;   ///< final block Radau trace (== tr_U when no certificate ran)
    /// True only when a Gauss/Gauss-Radau pair was actually computed. When false, tr_U and
    /// tr_L are both the Gauss trace and their zero difference carries no information.
    bool    bracket_evaluated = false;
    // ---- Ritz clamp diagnostic (observability only; nothing branches on it) ----
    // This class targets A >= 0 and clamps negative Ritz values to zero before applying f,
    // because a value of -O(eps*||A||) would make sqrt or log NaN. The clamp is correct and
    // is unchanged; what was missing is any way to tell that it fired. A run with many
    // clamped values has lost orthogonality and its quadrature is being rescued rather than
    // converging, which is indistinguishable from a healthy run in everything we export.
    int64_t ritz_clamped = 0;


    /// Reused block recurrence + its buffers (K_big, R0_buf, T_blk, ...).
    BlockLanczosFA<T> fa;

    // Scratch (raw buffers, grown never shrunk - house workspace rule):
    //  workspace : compute_M's preserving path (eig_vals + W + T-copy).
    //  M_scratch : s×s Gauss-side M from certificate checks (never disturbs `out`).
    //  ML_scratch: s×s Radau-side M from certificate checks.
    //  D_buf     : s×s current block-LDLᵀ pivot D_t (lower triangle valid).
    //  Dchol_buf : s×s scratch - Cholesky factor of D_{t−1}, then reused.
    //  Bt_buf    : s×s scratch - B_{t−1}ᵀ, overwritten by L⁻¹B_{t−1}ᵀ (trsm).
    //  hist_buf  : Window rule's tr(M_k) history (one entry per check, ≤ d).
    T* workspace = nullptr;
    T* M_scratch = nullptr;
    T* ML_scratch = nullptr;
    T* D_buf = nullptr;
    T* Dchol_buf = nullptr;
    T* Bt_buf = nullptr;
    T* hist_buf = nullptr;

    // Profiling, matching the LanczosFA / BlockLanczosFA surface: set `timing`
    // and read `times` after call(). Six slots, microseconds:
    //   {matvec, run_lanczos, apply, rest, total, reorth}
    // where `apply` is all compute_M work (certificate checks + the final M),
    // `run_lanczos` is the recurrence net of certificate time, and `reorth`
    // is the recurrence's block-MGS time (propagated from the held
    // BlockLanczosFA - this oracle DOES pay reorthogonalization cost whenever
    // reorth = 1, unlike the basis-free scalar LanczosQFA).
    bool timing = false;
    std::vector<long> times;
    long _t_matvec_us = 0;
    // Profiling probe addition (2026-09-02, qfa_timing_probe): cert_us was
    // previously a call()-local variable folded into times[2] (apply_us)
    // together with the final compute_M reconstruction; these two members
    // expose it directly, plus a count of certificate evaluations actually
    // performed (each radau_bracket_check() call, ladder-triggered or the
    // at-cap re-check), for runtime-attribution profiling.
    long    _t_cert_us   = 0;
    int64_t cert_checks  = 0;

    BlockLanczosQFA()                                  = default;
    BlockLanczosQFA(const BlockLanczosQFA&)            = delete;
    BlockLanczosQFA& operator=(const BlockLanczosQFA&) = delete;

private:
    util::GrowBuffer<T> workspace_storage;
    util::GrowBuffer<T> M_scratch_storage;
    util::GrowBuffer<T> ML_scratch_storage;
    util::GrowBuffer<T> D_buf_storage;
    util::GrowBuffer<T> Dchol_buf_storage;
    util::GrowBuffer<T> Bt_buf_storage;
    util::GrowBuffer<T> hist_buf_storage;

public:

    // ------------------------------------------------------------------
    /// Compute M = Bᵀ f(A) B (s×s, col-major, ld = s) into `out`. B is n×s
    /// col-major. Calls A up to d times (on n×s blocks); with `adaptive` it may
    /// stop earlier (see d_used). For the funNyström++ correction only tr(M) is
    /// needed, but the full s×s matrix is returned for generality (note the
    /// Radau certificate brackets the TRACE only; off-diagonal entries carry no
    /// certificate).
    template <linops::SymmetricLinearOperator SLO, std::invocable<T> F>
    void call(SLO& A, const T* B, int64_t n, int64_t s, F f, int64_t d, T* out) {
        using namespace std::chrono;
        certified = false;
        bracket_evaluated = false;
        if (n <= 0 || n != A.dim || s <= 0 || s > n || d <= 0)
            throw std::invalid_argument("BlockLanczosQFA: expected 0 < s <= n == A.dim and d > 0");
        if (adaptive && (!std::isfinite(adaptive_rtol) || adaptive_rtol < T(0)))
            throw std::invalid_argument("BlockLanczosQFA: adaptive_rtol must be finite and nonnegative");
        if (adaptive && stop_rule == BlockQFAStop::Window && (adaptive_delay < 1 || adaptive_min < 1))
            throw std::invalid_argument("BlockLanczosQFA: window delay and minimum depth must be positive");
        if (check_every <= 0)
            throw std::invalid_argument("BlockLanczosQFA::call: check_every must be >= 1");
        fa.reorth = this->reorth;
        fa.timing = this->timing;

        steady_clock::time_point t_start, t_lanczos_end, t_end;
        long cert_us = 0;   // compute_M time spent inside the certificate
        int64_t n_cert_checks = 0;
        if (this->timing) t_start = steady_clock::now();

        this->tr_U = (T)0;
        this->tr_L = (T)0;

        bool have_M  = false;  // certificate fired: M_scratch holds M_U at d_used
        bool cert_ok = true;   // block pivot chain still positive definite
        if (this->adaptive && this->stop_rule == BlockQFAStop::Radau) {
            M_scratch = M_scratch_storage.ensure(util::checked_mul(s, s));
            ML_scratch = ML_scratch_storage.ensure(util::checked_mul(s, s));
            D_buf = D_buf_storage.ensure(util::checked_mul(s, s));
            Dchol_buf = Dchol_buf_storage.ensure(util::checked_mul(s, s));
            Bt_buf = Bt_buf_storage.ensure(util::checked_mul(s, s));
            const int64_t dmax = d;
            auto stop_after = [&](int64_t kdepth) -> bool {
                // Maintain the pivot D_kdepth FIRST (every step, cheap O(s³));
                // only then decide whether this depth is a check depth.
                if (cert_ok) cert_ok = update_pivot(kdepth, s, dmax);
                if (!cert_ok || kdepth < 2 || kdepth >= dmax) return false;
                if (!util::qfa_check_due(kdepth, this->check_every)) return false;
                steady_clock::time_point c0, c1;
                if (this->timing) c0 = steady_clock::now();
                bool closed = radau_bracket_check(f, s, kdepth, dmax);
                ++n_cert_checks;
                if (this->timing) { c1 = steady_clock::now(); cert_us += duration_cast<microseconds>(c1 - c0).count(); }
                return closed;
            };
            fa.run_lanczos(A, B, n, s, d, stop_after);
            this->d_used = fa.steps_run;
            have_M = (this->d_used < d);   // early stop ⇒ scratches hold the pair at d_used
            if (have_M) this->certified = true;

            if (!have_M) {
                // Ran to the cap. If the pivot chain survived, evaluate the
                // bracket once AT the cap - the ladder rarely lands exactly on
                // d, and a bracket that closed in the gap must still be
                // reported certified. Order matters: the Radau side needs
                // T_blk intact (preserving copy), the Gauss side can then
                // consume T_blk in place.
                if (cert_ok && this->d_used >= 2) {
                    steady_clock::time_point c0, c1;
                    if (this->timing) c0 = steady_clock::now();
                    this->certified = radau_bracket_check(f, s, this->d_used, d);
                    ++n_cert_checks;
                    if (this->timing) { c1 = steady_clock::now(); cert_us += duration_cast<microseconds>(c1 - c0).count(); }
                    have_M = true;   // scratches hold the at-cap pair
                }
            }
        } else if (this->adaptive) {   // stop_rule == Window (legacy heuristic)
            M_scratch = M_scratch_storage.ensure(util::checked_mul(s, s));
            hist_buf = hist_buf_storage.ensure(d);
            int64_t hist_n = 0;
            const int64_t dmax = d;
            auto stop_after = [&](int64_t kdepth) -> bool {
                if (kdepth < this->adaptive_min || kdepth >= dmax) return false;
                if (!util::qfa_check_due(kdepth, this->check_every)) return false;
                steady_clock::time_point c0, c1;
                if (this->timing) c0 = steady_clock::now();
                // preserve_T: the recurrence continues past this check.
                compute_M(f, s, kdepth, dmax, this->M_scratch, true);
                if (this->timing) { c1 = steady_clock::now(); cert_us += duration_cast<microseconds>(c1 - c0).count(); }
                T tr = (T)0;
                for (int64_t i = 0; i < s; ++i) tr += this->M_scratch[i + i * s];
                this->hist_buf[hist_n++] = tr;
                if (hist_n > this->adaptive_delay) {
                    T prev  = this->hist_buf[hist_n - 1 - this->adaptive_delay];
                    T scale = std::max(std::abs(tr), std::numeric_limits<T>::min());
                    if (std::abs(tr - prev) <= this->adaptive_rtol * scale) return true;
                }
                return false;
            };
            fa.run_lanczos(A, B, n, s, d, stop_after);
            this->d_used = fa.steps_run;
            have_M = (this->d_used < d);
        } else {
            fa.run_lanczos(A, B, n, s, d);
            this->d_used = d;
        }
        if (this->timing) t_lanczos_end = steady_clock::now();

        if (have_M && this->certified && this->return_mode == BlockQFAReturn::Midpoint) {
            // out = (M_U + M_L)/2, entrywise.
            for (int64_t e = 0; e < s * s; ++e)
                out[e] = std::midpoint(this->M_scratch[e], this->ML_scratch[e]);
        } else if (have_M) {
            lapack::lacpy(lapack::MatrixType::General, s, s, this->M_scratch, s, out, s);
        } else {
            // No live scratch copy (fixed depth, Window ran to the cap, or the
            // pivot chain died): final M from the leading d_used block.
            // preserve_T = false, since the recurrence is over and the next
            // run_lanczos re-initializes T_blk; syevd works in place on
            // fa.T_blk (no (d·s)² copy).
            compute_M(f, s, this->d_used, d, out, false);
        }
        // Final traces. When a certificate pair is live both were set inside
        // radau_bracket_check; otherwise report the Gauss trace on both sides.
        if (!(this->adaptive && this->stop_rule == BlockQFAStop::Radau && have_M)) {
            // No certificate pair ran, so there is no bracket: both sides are set to the Gauss
            // trace. tr_U == tr_L then means "never evaluated", which is indistinguishable by
            // value from a bracket that closed to zero width, the best possible outcome. The
            // flag below is the only thing that separates them; a reader of tr_U and tr_L alone
            // will mistake the first for the second. Observability only: nothing branches on it.
            T tr = (T)0;
            const T* src = have_M ? this->M_scratch : out;
            for (int64_t i = 0; i < s; ++i) tr += src[i + i * s];
            this->tr_U = tr;
            this->tr_L = tr;
            this->bracket_evaluated = false;
        } else {
            this->bracket_evaluated = true;
        }
        this->matvecs = s * this->d_used;

        this->_t_matvec_us = fa._t_matvec_us;
        this->_t_cert_us   = cert_us;
        this->cert_checks  = n_cert_checks;
        if (this->timing) {
            t_end = steady_clock::now();
            long total_us   = duration_cast<microseconds>(t_end         - t_start).count();
            long span_us    = duration_cast<microseconds>(t_lanczos_end - t_start).count();
            long final_us   = duration_cast<microseconds>(t_end         - t_lanczos_end).count();
            long lanczos_us = span_us - cert_us;      // recurrence net of certificate
            long apply_us   = cert_us + final_us;     // all compute_M work
            long rest_us    = total_us - lanczos_us - apply_us;
            this->times = {this->_t_matvec_us, lanczos_us, apply_us, rest_us, total_us,
                           fa._t_reorth_us};
        }
    }

    // ------------------------------------------------------------------
    /// M = R₀ᵀ · [f(T_{1:kdepth})]_{1:s,1:s} · R₀ (s×s) into `out`, from the
    /// leading kdepth*s block of fa.T_blk (whose leading dimension is dmax*s).
    ///
    /// preserve_T = true:  copy that block into a compact m×m buffer first, so
    ///   fa.T_blk stays intact and the recurrence can continue after an adaptive
    ///   certificate check (costs an extra m×m workspace + lacpy).
    /// preserve_T = false: syevd runs directly in fa.T_blk (eigenvectors
    ///   overwrite the block tridiagonal, exactly like BlockLanczosFA::apply_f)
    ///   - only valid once the recurrence is finished.
    template <std::invocable<T> F>
    void compute_M(F f, int64_t s, int64_t kdepth, int64_t dmax, T* out, bool preserve_T) {
        const int64_t m      = kdepth * s;   // active tridiagonal dimension
        const int64_t src_ld = dmax   * s;   // leading dim of fa.T_blk
        const int64_t v_ld   = preserve_T ? m : src_ld;
        workspace = workspace_storage.ensure(util::checked_mul(m, 1 + s + (preserve_T ? m : 0)));
        T* eig_vals = workspace;
        T* W        = eig_vals + m;   // s × m col-major (ld = s)
        T* V;                         // m × m (ld = v_ld): T block, then its eigenvectors
        if (preserve_T) {
            V = W + s * m;
            // General copy (not just the lower triangle): the strict upper of
            // the leading block of T_blk is zero from the recurrence's memset,
            // and copying it keeps V fully initialized - syevd only contracts
            // to read one triangle, and an uninitialized upper half trips
            // memory sanitizers for no saving.
            lapack::lacpy(lapack::MatrixType::General, m, m, fa.T_blk, src_ld, V, m);
        } else {
            V = fa.T_blk;
        }
        reduce_fT_to_M(f, s, m, V, v_ld, eig_vals, W, out);
    }

    /// Radau-side variant: same reduction, but from T̂ = T with the trailing
    /// diagonal block replaced by the saved correction B D⁻¹ Bᵀ (lower
    /// triangle valid). Always preserving - the Gauss
    /// side and/or the continuing recurrence still need T_blk.
    template <std::invocable<T> F>
    void compute_M_radau(F f, int64_t s, int64_t kdepth, int64_t dmax,
                         const T* corner, T* out) {
        const int64_t m      = kdepth * s;
        const int64_t src_ld = dmax   * s;
        workspace = workspace_storage.ensure(util::checked_mul(m, 1 + s + m));
        T* eig_vals = workspace;
        T* W        = eig_vals + m;
        T* V        = W + s * m;
        lapack::lacpy(lapack::MatrixType::General, m, m, fa.T_blk, src_ld, V, m);
        // Copy the correction directly. Reconstructing it as A_t - D_t
        // can lose every significant digit when D_t is close to A_t.
        const int64_t c0 = m - s;
        for (int64_t j = 0; j < s; ++j) {
            for (int64_t i = j; i < s; ++i) {
                const T v = corner[i + j * s];
                V[(c0 + i) + (c0 + j) * m] = v;
                V[(c0 + j) + (c0 + i) * m] = v;
            }
        }
        reduce_fT_to_M(f, s, m, V, m, eig_vals, W, out);
    }

private:
    // ------------------------------------------------------------------
    /// Given the m eigenvalues and P, the full m×m eigenvector buffer
    /// (ld = p_ld), read its first s rows in the GEMM below to form
    /// out = R₀ᵀ · [f(T)]_{1:s,1:s} · R₀ (s×s).
    template <std::invocable<T> F>
    void assemble_M_from_eig(F f, int64_t s, int64_t m, const T* P, int64_t p_ld,
                             const T* eig_vals, T* W, T* out) {
        // W[i,j] = f(λⱼ)·P[i,j] for i = 0..s-1. Ritz values are clamped to
        // ≥ 0 before f: A ⪰ 0 by assumption, and the Radau construction
        // pins nodes at 0 ± roundoff, so f must be finite at 0 (use the
        // shifted log(x+1), never a raw log).
        for (int64_t j = 0; j < m; ++j) {
            if (eig_vals[j] < (T)0) this->ritz_clamped += 1;
            T fev = f(std::max(eig_vals[j], (T)0));
            const T* P_col = P + j * p_ld;
            T*       W_col = W + j * s;
            for (int64_t i = 0; i < s; ++i)
                W_col[i] = fev * P_col[i];
        }
        // [f(T)]_{1:s,1:s} = P·Wᵀ.
        blas::gemm(Layout::ColMajor, Op::NoTrans, Op::Trans,
                   s, s, m, (T)1.0, P, p_ld, W, s, (T)0.0, out, s);
        // M = R₀ᵀ · out · R₀  (R₀ upper triangular s×s in fa.R0_buf, ld = s).
        blas::trmm(Layout::ColMajor, Side::Left,  Uplo::Upper, Op::Trans,   Diag::NonUnit,
                   s, s, (T)1.0, fa.R0_buf, s, out, s);
        blas::trmm(Layout::ColMajor, Side::Right, Uplo::Upper, Op::NoTrans, Diag::NonUnit,
                   s, s, (T)1.0, fa.R0_buf, s, out, s);
    }

    /// Shared tail of the two compute_M variants: dense lapack::syevd on
    /// the full m×m V (ld = v_ld; destroyed in place - eigenvectors overwrite it), then
    /// assemble from its first s rows directly (p_ld = v_ld, no extra copy).
    template <std::invocable<T> F>
    void reduce_fT_to_M(F f, int64_t s, int64_t m, T* V, int64_t v_ld,
                        T* eig_vals, T* W, T* out) {
        if (lapack::syevd(lapack::Job::Vec, blas::Uplo::Lower, m, V, v_ld, eig_vals) != 0)
            throw std::runtime_error("BlockLanczosQFA: syevd failed");
        assemble_M_from_eig(f, s, m, V, v_ld, eig_vals, W, out);
    }

    /// Advance the block-LDLᵀ pivot to depth `kdepth`:
    ///   kdepth == 1: D ← A_1;   kdepth ≥ 2: D ← A_t − B_{t−1} D⁻¹ B_{t−1}ᵀ.
    /// D_buf holds the lower triangle of D_t. Factor it at this step, before
    /// allowing even an at-cap certificate. Returns false if T is not PD (indefinite A or
    /// breakdown), which permanently disables the certificate for this run.
    bool update_pivot(int64_t kdepth, int64_t s, int64_t dmax) {
        const int64_t m = dmax * s;
        // Block positions (math 1-based, code 0-based): A_t's tile starts at
        // (t−1)s; math B_{t−1} was written by loop step t−2 at tile
        // (row (t−1)s, col (t−2)s), upper triangular with zero strict lower.
        const T* A_t = fa.T_blk + ((kdepth - 1) * s) * m + ((kdepth - 1) * s);
        lapack::lacpy(lapack::MatrixType::General, s, s, A_t, m, D_buf, s);
        if (kdepth > 1) {
            const T* B_tm1 = A_t - s * m;
            for (int64_t j = 0; j < s; ++j)
                for (int64_t i = 0; i < s; ++i)
                    Bt_buf[i + j * s] = B_tm1[j + i * m];
            // Dchol_buf still holds the previous pivot's Cholesky factor.
            blas::trsm(Layout::ColMajor, Side::Left, Uplo::Lower, Op::NoTrans, Diag::NonUnit,
                       s, s, T(1), Dchol_buf, s, Bt_buf, s);
            // Reuse the spent factor for YᵀY, then save that corner in Bt_buf.
            blas::syrk(Layout::ColMajor, Uplo::Lower, Op::Trans,
                       s, s, T(1), Bt_buf, s, T(0), Dchol_buf, s);
            for (int64_t j = 0; j < s; ++j) {
                for (int64_t i = j; i < s; ++i) {
                    Bt_buf[i + j * s] = Dchol_buf[i + j * s];
                    D_buf[i + j * s] -= Bt_buf[i + j * s];
                }
            }
        }
        lapack::lacpy(lapack::MatrixType::Lower, s, s, D_buf, s, Dchol_buf, s);
        return lapack::potrf(Uplo::Lower, s, Dchol_buf, s) == 0;
    }

    /// Evaluate the Gauss/Radau pair at depth `kdepth` into M_scratch /
    /// ML_scratch, set tr_U / tr_L, and return whether the bracket closed
    /// within adaptive_rtol. Both computations preserve fa.T_blk.
    template <std::invocable<T> F>
    bool radau_bracket_check(F f, int64_t s, int64_t kdepth, int64_t dmax) {
        compute_M(f, s, kdepth, dmax, M_scratch, true);
        compute_M_radau(f, s, kdepth, dmax, Bt_buf, ML_scratch);
        T trU = (T)0, trL = (T)0;
        for (int64_t i = 0; i < s; ++i) {
            trU += M_scratch [i + i * s];
            trL += ML_scratch[i + i * s];
        }
        this->tr_U = trU;
        this->tr_L = trL;
        const T scale = (this->stop_scale == BlockQFAScale::GaussSide)
            ? std::max(std::abs(trU), std::numeric_limits<T>::min())
            : std::max({std::abs(trU), std::abs(trL), std::numeric_limits<T>::min()});
        return std::isfinite(trU) && std::isfinite(trL)
            && std::abs(trU - trL) <= this->adaptive_rtol * scale;
    }
};


} // end namespace RandLAPACK
