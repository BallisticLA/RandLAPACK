/*
ABRIK per-triplet accuracy analysis: ABRIK's singular triplets against GESDD's.

Runs ABRIK once per run at one (b_sz, num_matmuls) and GESDD once (deterministic, reused
across runs), then writes one row per triplet i = 1..k. Each row carries, for ABRIK's
triplet (_abrik) and for GESDD's own triplet (_gesdd):

  res_err   sqrt(||A v_i - s_i u_i||^2 + ||A' u_i - s_i v_i||^2) / s_i: the two-sided
            residual normalized per triplet, the computable estimate ABRIK's adaptive mode
            certifies against. It can be driven to machine precision and its level reads
            as a number of correct digits.
  res_sw    sqrt(||A v_i - s_i u_i||^2 + ||A' u_i - s_i v_i||^2): the two-sided absolute
            residual of Tropp and Webber (arXiv:2306.12418, eq. 6.1). It scales with s_i,
            so its level cannot be read as digits of accuracy.
  res_1s    ||A v_i - s_i u_i|| / s_i: the one-sided normalized residual of Tomas,
            Quintana-Orti and Anzt (doi:10.1177/10943420231179699, Section 4.1.1). ABRIK
            forms one side of each triplet from the other: u_i from A v_i after an even
            number of iterations, v_i from A' u_i after an odd number. That side's residual
            is accurate by construction, so a one-sided metric that tests it can read
            machine precision on a triplet whose other vector is wrong. res_1s tests the
            left equation, the constructed side for the even budgets the campaigns use.

and against GESDD's triplet:

  sval_diff |s_abrik_i - s_gesdd_i| / s_gesdd_i, the relative error of each singular value.
  svec_diff sqrt((sin^2 angle(u_gesdd_i, u_abrik_i) + sin^2 angle(v_gesdd_i, v_abrik_i)) / 2).
            The sine of the angle between two unit vectors is |R(2,2)| of the Householder
            QR factorization of [x1, x2], exact to O(eps); sqrt(1 - (x1'x2)^2) floors at
            sqrt(eps) by cancellation once the vectors nearly coincide.
  s_abrik   s_abrik_i and s_gesdd_i themselves, so any other singular-value metric can be
  s_gesdd   formed from the CSV without a rerun.
  sval_pyth sqrt(|s_gesdd_i^2 - s_abrik_i^2|) / s_gesdd_i, formed without squaring as
            sqrt(sval_diff (1 + s_abrik_i / s_gesdd_i)). This is the singular-value error on
            the scale of the residual: sval_diff is quadratic in res_err, sval_pyth is linear
            in it. At rounding level it is the square root of a relative error, so its floor
            is about sqrt(2 eps s_1 / s_i): sqrt(2 eps) for the leading triplets.
  rq_diff   1 - rho_i / s_gesdd_i, signed, with GESDD's whole triplet treated as an exact
            triplet of A; rho_i = u_i' A v_i of ABRIK's vectors scaled to unit length. With
            v_i = c_v v_gesdd_i + s_v w and u_i = c_u u_gesdd_i + s_u z (w, z unit, w orthogonal
            to v_gesdd_i and z to u_gesdd_i, s_u, s_v >= 0), an exact triplet gives
            u_gesdd_i' A w = 0 = z' A v_gesdd_i, so
              rq_diff = (1 - c_u c_v) - s_u s_v (z' A w) / s_gesdd_i,
            with 1 - c_u c_v = s_v^2 / (1 + |c_v|) + |c_v| s_u^2 / (1 + |c_u|) when c_u c_v > 0.
            Near convergence both terms are small, so there is no difference of two O(1)
            numbers; forming (s_gesdd_i - u_i' A v_i) / s_gesdd_i directly would restore the
            sqrt(eps) floor of sval_pyth. c, s and s w come from the QR that svec_diff uses;
            z' A w is one matvec. The two terms are still subtracted, so rounding leaves
            rq_diff an absolute error of at most about eps (res_err_abrik + (s_1 / s_i)
            svec_diff^2). That is harmless when the vectors have converged. It matters when
            ABRIK's vectors are rotated among GESDD's vectors for a cluster of singular
            values near s_gesdd_i: then svec_diff is O(1) however accurate rho_i is, the two
            terms nearly cancel, and rq_diff carries an absolute error of about eps s_1 / s_i.
  sval_rq   sqrt(|rq_diff (2 - rq_diff)|) = sqrt(|s_gesdd_i^2 - rho_i^2|) / s_gesdd_i: sval_pyth
            with rho_i from this identity in place of s_abrik_i. Its floor is of order
            res_err_gesdd, below svec_diff's, not sqrt(eps), plus about sqrt(eps s_1 / s_i)
            svec_diff from the rounding of rq_diff: the sqrt(eps) floor returns only for a
            triplet in a cluster whose vectors GESDD and ABRIK resolve differently. It
            measures the Rayleigh quotient of the computed vectors, not s_abrik_i itself;
            rq_gap is the difference. rq_diff near 2 flags ABRIK vectors aligned with
            (u_gesdd_i, -v_gesdd_i), rho_i near -s_gesdd_i, which sval_rq hides.
  rq_gap    |u_i' A v_i / (||u_i|| ||v_i||) - s_abrik_i| / s_abrik_i, the Rayleigh quotient
            formed directly. s_abrik_i equals it in exact arithmetic, up to the parts BK's rank
            test drops, so when the rank test rejected no column (no block narrowed or refilled)
            this reads rounding, of order eps s_1 / s_i.

The GESDD residual columns do not depend on the run; they are a baseline for the metrics
themselves: for a backward-stable SVD, res_err_gesdd and res_1s_gesdd are of order
eps * s_1 / s_i and res_sw_gesdd of order eps * s_1.

Usage:
  ABRIK_accuracy_analysis <precision> <output_dir> <input_matrix_path> <m> <n> <b_sz>
                          <num_matmuls> <num_runs>

  precision   = double | float
  input_matrix_path = .bin, whitespace-delimited text, or a dense-array .mtx; sparse
                input is rejected because GESDD needs the dense matrix
  m, n        = expected dimensions, each at least 2, checked against the file
  b_sz        = Krylov block size
  num_matmuls = Krylov iteration budget (max_krylov_iters). The matvec count in the header
                is b_sz * num_matmuls, the initial block A*Omega not counted.
  num_runs    = independent ABRIK runs, RNG seeds 0..num_runs-1

ABRIK returns at most ceil(num_matmuls / 2) * b_sz triplets per run, fewer when BK stops
early or its rank criterion narrows a block.

Output CSV: '#' metadata lines, the column header
  run, i, res_err_abrik, res_err_gesdd, sval_diff, svec_diff, res_sw_abrik, res_sw_gesdd,
  res_1s_abrik, res_1s_gesdd, s_abrik, s_gesdd, sval_pyth, rq_diff, sval_rq, rq_gap
then one row per (run, triplet). The GESDD time and each run's ABRIK time and triplet
count are '#' lines after the column header.

Peak memory is about 3 m n + n^2 numbers (A, GESDD's working copy, U, and V^T then V),
about 3.2 GB in double at m = n = 10000, plus at least as much again for GESDD's workspace,
plus ABRIK's outputs.
*/

#include "RandLAPACK.hh"
#include "rl_blaspp.hh"
#include "rl_lapackpp.hh"
#include "ext_matrix_io.hh"
#include "rl_bench_utils.hh"

#include <RandBLAS.hh>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <algorithm>
#include <climits>
#include <fstream>
#include <iomanip>
#include <string>

using std::chrono::steady_clock;
using std::chrono::duration_cast;
using std::chrono::microseconds;

static const char* kUsage =
    "<precision> <output_dir> <input_matrix_path> <m> <n> <b_sz> <num_matmuls> <num_runs>";

// The three residuals of one triplet (u, v, s): returns res_err, writes res_sw and res_1s,
// and u' A v into *uAv when uAv is not null. scratch_m and scratch_n are work buffers of
// length m and n.
template <typename T>
static T per_triplet_residuals(const T* A, int64_t m, int64_t n, const T* u, const T* v, T s,
                               T* scratch_m, T* scratch_n, T& res_sw, T& res_1s,
                               T* uAv = nullptr) {
    // scratch_m = A v - s u
    blas::gemv(Layout::ColMajor, Op::NoTrans, m, n, (T) 1, A, m, v, 1, (T) 0, scratch_m, 1);
    if (uAv) *uAv = blas::dot(m, u, 1, scratch_m, 1);
    blas::axpy(m, -s, u, 1, scratch_m, 1);
    T nrm_left = blas::nrm2(m, scratch_m, 1);
    // scratch_n = A' u - s v
    blas::gemv(Layout::ColMajor, Op::Trans, m, n, (T) 1, A, m, u, 1, (T) 0, scratch_n, 1);
    blas::axpy(n, -s, v, 1, scratch_n, 1);
    T nrm_right = blas::nrm2(n, scratch_n, 1);

    res_sw = std::hypot(nrm_left, nrm_right);
    res_1s = nrm_left / s;
    return res_sw / s;
}

// Householder QR of [x, xh], x a unit reference: xh / ||xh|| = c x + s w, w unit and orthogonal
// to x, s >= 0. Writes c, s and the orthogonal part s w (into perp, len entries); returns
// |R(2,2)|, the sine for a unit xh. Requires len >= 2: a vector of length one has no
// orthogonal part and the factorization no R(2,2). work_buf holds 2*len entries, tau_buf
// two; both are overwritten.
template <typename T>
static T split_via_qr(const T* x, const T* xh, int64_t len, T* work_buf, T* tau_buf,
                      T& c, T& s, T* perp) {
    blas::copy(len, x,  1, &work_buf[0],   1);
    blas::copy(len, xh, 1, &work_buf[len], 1);
    lapack::geqrf(len, 2, work_buf, len, tau_buf);
    // x = R(1,1) q1 and xh = R(1,2) q1 + R(2,2) q2.
    T r11 = work_buf[0];
    T r12 = work_buf[len];
    T r22 = work_buf[len + 1];
    T nrm = std::hypot(r12, r22);
    c = (r11 < 0 ? -r12 : r12) / nrm;
    s = std::abs(r22) / nrm;
    lapack::orgqr(len, 2, 2, work_buf, len, tau_buf);
    blas::copy(len, &work_buf[len], 1, perp, 1);
    blas::scal(len, r22 / nrm, perp, 1);
    return std::abs(r22);
}

template <typename T>
static int run_analysis(int argc, char* argv[]) {
    if (argc < 9) return RandLAPACK::bench::usage_error(argv[0], kUsage);

    std::string output_dir = argv[2];
    std::string input_path = argv[3];
    int64_t m_expected     = std::stoll(argv[4]);
    int64_t n_expected     = std::stoll(argv[5]);
    int64_t b_sz           = std::stoll(argv[6]);
    int64_t num_matmuls    = std::stoll(argv[7]);
    int     num_runs       = std::stoi(argv[8]);
    if (num_runs < 1 || b_sz < 1 || num_matmuls < 1 || num_matmuls > INT_MAX) {
        std::cerr << "Error: need num_runs >= 1, b_sz >= 1 and 1 <= num_matmuls <= " << INT_MAX << "\n";
        return 2;
    }
    // split_via_qr needs vectors of length at least two on both sides.
    if (m_expected < 2 || n_expected < 2) {
        std::cerr << "Error: need m >= 2 and n >= 2\n";
        return 2;
    }
    T tol = std::pow(std::numeric_limits<T>::epsilon(), (T) 0.85);

    auto mat = BenchIO::load_matrix<T>(input_path);
    if (mat.is_sparse) {
        std::cerr << "Error: ABRIK_accuracy_analysis needs dense input; '" << input_path
                  << "' is sparse\n";
        return 2;
    }
    int64_t m = mat.m;
    int64_t n = mat.n;
    if (m_expected != m || n_expected != n) {
        std::cerr << "Error: expected " << m_expected << " x " << n_expected << " but the file is "
                  << m << " x " << n << "\n";
        return 2;
    }
    T* A = mat.data();   // owned by mat
    printf("Matrix loaded: %ld x %ld\n", (long) m, (long) n);

    // Open and head the output before the expensive GESDD, so a bad path fails fast and
    // a kill during GESDD leaves a readable file.
    std::ofstream file;
    std::string path = RandLAPACK::bench::open_csv(output_dir, "ABRIK_accuracy_analysis", file);
    if (!file) return 1;
    file << std::setprecision(15);
    file << "# ABRIK per-triplet accuracy analysis\n"
         << "# RANDLAPACK_GIT_COMMIT=" << RandLAPACK::bench::build_commit() << "\n"
         << "# Precision: " << argv[1] << "\n"
         << "# Input matrix: " << input_path << "\n"
         << "# Input size: " << m << " x " << n << "\n"
         << "# b_sz: " << b_sz << "\n"
         << "# num_matmuls: " << num_matmuls << "\n"
         << "# Total matvecs per run: " << b_sz * num_matmuls << " (initial block A*Omega not counted)\n"
         << "# Num runs: " << num_runs << " (distinct RNG seeds 0..num_runs-1)\n"
         << "# res_err = sqrt(||Av-su||^2 + ||A'u-sv||^2) / s (two-sided, normalized per triplet)\n"
         << "# res_sw = sqrt(||Av-su||^2 + ||A'u-sv||^2) (two-sided absolute, Tropp and Webber eq. 6.1)\n"
         << "# res_1s = ||Av-su|| / s (one-sided normalized, Tomas, Quintana-Orti and Anzt Sec. 4.1.1)\n"
         << "# sval_diff = |s_abrik - s_gesdd| / s_gesdd; svec_diff = sqrt((sin^2 u-angle + sin^2 v-angle) / 2), sines via Householder QR\n"
         << "# sval_pyth = sqrt(|s_gesdd^2 - s_abrik^2|) / s_gesdd (singular-value error on the residual's scale; floor about sqrt(2 eps s_1 / s_i))\n"
         << "# rq_diff = 1 - rho / s_gesdd (signed), rho = u'Av of the unit-scaled ABRIK vectors, with the GESDD triplet (u, v, s_gesdd) taken as exact, formed from small terms of the svec_diff QR\n"
         << "# sval_rq = sqrt(|rq_diff (2 - rq_diff)|) (sval_pyth with rho for s_abrik; floor about sqrt(eps s_1 / s_i) * svec_diff, so below sval_pyth's unless the vectors are rotated within a cluster); rq_gap = |u'Av / (||u|| ||v||) - s_abrik| / s_abrik\n"
         << "run, i, res_err_abrik, res_err_gesdd, sval_diff, svec_diff, "
            "res_sw_abrik, res_sw_gesdd, res_1s_abrik, res_1s_gesdd, s_abrik, s_gesdd, sval_pyth, "
            "rq_diff, sval_rq, rq_gap\n";
    file.flush();

    // GESDD once, on a copy since it destroys its input. Economy shapes: U_g is m x r,
    // S_g has r entries and VT_g is r x n, r = min(m, n).
    printf("Running GESDD (once; deterministic)...\n");
    int64_t r = std::min(m, n);
    T* U_g  = new T[m * r];
    T* S_g  = new T[r];
    T* VT_g = new T[r * n];
    T* A_copy = new T[m * n];
    lapack::lacpy(MatrixType::General, m, n, A, m, A_copy, m);

    auto t0 = steady_clock::now();
    int64_t info = lapack::gesdd(Job::SomeVec, m, n, A_copy, m, S_g, U_g, m, VT_g, r);
    int64_t dur_gesdd = duration_cast<microseconds>(steady_clock::now() - t0).count();
    delete[] A_copy;
    if (info != 0) {
        std::cerr << "Error: GESDD failed with info " << info << "\n";
        delete[] U_g; delete[] S_g; delete[] VT_g;
        return 1;
    }
    printf("GESDD: %.2f s\n", dur_gesdd / 1e6);
    file << "# GESDD time (us): " << dur_gesdd << " (run once, reused across runs)\n";
    file.flush();

    // GESDD returns V^T (column-major, right singular vectors as rows); the metrics want V
    // with one vector per column.
    T* V_g = new T[n * r];
    RandLAPACK::util::transposition(r, n, VT_g, r, V_g, n, 0);
    delete[] VT_g;

    // Work buffers reused across runs.
    T* scratch_m = new T[m];
    T* scratch_n = new T[n];
    T* qr_buf_u  = new T[2 * m];
    T* qr_buf_v  = new T[2 * n];
    T* perp_u    = new T[m];
    T* perp_v    = new T[n];
    T  tau_u[2], tau_v[2];

    for (int run = 0; run < num_runs; ++run) {
        printf("\n########## Run %d/%d ##########\n", run + 1, num_runs);
        auto state_run = RandBLAS::RNGState<r123::Philox4x32>(static_cast<uint32_t>(run));

        printf("Running ABRIK (b_sz=%ld, num_matmuls=%ld)...\n", (long) b_sz, (long) num_matmuls);
        RandLAPACK::ABRIK<T, r123::Philox4x32> abrik(false, false, tol);
        abrik.max_krylov_iters = (int) num_matmuls;
        T* U_a = nullptr;
        T* V_a = nullptr;
        T* S_a = nullptr;

        auto t0a = steady_clock::now();
        int status = abrik.call(m, n, A, m, b_sz, U_a, V_a, S_a, state_run);
        int64_t dur_abrik = duration_cast<microseconds>(steady_clock::now() - t0a).count();
        // ABRIK never returns more than min(m, n) triplets; the clamp only guards the
        // reference arrays.
        int64_t k_a = (status == 0) ? std::min(abrik.singular_triplets_found, r) : 0;
        printf("ABRIK: %ld singular triplets, %.2f s\n", (long) k_a, dur_abrik / 1e6);
        if (status != 0)
            fprintf(stderr, "ABRIK failed with status %d in run %d; no rows written\n", status, run);

        // Per-run metadata as a comment line, which the readers skip.
        file << "# Run " << run << " ABRIK time (us): " << dur_abrik
             << ", triplets: " << k_a << ", status: " << status << "\n";

        for (int64_t i = 0; i < k_a; ++i) {
            const T* u_a = &U_a[m * i];
            const T* v_a = &V_a[n * i];
            const T* u_g = &U_g[m * i];
            const T* v_g = &V_g[n * i];

            T sw_abrik, os_abrik, sw_gesdd, os_gesdd, uAv_abrik;
            T res_abrik = per_triplet_residuals(A, m, n, u_a, v_a, S_a[i], scratch_m, scratch_n, sw_abrik, os_abrik, &uAv_abrik);
            T res_gesdd = per_triplet_residuals(A, m, n, u_g, v_g, S_g[i], scratch_m, scratch_n, sw_gesdd, os_gesdd);
            T sval_diff = std::abs(S_a[i] - S_g[i]) / S_g[i];
            T sval_pyth = std::sqrt(sval_diff * (1 + S_a[i] / S_g[i]));
            T c_u, s_u, c_v, s_v;
            T sin_u = split_via_qr(u_g, u_a, m, qr_buf_u, tau_u, c_u, s_u, perp_u);
            T sin_v = split_via_qr(v_g, v_a, n, qr_buf_v, tau_v, c_v, s_v, perp_v);
            T svec_diff = std::sqrt((sin_u * sin_u + sin_v * sin_v) / 2);

            // rho = s_gesdd c_u c_v + (s_u z)' A (s_v w); see rq_diff in the header comment.
            blas::gemv(Layout::ColMajor, Op::NoTrans, m, n, (T) 1, A, m, perp_v, 1, (T) 0, scratch_m, 1);
            T cross = blas::dot(m, perp_u, 1, scratch_m, 1);
            T cc = c_u * c_v;
            T one_minus_cc = (cc <= 0) ? 1 - cc
                : s_v * s_v / (1 + std::abs(c_v)) + std::abs(c_v) * (s_u * s_u / (1 + std::abs(c_u)));
            T rq_diff = one_minus_cc - cross / S_g[i];
            T sval_rq = std::sqrt(std::abs(rq_diff * (2 - rq_diff)));
            T rho     = uAv_abrik / (blas::nrm2(m, u_a, 1) * blas::nrm2(n, v_a, 1));
            T rq_gap  = std::abs(rho - S_a[i]) / S_a[i];

            file << run << ", " << (i + 1) << ", "
                 << res_abrik << ", " << res_gesdd << ", "
                 << sval_diff << ", " << svec_diff << ", "
                 << sw_abrik << ", " << sw_gesdd << ", "
                 << os_abrik << ", " << os_gesdd << ", "
                 << std::setprecision(std::numeric_limits<T>::max_digits10) << S_a[i] << ", " << S_g[i] << ", "
                 << std::setprecision(15) << sval_pyth << ", "
                 << rq_diff << ", " << sval_rq << ", " << rq_gap << "\n";
            file.flush();
            if ((i + 1) % 50 == 0)
                printf("  Processed triplet %ld / %ld\n", (long) (i + 1), (long) k_a);
        }

        delete[] U_a;
        delete[] V_a;
        delete[] S_a;
    }

    file.close();
    if (file.fail())
        std::cerr << "Error: writing " << path << " failed\n";
    else
        printf("Results written to: %s\n", path.c_str());

    delete[] U_g;
    delete[] S_g;
    delete[] V_g;
    delete[] scratch_m;
    delete[] scratch_n;
    delete[] qr_buf_u;
    delete[] qr_buf_v;
    delete[] perp_u;
    delete[] perp_v;
    return file.fail() ? 1 : 0;
}

int main(int argc, char* argv[]) {
    return RandLAPACK::bench::precision_main(argc, argv, kUsage, run_analysis<double>, run_analysis<float>);
}
