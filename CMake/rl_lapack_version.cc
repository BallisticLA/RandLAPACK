// Configure-time probe, compiled and run by CMake/rl_lapack_version.cmake.
// It prints the version that the LAPACK library linked through LAPACK++
// reports from ilaver.
//
// The probe calls ilaver through LAPACK++'s own declaration (lapack/fortran.h)
// on purpose: that declaration carries the integer width (lapack_int, LP64 or
// ILP64), the Fortran name mangling and any symbol suffix, and, on macOS, the
// binding to Apple's new LAPACK interface, exactly as LAPACK++ and RandLAPACK
// see them. A hand-written prototype could silently bind a different symbol.

#define LAPACK_COMPLEX_CPP 1
#include <lapack/fortran.h>

#include <cstdio>

#ifdef RL_PROBE_OPENBLAS_CONFIG
// Built only when CMake also needs the OpenBLAS release (see
// rl_lapack_version.cmake). OpenBLAS built with a symbol suffix (for
// example 64_) suffixes its own functions too.
#ifdef BLAS_FORTRAN_SUFFIX
    #define RL_CONCAT_(a, b) a##b
    #define RL_CONCAT(a, b) RL_CONCAT_(a, b)
    #define openblas_get_config RL_CONCAT(openblas_get_config, BLAS_FORTRAN_SUFFIX)
#endif
extern "C" char* openblas_get_config(void);
#endif

int main() {
    lapack_int major = 0;
    lapack_int minor = 0;
    lapack_int patch = 0;
    LAPACK_ilaver(&major, &minor, &patch);
    std::printf("RL_LAPACK_VERSION=%lld.%lld.%lld\n",
                (long long) major, (long long) minor, (long long) patch);
#ifdef RL_PROBE_OPENBLAS_CONFIG
    std::printf("RL_OPENBLAS_CONFIG=%s\n", openblas_get_config());
#endif
    return 0;
}
