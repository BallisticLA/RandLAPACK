#!/usr/bin/env bash
# Shared by cuda-compile and gpu-tests. Run from the repository root in
# the CUDA devel image or the Spark's Agentbox environment (docs/CI.md).
#
#   cuda-ci.sh deps <cuda-archs> <prefix>
#       Build BLAS++ and LAPACK++ with CUDA at the commits in
#       installers/dependency-pins.env, and install them and Random123 under
#       <prefix>. Does nothing if <prefix>/.complete exists: an earlier run
#       finished that prefix.
#   cuda-ci.sh cached-deps <cuda-archs> <cache-root> <link>
#       Point the symbolic link <link> at dependencies for these pins, this
#       CUDA version and these architectures: an entry of <cache-root> if one
#       is complete, else one built now. The new entry goes into <cache-root>
#       if it is writable, which also drops all but the two newest other
#       entries; otherwise it is built outside the cache.
#   cuda-ci.sh build <cuda-archs> <deps-prefix> <build-root> [benchmarks]
#       Configure RandLAPACK with CUDA in <build-root> and build the GPU test
#       executables. With "benchmarks", also install RandLAPACK and build the
#       GPU benchmarks against the installed package.
#   cuda-ci.sh test <build-root>
#       Run the tests labelled gpu, then the ones labelled exclusive.
set -euo pipefail
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}"

die() { printf '::error::%s\n' "$*" >&2; exit 1; }

PINS_SCRIPT=.github/scripts/dependency-pins.sh
PINS_FILE=installers/dependency-pins.env

# Bump to rebuild every cached-deps entry, for example to pick up a new
# Random123, which tracks its default branch as in the core lanes.
CACHE_REVISION=1

# A directory this script may delete and recreate.
check_scratch_dir() {  # <dir>
    [[ "$1" == /?*/?* ]] || die "refusing to use '$1': give an absolute path at least two levels deep."
}

# Sets BLASPP_URL, BLASPP_REF, LAPACKPP_URL and LAPACKPP_REF from the pins
# file, which the pins script checks first.
load_pins() {
    local pins key value
    pins="$(bash "$PINS_SCRIPT" export "$PINS_FILE")"
    while IFS='=' read -r key value; do
        case "$key" in
            BLASPP_URL|BLASPP_REF|LAPACKPP_URL|LAPACKPP_REF) printf -v "$key" '%s' "$value" ;;
        esac
    done <<< "$pins"
    : "${BLASPP_URL:?}" "${BLASPP_REF:?}" "${LAPACKPP_URL:?}" "${LAPACKPP_REF:?}"
}

cmd_deps() {  # <cuda-archs> <prefix>
    local archs="$1" prefix="$2" scratch
    local BLASPP_URL BLASPP_REF LAPACKPP_URL LAPACKPP_REF
    check_scratch_dir "$prefix"
    if [[ -f "$prefix/.complete" ]]; then
        echo "Reusing the dependencies in $prefix."
        return
    fi
    load_pins
    rm -rf "$prefix"
    scratch="$(mktemp -d)"

    # Both build with -Dgpu_backend=cuda, which fails instead of quietly
    # building without CUDA. BLAS++ compiles CUDA kernels, so it needs the
    # architectures: its default, "native", fails on a machine without a GPU.
    bash "$PINS_SCRIPT" fetch "$BLASPP_URL" "$BLASPP_REF" "$scratch/blaspp"
    cmake -S "$scratch/blaspp" -B "$scratch/blaspp-build" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="$prefix/blaspp-install" \
        -Dgpu_backend=cuda \
        -DCMAKE_CUDA_ARCHITECTURES="$archs" \
        -Dbuild_tests=OFF
    cmake --build "$scratch/blaspp-build" --target install

    bash "$PINS_SCRIPT" fetch "$LAPACKPP_URL" "$LAPACKPP_REF" "$scratch/lapackpp"
    cmake -S "$scratch/lapackpp" -B "$scratch/lapackpp-build" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="$prefix/lapackpp-install" \
        -Dblaspp_DIR="$prefix/blaspp-install/lib/cmake/blaspp" \
        -Dgpu_backend=cuda \
        -Dbuild_tests=OFF
    cmake --build "$scratch/lapackpp-build" --target install

    git clone --quiet --depth 1 https://github.com/DEShawResearch/Random123.git "$scratch/Random123"
    make -C "$scratch/Random123" prefix="$prefix/Random123-install" install-include

    rm -rf "$scratch"
    touch "$prefix/.complete"
}

# Gives <cache-root> back to its owner when running as root in Docker, then
# deletes its entries other than <keep> and the two newest others.
tidy_cache() {  # <cache-root> <keep>
    local root="$1" keep="$2" entry kept=0
    if (( EUID == 0 )); then
        chown -R "$(stat -c %u:%g "$root")" "$root"
    fi
    while IFS= read -r entry; do
        [[ "$entry" == "$keep" ]] && continue
        if (( kept < 2 )); then
            kept=$((kept + 1))
        else
            echo "Removing the old cache entry $entry"
            rm -rf "$entry"
        fi
    done < <(find "$root" -mindepth 1 -maxdepth 1 -type d -printf '%T@ %p\n' | sort -rn | cut -d' ' -f2-)
    du -sh "$root"
}

cmd_cached_deps() {  # <cuda-archs> <cache-root> <link>
    local archs="$1" root="$2" link="$3" entry
    local BLASPP_URL BLASPP_REF LAPACKPP_URL LAPACKPP_REF
    load_pins
    : "${CUDA_VERSION:?set this to the CUDA toolkit version}"
    entry="$root/cuda$CUDA_VERSION-sm${archs//;/-}-blaspp-${BLASPP_REF:0:12}-lapackpp-${LAPACKPP_REF:0:12}-v$CACHE_REVISION"
    if [[ -f "$entry/.complete" ]]; then
        echo "Reusing the dependencies in $entry."
    elif touch "$root/.writable" 2>/dev/null; then
        rm -f "$root/.writable"
        cmd_deps "$archs" "$entry"
        tidy_cache "$root" "$entry"
    else
        echo "$root is read-only and has no entry for these pins; building the dependencies outside it."
        entry="$(dirname "$link")/cuda-ci-deps"
        cmd_deps "$archs" "$entry"
    fi
    ln -sfn "$entry" "$link"
}

cmd_build() {  # <cuda-archs> <deps-prefix> <build-root> [benchmarks]
    local archs="$1" deps="$2" root="$3" what="${4:-}"
    local build="$root/RandLAPACK-build"
    check_scratch_dir "$root"
    rm -rf "$root"
    mkdir -p "$root"

    # Tests are discovered when ctest runs, not at build time: listing them
    # means running the test executables, which cuda-compile cannot do.
    cmake -S . -B "$build" \
        -DCMAKE_BUILD_TYPE=Release \
        -DRequireCUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="$archs" \
        -DCMAKE_GTEST_DISCOVER_TESTS_DISCOVERY_MODE=PRE_TEST \
        -Dblaspp_DIR="$deps/blaspp-install/lib/cmake/blaspp" \
        -Dlapackpp_DIR="$deps/lapackpp-install/lib/cmake/lapackpp" \
        -DRandom123_DIR="$deps/Random123-install/include/" \
        -DCMAKE_INSTALL_PREFIX="$root/RandLAPACK-install" \
        -DBUILD_TESTS=OFF
    # Agentbox sets CMAKE_CUDA_COMPILER outside the cache. In this fresh
    # build tree, check that CMake generated the CUDA compiler file.
    compgen -G "$build/CMakeFiles/*/CMakeCUDACompiler.cmake" > /dev/null \
        || die "CMake configured RandLAPACK without CUDA."
    cmake --build "$build" --target RandLAPACK_tests_gpu RandLAPACK_tests_gpu_ptds

    if [[ "$what" == benchmarks ]]; then
        # RandLAPACK is header-only, so installing needs no build of "all"
        # (which would compile the CPU test suite).
        cmake --install "$build"
        cmake -S benchmark -B "$root/benchmark-build" \
            -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_CUDA_ARCHITECTURES="$archs" \
            -DRandLAPACK_DIR="$root/RandLAPACK-install/lib/cmake/RandLAPACK"
        grep -q '^HAVE_CUDA:BOOL=TRUE$' "$root/benchmark-build/CMakeCache.txt" \
            || die "The benchmark build found no CUDA (or BLAS++/LAPACK++ without CUDA)."
        cmake --build "$root/benchmark-build" --target BQRRP_GPU_benchmark CQRRPT_GPU_benchmark
    fi
}

cmd_test() {  # <build-root>
    local build="$1/RandLAPACK-build"
    # Every GPU test holds the resource lock "gpu", so they run one at a time
    # even under -j. The exclusive ones assume an otherwise idle GPU and host
    # and run afterwards, serially.
    ctest --test-dir "$build" -L gpu -LE exclusive --no-tests=error --output-on-failure -j "$(nproc)"
    ctest --test-dir "$build" -L exclusive --no-tests=error --output-on-failure
}

[[ $# -ge 1 ]] || die "usage: $0 deps|cached-deps|build|test ..."
command="$1"; shift
case "$command" in
    deps)        [[ $# -eq 2 ]] || die "usage: $0 deps <cuda-archs> <prefix>"; cmd_deps "$@" ;;
    cached-deps) [[ $# -eq 3 ]] || die "usage: $0 cached-deps <cuda-archs> <cache-root> <link>"; cmd_cached_deps "$@" ;;
    build)       [[ $# -eq 3 || $# -eq 4 ]] || die "usage: $0 build <cuda-archs> <deps-prefix> <build-root> [benchmarks]"; cmd_build "$@" ;;
    test)        [[ $# -eq 1 ]] || die "usage: $0 test <build-root>"; cmd_test "$@" ;;
    *)           die "unknown command '$command'; expected deps, cached-deps, build or test." ;;
esac
