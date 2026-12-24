# Configure-time check that the LAPACK library RandLAPACK links, through
# LAPACK++, is version 3.9.1 or newer. Include it after find_package(lapackpp).
#
# The version comes from LAPACK's own ilaver routine, called by a small
# program (rl_lapack_version.cc) linked with LAPACK++'s link line, so it is
# the library that RandLAPACK will actually run against. Only a version that
# the library itself reports as too old stops the configure. When the probe
# cannot run (cross-compiling without an emulator, a library without ilaver,
# runtime libraries the loader cannot find), configure warns and continues.
#
# A version that passes is cached, keyed on the BLAS++ and LAPACK++ installs
# and the compiler, so a reconfigure does not repeat the probe; anything else
# is probed again on the next configure. RandLAPACK_SKIP_LAPACK_VERSION_CHECK
# turns the check off. docs/DEPENDENCIES.md, section "LAPACK version", has
# the per-vendor matrix that the messages below summarize.

set(RandLAPACK_LAPACK_MINIMUM_VERSION "3.9.1")

option(RandLAPACK_SKIP_LAPACK_VERSION_CHECK
    "Skip the configure-time check that LAPACK is version ${RandLAPACK_LAPACK_MINIMUM_VERSION} or newer" OFF)

# Names the library that provides LAPACK, from what BLAS++ and LAPACK++
# recorded when they were configured. Sets
#   out_kind:     mkl, openblas, aocl, accelerate-new, accelerate-legacy,
#                 reference or other;
#   out_text:     a description for messages, with the library list;
#   out_separate: TRUE when LAPACK++ links LAPACK from a library of its own
#                 rather than from the BLAS library.
function(_randlapack_lapack_provider out_kind out_text out_separate)
    # lapackpp_libraries is LAPACK++'s LAPACK_LIBRARIES followed by blaspp, so
    # anything besides blaspp is a LAPACK library separate from the BLAS one.
    set(separate_libs "${lapackpp_libraries}")
    list(REMOVE_ITEM separate_libs blaspp)
    if (separate_libs)
        set(libs "${separate_libs}")
        set(defines "")
        set(separate TRUE)
    else()
        set(libs "${blaspp_libraries}")
        set(defines "${blaspp_defines}")
        set(separate FALSE)
    endif()
    # Imported targets such as OpenMP::OpenMP_CXX say nothing about LAPACK.
    list(FILTER libs EXCLUDE REGEX "::")
    string(TOLOWER "${libs}" libs_lower)

    if (defines MATCHES "BLAS_HAVE_ACCELERATE" OR libs_lower MATCHES "accelerate")
        if (blaspp_defines MATCHES "ACCELERATE_NEW_LAPACK")
            set(kind accelerate-new)
            set(name "Apple Accelerate, new LAPACK interface")
        else()
            set(kind accelerate-legacy)
            set(name "Apple Accelerate, legacy LAPACK interface")
        endif()
    elseif (defines MATCHES "BLAS_HAVE_MKL" OR libs_lower MATCHES "mkl")
        set(kind mkl)
        set(name "Intel oneMKL")
    elseif (defines MATCHES "BLAS_HAVE_OPENBLAS" OR libs_lower MATCHES "openblas")
        set(kind openblas)
        set(name "OpenBLAS")
    elseif (libs_lower MATCHES "flame")
        set(kind aocl)
        set(name "AMD AOCL-LAPACK (libFLAME)")
    elseif (libs_lower MATCHES "lapack")
        set(kind reference)
        set(name "reference LAPACK, or another library named liblapack")
    else()
        set(kind other)
        set(name "an unidentified LAPACK library")
    endif()

    if (libs)
        list(JOIN libs " " libs_text)
        string(APPEND name " (${libs_text})")
    endif()
    set(${out_kind} "${kind}" PARENT_SCOPE)
    set(${out_text} "${name}" PARENT_SCOPE)
    set(${out_separate} "${separate}" PARENT_SCOPE)
endfunction()

# Compiles and runs rl_lapack_version.cc. It links what LAPACK++ exported as
# its own link line, LAPACK++'s LAPACK libraries followed by BLAS++'s, in that
# order, as LAPACK++'s own version check does. Linking the lapackpp target
# instead puts OpenMP ahead of the BLAS libraries, which a linker that drops
# unneeded libraries (GNU ld with --as-needed) rejects for a threaded oneMKL.
# Sets
#   out_version:  "major.minor.patch" from ilaver, or empty on failure;
#   out_openblas: the OpenBLAS release ("0.3.20") when probe_openblas is TRUE
#                 and the library is OpenBLAS, otherwise empty;
#   out_problem:  on failure, why, for the warning.
function(_randlapack_run_lapack_probe probe_openblas out_version out_openblas out_problem)
    set(defines "")
    if (probe_openblas)
        set(defines "-DRL_PROBE_OPENBLAS_CONFIG")
    endif()
    set(libraries "${lapackpp_libraries}")
    list(REMOVE_ITEM libraries blaspp)
    if (blaspp_libraries)
        list(APPEND libraries ${blaspp_libraries})
    else()
        list(APPEND libraries blaspp)
    endif()
    set(includes "")
    foreach (target IN ITEMS lapackpp blaspp)
        get_target_property(dirs ${target} INTERFACE_INCLUDE_DIRECTORIES)
        if (dirs)
            list(APPEND includes ${dirs})
        endif()
    endforeach()

    # A Windows executable finds the backend's DLLs only on PATH or beside
    # itself. The installers and CI put the backend on PATH already; adding
    # RANDLAPACK_RUNTIME_DLL_DIRS covers a configure run by hand.
    set(saved_path "$ENV{PATH}")
    if (WIN32 AND RANDLAPACK_RUNTIME_DLL_DIRS)
        file(TO_NATIVE_PATH "${RANDLAPACK_RUNTIME_DLL_DIRS}" dll_dirs)
        set(ENV{PATH} "${dll_dirs};$ENV{PATH}")
    endif()
    try_run(RandLAPACK_lapack_probe_run RandLAPACK_lapack_probe_compiled
        "${CMAKE_BINARY_DIR}/CMakeFiles/RandLAPACK_lapack_version"
        "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/rl_lapack_version.cc"
        CMAKE_FLAGS "-DINCLUDE_DIRECTORIES=${includes}"
        COMPILE_DEFINITIONS ${defines}
        LINK_LIBRARIES ${libraries}
        COMPILE_OUTPUT_VARIABLE compile_output
        RUN_OUTPUT_VARIABLE run_output)
    set(ENV{PATH} "${saved_path}")
    set(compiled "${RandLAPACK_lapack_probe_compiled}")
    set(run_result "${RandLAPACK_lapack_probe_run}")
    # try_run caches both results; this probe keeps its own cache instead.
    unset(RandLAPACK_lapack_probe_compiled CACHE)
    unset(RandLAPACK_lapack_probe_run CACHE)

    set(log "${CMAKE_BINARY_DIR}/CMakeFiles/RandLAPACK_lapack_version.log")
    file(WRITE "${log}"
        "Compile and link output:\n${compile_output}\n\n"
        "Exit status: ${run_result}\nOutput:\n${run_output}\n")

    set(version "")
    set(openblas "")
    set(problem "")
    if (NOT compiled)
        set(problem "a program calling ilaver did not compile or link with LAPACK++'s libraries (a library the linker cannot find, or one without ilaver)")
    elseif (NOT run_result EQUAL 0)
        set(problem "a program calling ilaver was built but did not run (exit status ${run_result}); the loader may not find the BLAS/LAPACK runtime libraries")
    elseif (run_output MATCHES "RL_LAPACK_VERSION=([0-9]+)\\.([0-9]+)\\.([0-9]+)")
        set(major "${CMAKE_MATCH_1}")
        set(minor "${CMAKE_MATCH_2}")
        set(patch "${CMAKE_MATCH_3}")
        # Garbage such as 4294967299 means ilaver wrote integers of another
        # width than lapack_int: an LP64/ILP64 mismatch, not an old LAPACK.
        if (major GREATER_EQUAL 3 AND major LESS 100 AND minor LESS 100 AND patch LESS 100)
            set(version "${major}.${minor}.${patch}")
        else()
            set(problem "ilaver returned the implausible version ${major}.${minor}.${patch}, which suggests that LAPACK++ and the LAPACK library disagree on the integer width (LP64 or ILP64)")
        endif()
    else()
        set(problem "a program calling ilaver ran but printed no version")
    endif()
    if (version AND probe_openblas AND run_output MATCHES "RL_OPENBLAS_CONFIG=OpenBLAS ([0-9]+\\.[0-9]+\\.[0-9]+)")
        set(openblas "${CMAKE_MATCH_1}")
    endif()
    if (problem)
        string(APPEND problem " (details: ${log})")
    endif()
    set(${out_version} "${version}" PARENT_SCOPE)
    set(${out_openblas} "${openblas}" PARENT_SCOPE)
    set(${out_problem} "${problem}" PARENT_SCOPE)
endfunction()

function(_randlapack_check_lapack_version)
    set(minimum "${RandLAPACK_LAPACK_MINIMUM_VERSION}")
    if (RandLAPACK_SKIP_LAPACK_VERSION_CHECK)
        message(STATUS "LAPACK version: not checked (RandLAPACK_SKIP_LAPACK_VERSION_CHECK=ON)")
        return()
    endif()

    _randlapack_lapack_provider(kind provider separate)

    set(key "${lapackpp_DIR}|${lapackpp_libraries}|${lapackpp_defines}|${blaspp_libraries}|${blaspp_defines}|${CMAKE_CXX_COMPILER}")
    if (DEFINED CACHE{RandLAPACK_LAPACK_VERSION} AND RandLAPACK_LAPACK_VERSION_KEY STREQUAL key)
        set(version "${RandLAPACK_LAPACK_VERSION}")
        set(openblas "${RandLAPACK_LAPACK_OPENBLAS_VERSION}")
        set(cached ", cached")
    else()
        set(cached "")
        if (CMAKE_CROSSCOMPILING AND NOT CMAKE_CROSSCOMPILING_EMULATOR)
            message(WARNING
                "RandLAPACK could not check the LAPACK version: it is cross-compiling "
                "without CMAKE_CROSSCOMPILING_EMULATOR, so it cannot run ilaver. "
                "RandLAPACK needs LAPACK ${minimum} or newer; check the target's "
                "LAPACK by hand (provider: ${provider}).")
            return()
        endif()
        _randlapack_run_lapack_probe(FALSE version unused problem)
        if (NOT version)
            message(WARNING
                "RandLAPACK could not check the LAPACK version: ${problem}. "
                "Configuring continues. RandLAPACK needs LAPACK ${minimum} or newer "
                "(provider: ${provider}).")
            return()
        endif()
        # OpenBLAS 0.3.15 to 0.3.21 contain LAPACK 3.9.1 or newer (0.3.21 has
        # LAPACK 3.10.1), but their ilaver still reports 3.9.0. Against a 3.9.1
        # minimum that matters, so ask the library which OpenBLAS it is: when
        # LAPACK comes from the BLAS library, or from a separate library that
        # is itself OpenBLAS (as install.sh passes Homebrew's).
        set(openblas "")
        if (version VERSION_EQUAL "3.9.0" AND minimum VERSION_EQUAL "3.9.1"
            AND (NOT separate OR kind STREQUAL "openblas"))
            _randlapack_run_lapack_probe(TRUE unused openblas unused_problem)
        endif()
    endif()

    if (openblas)
        set(kind openblas)
        string(REGEX MATCH "\\(.*\\)$" libs_text "${provider}")
        string(STRIP "OpenBLAS ${openblas} ${libs_text}" provider)
    endif()

    if (NOT version VERSION_LESS minimum)
        set(note "${version} (ilaver), from ${provider}")
    elseif (openblas AND openblas VERSION_GREATER_EQUAL "0.3.15")
        set(note "ilaver reports ${version}, but ${provider} contains LAPACK 3.9.1 or newer (OpenBLAS 0.3.15 to 0.3.21 report 3.9.0)")
    else()
        set(note "")
    endif()
    if (note)
        message(STATUS "LAPACK version: ${note}${cached}")
        set(RandLAPACK_LAPACK_VERSION "${version}" CACHE INTERNAL
            "LAPACK version reported by ilaver")
        set(RandLAPACK_LAPACK_OPENBLAS_VERSION "${openblas}" CACHE INTERNAL
            "OpenBLAS release, when ilaver reported 3.9.0")
        set(RandLAPACK_LAPACK_VERSION_KEY "${key}" CACHE INTERNAL
            "Inputs the cached LAPACK version was measured with")
        return()
    endif()
    # Not cached: after an upgrade in place, the next configure probes again.
    unset(RandLAPACK_LAPACK_VERSION CACHE)
    unset(RandLAPACK_LAPACK_OPENBLAS_VERSION CACHE)
    unset(RandLAPACK_LAPACK_VERSION_KEY CACHE)

    # The release of each library that first provides LAPACK ${minimum} or
    # newer, as ilaver reports it; docs/DEPENDENCIES.md has the evidence.
    # These assume the 3.9.1 minimum.
    if (kind STREQUAL "mkl")
        set(advice "Install oneMKL 2022.2 or newer (2021.1 to 2022.1 report LAPACK 3.9.0), then rebuild BLAS++ and LAPACK++ against it.")
    elseif (kind STREQUAL "openblas")
        set(advice "Install OpenBLAS 0.3.15 or newer, then rebuild BLAS++ and LAPACK++ against it.")
    elseif (kind STREQUAL "aocl")
        set(advice "Install AOCL 3.1 or newer, then rebuild BLAS++ and LAPACK++ against it.")
    elseif (kind STREQUAL "accelerate-legacy")
        set(advice "Build BLAS++ with -Dblas=accelerate on macOS 13.3 or newer, from the BLAS++ and LAPACK++ commits in installers/dependency-pins.env, so that they select Apple's new LAPACK interface; the installed include/blas/defines.h must contain ACCELERATE_NEW_LAPACK. Then rebuild LAPACK++. Before macOS 13.3, use OpenBLAS instead (install.sh --blas=openblas). docs/INSTALL_MANUAL.md, section \"Apple Accelerate (macOS)\", explains.")
    elseif (kind STREQUAL "reference")
        set(advice "Install reference LAPACK ${minimum} or newer, then rebuild BLAS++ and LAPACK++ against it.")
    else()
        set(advice "Rebuild BLAS++ and LAPACK++ against a LAPACK library that implements version ${minimum} or newer.")
    endif()
    message(FATAL_ERROR
        "RandLAPACK needs LAPACK ${minimum} or newer, but the LAPACK library that "
        "LAPACK++ links reports version ${version} (ilaver). The library is ${provider}.\n"
        "${advice}\n"
        "docs/DEPENDENCIES.md, section \"LAPACK version\", lists the first release of "
        "each library that qualifies. If your library implements LAPACK ${minimum} or "
        "newer but reports an older version, configure with "
        "-DRandLAPACK_SKIP_LAPACK_VERSION_CHECK=ON.")
endfunction()

_randlapack_check_lapack_version()
