# RandLAPACK's GitHub CI

Seven workflows run on every push to `main` and on every pull request,
except pull requests into the `cqrrp-gpu-benchmarking` branch:

- **core-linux, core-macos, core-windows** replicate the build recipe by
  hand, step by step, so a failure points at a specific step.
- **install-script** runs the user-facing installers end to end, so the
  commands we tell users to type are themselves under test.
- **dependency-pins** checks the BLAS++/LAPACK++ pins that every lane builds.
- **coverage** measures which lines and branches of the library the core
  test suite executes.
- **cuda-compile** builds the GPU code (library, GPU tests, GPU benchmarks)
  with CUDA, on a GitHub-hosted runner without a GPU.

An eighth, **gpu-tests**, runs on one of two self-hosted GB10 runners.
Pushes to `main` go to `spark-1ac0-gb10`. A repository admin can use
"Run workflow" from `main` to test a pull request or commit on
`pbody-gb10` at ICSI. Pull requests request approval to test their head on pbody
([GPU lanes](#gpu-lanes-and-the-self-hosted-runners)).

Each operating system is thus covered by two workflows, a core one and the
installer one.

| Workflow | Job | Runner | Validates | Required check? |
|----------|-----|--------|-----------|-----------------|
| core-linux | `build` | ubuntu-latest | Release build + tests, extras build + tests, benchmark compile (OpenBLAS) | **yes** (`build`) |
| core-linux | `build-asan` | ubuntu-latest | Debug + AddressSanitizer build and test run | no |
| core-macos | `build` | macos-latest | same as Linux `build`, on Apple's toolchain (Accelerate new interface, ILP64, no OpenMP) | **yes** (`build`) |
| core-macos | `build-asan` | macos-latest | Debug + AddressSanitizer build and test run, with `detect_container_overflow=0` (Homebrew's GoogleTest is not built with ASan, which makes libc++'s container checks report false overflows) | no |
| core-windows | `windows-toolchain-guards` | windows-2022 | Architecture-guard decision table, plus assertions that `install.ps1` *refuses* a real x86 and a cross-compiled arm64 toolchain, launched exactly as the docs prescribe | no |
| core-windows | `build-windows` | windows-2022 | MSVC build + tests: oneMKL ILP64 serial, oneMKL ILP64 OpenMP (`/openmp:llvm`), OpenBLAS LP64 serial ("serial" = RandLAPACK's own loops; the BLAS backend is multithreaded in every leg); each leg ends with a stripped-PATH run of a staged test executable | no |
| core-windows | `windows-spaced-path` | windows-2022 | oneMKL ILP64 copied under `Program Files (x86)\Intel\oneAPI\mkl\latest`, once through `-Backend mkl -MklRoot` and once through `-Backend custom`: fresh BLAS++/LAPACK++ builds whose exported config must name that spaced path, then the test suite | no |
| coverage | `coverage` | ubuntu-latest | Debug build with `RandLAPACK_ENABLE_COVERAGE=ON` (GCC, OpenBLAS), test run, gcovr report: HTML artifact `coverage-report`, summary on the job page, upload to Codecov | no |
| cuda-compile | `cuda-compile` | ubuntu-latest, container `nvidia/cuda:13.0.3-devel-ubuntu24.04` | BLAS++/LAPACK++ built with CUDA, RandLAPACK configured with `RequireCUDA=ON`, the GPU test executables and the GPU benchmarks compiled for sm_90 and sm_120 (OpenBLAS); nothing is run | no |
| dependency-pins | `pins` | ubuntu-latest | `installers/dependency-pins.env`: each commit exists at its URL, a non-empty tag points at its commit, and the pins match the RandBLAS submodule's | no |
| gpu-tests | `authorize` | ubuntu-latest | For a manual run: fails unless the person who started it is a repository admin and ran it from `main`. Resolves the commit to test (the pull request's head, the commit given, or `main`'s head) and whether it may write the dependency cache (only a commit that `main` contains) | no |
| gpu-tests | `spark-tests` | self-hosted `spark-1ac0-gb10`, inside Agentbox | Push to `main` only. Waits for the host to report an idle GPU, then builds and runs the sm_121 tests with CUDA and OpenBLAS | no |
| gpu-tests | `approve-pr` | ubuntu-latest | Waits for a required reviewer of the `gpu-pr` environment before any PR job can use pbody | no |
| gpu-tests | `gpu-idle` | self-hosted `pbody-gb10`, on the host | Approved PRs and manual runs. Waits up to 20 minutes until no process holds the GPU; if one still does, the GPU tests are skipped with a warning | no |
| gpu-tests | `gpu-tests` | self-hosted `pbody-gb10`; the job starts a container `nvidia/cuda:13.0.3-devel-ubuntu24.04` with `--gpus all` | Approved PRs and manual runs. GPU tests built for sm_121 (GB10) against OpenBLAS and run: `ctest -L gpu -LE exclusive`, then `ctest -L exclusive` | no |
| install-script | `install-linux` | ubuntu-latest | `install.sh`: fresh install, idempotent re-run, dependency-discovery path | **yes** |
| install-script | `install-linux-openblas64` | ubuntu-latest | `install.sh --blas=openblas` with Debian/Ubuntu's `libopenblas64` as the only OpenBLAS: BLAS++ must come out ILP64 and link `libopenblas64`, then the test suite | no |
| install-script | `install-macos` | macos-latest | `install.sh`: fresh install (default = Accelerate new interface, ILP64, no Homebrew BLAS), idempotent re-run, an explicit `--blas-int=ilp64` re-run | **yes** |
| install-script | `install-macos-openblas` | macos-latest | `install.sh --blas=openblas` with Homebrew's OpenBLAS, which is LP64 only, so the installer must fall back to LP64; then the test suite | no |
| install-script | `install-macos-lp64` | macos-latest | `install.sh --blas-int=lp64` on Accelerate: the new interface with an LP64 BLAS++, extras and benchmarks built, then the library and extras tests | no |
| install-script | `install-windows` | windows-2022 | `installers/install.ps1`: fresh install, idempotent re-run | no |

## Required checks

- A pull request cannot merge while `build`, `install-linux` or
  `install-macos` fails, and it must be up to date with `main`.
- Required-check names match **job** names, not "workflow / job" display
  names.
- The Windows jobs, the `pins` job, the two `build-asan` jobs and the
  newest installer lanes (`install-linux-openblas64`, `install-macos-lp64`,
  `install-macos-openblas`) are deliberately not required yet. They become
  candidates once they have a green track record. `install-macos-openblas`
  was split out of the required `install-macos`, so it is the first
  candidate.
- `cuda-compile` is new and not required yet; it is a candidate on the same
  terms. Keep GPU execution optional so a PR can merge without reserving
  a GPU or waiting for environment approval.

## Reproducing CI locally

- **Linux/macOS core recipe:** follow the steps in the workflow file; they
  are ordinary `cmake` + `make` invocations.
- **Coverage**, with GCC and `pipx install gcovr==8.8`, from the repository
  root (add the dependency paths your build needs to the first command):

  ```bash
  cmake -S . -B coverage-build -DCMAKE_BUILD_TYPE=Debug -DRandLAPACK_ENABLE_COVERAGE=ON -DBUILD_TESTS=OFF
  cmake --build coverage-build -j 4 && (cd coverage-build && OMP_NUM_THREADS=2 ctest -j 4)
  mkdir -p coverage-build/coverage
  gcovr --root . --filter RandLAPACK/ --exclude-throw-branches \
      --exclude-unreachable-branches --merge-lines \
      --html-details coverage-build/coverage/index.html coverage-build
  ```
- **Installer lanes:** `bash install.sh --yes --no-gpu` from a fresh clone.
- **GPU lanes:** cuda-compile and pbody run `.github/scripts/cuda-ci.sh` in
  `nvidia/cuda:13.0.3-devel-ubuntu24.04`. For Agentbox see
  [GPU lanes](#gpu-lanes-and-the-self-hosted-runners). From the repository root,
  with the RandBLAS submodule checked out, on a machine with an NVIDIA GPU, a
  driver for CUDA 13.0 and the NVIDIA Container Toolkit (set `CUDA_ARCHS` to
  your GPU's compute capability, e.g. `120` for an RTX 50 series card):

  ```bash
  docker run --rm --gpus all -v "$PWD":/src:ro -w /src -e CUDA_ARCHS=121 \
      nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '
        apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -qq -y \
            --no-install-recommends ca-certificates git cmake make g++ libopenblas-openmp-dev libgtest-dev
        git config --global --add safe.directory "*"
        bash .github/scripts/cuda-ci.sh deps "$CUDA_ARCHS" /tmp/deps
        bash .github/scripts/cuda-ci.sh build "$CUDA_ARCHS" /tmp/deps /tmp/cuda-ci
        bash .github/scripts/cuda-ci.sh test /tmp/cuda-ci'
  ```

  Without a GPU, drop `--gpus all` and the `test` line, and add `benchmarks`
  to the `build` line, to reproduce cuda-compile.
- **Windows**, from an x64 developer prompt in the repository root:
  `powershell -ExecutionPolicy Bypass -File .github\scripts\windows\run-ci.ps1 -Task Core -SetupDependencies`
  (add `-Backend openblas` for the OpenBLAS leg) reproduces a core-windows
  leg, and
  `powershell -ExecutionPolicy Bypass -File .\installers\install.ps1`
  reproduces install-windows.

## Things that are deliberate (do not "fix" without reading this)

### Triggers

- **Workflows fire on `pull_request`, and on `push` only for `main`.**
  Firing on `push` for every branch as well would run each commit of a pull
  request twice: same SHA, same result, double the minutes. A branch with an
  open pull request is covered by the `pull_request` event, and `main` still
  gets a run of its own. A branch with no pull request open gets CI on demand
  through `workflow_dispatch`. GPU testing on a pull request also needs a
  maintainer to approve the run
  ([GPU lanes](#gpu-lanes-and-the-self-hosted-runners)).
- **`concurrency` supersedes in-flight runs, for pull requests only.**
  Pushing a fix cancels the previous run instead of leaving it going to
  completion. On `main`, `cancel-in-progress` is deliberately false: every
  commit there should be validated, not just the newest.

### Linux and macOS

- **core-macos builds BLAS++ with `-Dblas=accelerate` and hard-fails if
  Apple's new Accelerate interface is not selected.** The legacy interface
  returns wrong SVDs
  ([INSTALL_MANUAL.md, "Apple Accelerate"](INSTALL_MANUAL.md#apple-accelerate-macos)
  explains). Both core-macos jobs therefore `grep` for
  `ACCELERATE_NEW_LAPACK` in the installed `defines.h` and fail loudly
  rather than let a silent fallback to the legacy interface back in.
- **core-macos builds BLAS++ ILP64** (`-Dblas_int=int64`), the width
  `install.sh` picks on macOS by default, and checks `defines.h` for
  `BLAS_ILP64` the same way. `install-macos-lp64` is the one lane that builds
  Accelerate LP64; it runs the library and extras tests and builds the
  benchmarks, always with OpenMP. Accelerate LP64 has no AddressSanitizer run
  and no build without OpenMP.
- **core-linux runs its tests in parallel**: `ctest -j "$(nproc)"` for the
  library tests, and `ctest -j 8 --repeat until-fail:5` for the extras, which
  take about a second. `gtest_discover_tests` makes every test case its own
  process, so test cases that share a file or a directory fail here, as they
  do under a local `ctest -j`; serial runs never caught that.
  `OMP_NUM_THREADS` is set low on those steps so that the parallel tests do
  not oversubscribe the runner. The coverage job runs its tests the same way;
  the other jobs still run theirs serially.
- **The RandBLAS submodule's own tests do not run here**
  (`-DBUILD_TESTS=OFF` in the core recipes). RandBLAS's CI already tests the
  pinned commit, and rebuilding its roughly 480 tests in every RandLAPACK job
  roughly doubled job times. `install.sh` and `install.ps1` turn them off the
  same way, so every installer lane skips them too.
- **The core lanes build no GPU code.** None configures with
  `-DRequireCUDA=ON`, and the GPU drivers compile only in CUDA translation
  units. The two GPU lanes below cover them.

### GPU lanes and the self-hosted runners

- **cuda-compile** builds the GPU code on a GitHub-hosted runner without a
  GPU. **gpu-tests** uses the same script, `.github/scripts/cuda-ci.sh`, on
  one of two DGX Sparks (NVIDIA GB10, compute capability 12.1, ARM64).
    - A push to `main` tests the pushed commit on `spark-1ac0-gb10`.
    - For a pull request, open **Checks**, follow the **gpu-tests** run
      and choose **Review deployments**. Review the head SHA shown on
      the approval job, especially any workflow changes. Select **gpu-pr**
      and **Approve and deploy** to test that head on pbody. This approves
      a test run only. The result appears on the PR under `gpu-tests`.
      A new push cancels the earlier run and requests approval again.
      Without approval, no self-hosted job in this workflow starts for the PR.
    - In **Settings → Environments → gpu-pr**, keep required reviewers
      enabled and admin bypass disabled. One listed reviewer can approve.
      Keep this environment free of secrets. Set it up before enabling
      the workflow in another repository. An automatically created
      environment has no approval rules.
    - For a manual run, choose Actions, gpu-tests, "Run workflow" from
      `main`. Set `target` to a pull request number (its current head), a
      full commit SHA, or leave it empty for `main`'s head. All three run
      on `pbody-gb10` at ICSI. The GitHub-hosted `authorize` job checks
      that the person starting or re-running a manual run is a repository
      admin and that the workflow comes from `main`.
- **One GPU run at a time.** Both test jobs share a concurrency group.
  Waiting for PR review holds no GPU slot. Only the newest pending test
  job is kept. Each runner waits up
  to 20 minutes before checkout for an idle GPU. If it cannot confirm that
  the GPU is free, the workflow skips the tests with a warning. Re-run later.
    - On `spark-1ac0-gb10` the `spark-tests` job checks the read-only
      `/mnt/gpu-status/status` in the same job that runs the tests. The
      host writes `idle`, `busy` or `unknown` every 10 seconds. Only `idle`
      with a modification time in the last 30 seconds permits a run.
      Missing, unreadable, stale or unexpected reports keep the job waiting.
    - On pbody the `gpu-idle` job runs `nvidia-smi` on the host, where it
      can see processes outside the container. It logs only the number of
      processes holding the GPU to protect other ICSI users' privacy.
    - The four `exclusive` tests (a timing test and three leak checks that read
      device-wide free memory) run last, one at a time. On GB10 the GPU and
      the host share one memory, and the free device memory these checks read
      drops with any host allocation, another user's included, so a large one
      during the run can still make them fail.
- **Tests are selected by ctest label.** Every GPU test carries the label
  `gpu` (`test/CMakeLists.txt`), and the exclusive ones carry `gpu` and
  `exclusive` (`test/gpu_exclusive_tests.cmake`). The GPU lanes build only
  the GPU test executables, so `ctest -L gpu` selects exactly what was built.
  Both lanes discover tests when ctest runs
  (`CMAKE_GTEST_DISCOVER_TESTS_DISCOVERY_MODE=PRE_TEST`), since cuda-compile
  cannot run the test executables to list them.
- **The CUDA architectures are explicit.** BLAS++ compiles CUDA kernels and
  defaults to `native`, which fails without a GPU, and CUDA 13 dropped the
  architectures that CMake's `all-major` starts with. cuda-compile builds
  for sm_90 (H100) and sm_120 (RTX 50 series), gpu-tests for sm_121.
- **Agentbox on `spark-1ac0-gb10`.** The runner has just the label
  `spark-1ac0-gb10` (`--no-default-labels --labels spark-1ac0-gb10`).
  It lives in the persistent rootless Podman container
  `agentbox-ci-randlapack`. The job runs directly inside it without Docker.
  A login shell (`bash -lc`) starts `devenv run cuda openblas-omp -- bash`
  for the `cached-deps`, `build` and `test` steps. CMake builds with at most
  six jobs. Each run uses a fresh directory under `RUNNER_TEMP` and removes
  it and the checkout on exit. To check the runner and status publisher
  on the host, run
  `systemctl --user status randlapack-runner.service randlapack-gpu-status.service`.
- **Docker on pbody.** The host runs
  only the commands written in `gpu-tests.yaml`: check out, start a
  container, `docker exec` the steps of `cuda-ci.sh` in it, remove it.
  Everything the repository supplies (build files, sources, scripts) runs
  inside that container, which sees the checkout read-only, builds under its
  own `/tmp`, and has no Docker socket. The pbody job avoids a
  `container:` job: the runner mounts the host's Docker socket into those,
  which would hand the host to the code under test. The job's last step
  (`if: always()`) removes the container and the checkout.
- **Both runners trust workflow files.** The commands come from the event's
  ref. A PR can change or remove its own environment gate. The fork
  workflow review below is separate from approving GPU use.
  Review who can target either runner, especially the persistent container:
    - Fork pull requests: a fork's pull request runs its own workflow files,
      and could target either runner by label. Workflow runs for pull
      requests from outside contributors therefore need a maintainer's
      approval: Settings, Actions, General, "Require approval for all
      external contributors". Before approving one, read its changes to
      `.github/workflows/`.
    - Branches in this repository: anyone with write access can push a branch
      whose workflow files target either runner. Grant write access only to
      people trusted to run code there.
- **The pbody runner** is the official `actions/runner` release, installed
  in the runner account's home on pbody as `~/actions-runner` (work
  directory `~/actions-runner/_work`), and kept running across logouts and
  reboots by the systemd user service `actions-runner-randlapack` (lingering
  is enabled for the account; no root needed). It updates itself. To stop it
  for a while: `systemctl --user stop actions-runner-randlapack` (approved PRs and manual
  runs then wait in the queue; cancel them in the Actions tab). To register it
  again, for example after it was removed on GitHub:

  ```bash
  systemctl --user stop actions-runner-randlapack
  cd ~/actions-runner
  # A removal token, then a registration token, from a repository admin:
  #   gh api -X POST repos/BallisticLA/RandLAPACK/actions/runners/remove-token --jq .token
  #   gh api -X POST repos/BallisticLA/RandLAPACK/actions/runners/registration-token --jq .token
  # The runner reads a token from ACTIONS_RUNNER_INPUT_TOKEN, which keeps it
  # off the command line, where other users of the machine could see it.
  read -rs ACTIONS_RUNNER_INPUT_TOKEN; export ACTIONS_RUNNER_INPUT_TOKEN  # removal token
  ./config.sh remove
  read -rs ACTIONS_RUNNER_INPUT_TOKEN; export ACTIONS_RUNNER_INPUT_TOKEN  # registration token
  ./config.sh --unattended --url https://github.com/BallisticLA/RandLAPACK \
      --name pbody-gb10 --labels gpu,gb10 --work _work
  unset ACTIONS_RUNNER_INPUT_TOKEN
  systemctl --user start actions-runner-randlapack
  ```

  To retire it: stop and disable the service, run `./config.sh remove` as
  above, delete `~/actions-runner`, `~/ci-cache` and
  `~/.config/systemd/user/actions-runner-randlapack.service`, and remove the
  CUDA image (`docker image rm nvidia/cuda:13.0.3-devel-ubuntu24.04`).
- **Disk on pbody.** The CUDA image takes about 6.5 GB, the dependency
  cache well under 1 GB; a job's checkout and build are deleted when it ends.
  When the image tag changes, remove the old image with `docker image rm`.
  Never run `docker system prune` or `docker image prune -a` there: Docker on
  pbody is shared, and those remove other users' stopped containers and
  unused images too.

### Coverage

- **Coverage is reported, not enforced.** The job is not a required check,
  and the Codecov project and patch statuses are informational
  (`codecov.yml`). A percentage says which lines ran, not whether their
  results were checked; read the patch report in review instead of chasing
  the total.
- **GCC, Debug, `-O0`.** gcov's line counts follow the source only without
  optimization, and the option uses GCC's gcov flags.
- **The library is header-only templates, so code counts only once
  something instantiates it.** An uninstantiated template produces no lines
  at all; it is invisible, not 0%. `test/misc/test_instantiations.cc`
  therefore instantiates class templates, and member and function templates
  that the tests miss, for `float` and `double`. When you add a template
  that no test instantiates, add it there.
- **What the numbers count.** Lines are merged across template
  instantiations (`--merge-lines`): a line counts as covered if any
  instantiation ran it. Functions are counted per instantiation, and
  branches merge only where the instantiations' control flow matches, so a
  `float` version that no test runs can lower both.
- **GPU code is not in the report.** It compiles only in CUDA translation
  units, which this job does not build.
- **The Codecov upload uses OpenID Connect, not a stored token.** It needs
  the Codecov GitHub App installed for the repository; until then the upload
  step logs an error and passes, and the HTML artifact and the job summary
  still carry the report.

### Windows

- **The Windows matrix is deliberately small** (CI-cost budget). The two mkl
  legs cover the default backend, serial and OpenMP; ONE openblas leg covers
  non-MKL provisioning and the LP64 build. There is no openblas-openmp leg
  (OpenMP x MSVC is backend-orthogonal and covered by mkl-openmp), no second
  install-script backend leg (the installer's `-Backend` forwarding is thin;
  provisioning is covered by the openblas core leg), and no Windows ASan
  lane.
- **`windows-spaced-path` builds its dependencies uncached, on purpose.**
  Intel installs oneMKL under `C:\Program Files (x86)\Intel\oneAPI` by
  default, and upstream BLAS++ and LAPACK++ split library paths on spaces. The
  pinned forks carry the fix
  ([blaspp#137](https://github.com/icl-utk-edu/blaspp/pull/137),
  [lapackpp#92](https://github.com/icl-utk-edu/lapackpp/pull/92)), so
  `setup.ps1` passes the libraries where they are. This job is the regression
  check. It copies oneMKL and Intel OpenMP to a path with spaces and
  parentheses, builds BLAS++ and LAPACK++ against it in a fresh dependency
  root, and fails unless BLAS++'s exported config names that path (and, for
  `-Backend custom`, which also passes the libraries as `LAPACK_LIBRARIES`,
  LAPACK++'s does too). A cached build would not exercise the configure step
  the fix lives in.
- **The Windows guard job tests the documented *user* path, which the build
  matrix structurally cannot.** Every build leg initializes MSVC with an
  explicit `arch: x64` under `pwsh`, so none of them exercises the shell the
  install docs tell users to open. A 32-bit toolchain there fails three
  layers down, as BLAS++ reporting "BLAS library not found" (an x86 linker
  cannot use an x64 import library). `windows-toolchain-guards` closes the
  gap from two directions in **one** job. Every check asserts a *refusal* or
  runs pure logic, so each takes seconds and runner start-up dominates;
  splitting them across jobs would multiply the Windows runner count for no
  coverage.
    - The decision table (`test-toolchain-guard.ps1`) drives the guard over
      every architecture. This is the only way to cover **arm64** and
      **arm**: we cannot build for them, so no build leg can ever test them.
    - The integration steps (`assert-toolchain-refused.ps1`) run the real
      installer under a real x86 toolchain and under an `amd64_arm64`
      cross-compiling one, which yields an arm64-targeting `cl.exe` on
      ordinary x64 hardware, so no ARM runner is needed. They launch via
      `cmd` + `-ExecutionPolicy Bypass` under Windows PowerShell 5.1, so the
      documented invocation stays under test too, not just the guard.
    - A step asserting a *failure* must reset `$LASTEXITCODE` before
      returning: `shell: powershell` exits the step with whatever it holds,
      so the intentional non-zero code would report a passing assertion as
      red.

  x86 and arm64 must fail with *different* messages: x86 is a wrong-shell
  mistake with a one-command fix, arm64 an unsupported platform (no oneMKL
  build exists for it). The tests pin that distinction.
- **The architecture check lives in one file, dot-sourced by both callers.**
  `.github/scripts/windows/toolchain-arch.ps1` is shared by `install.ps1` and
  `setup.ps1`, which run independently (CI calls `setup.ps1` alone, users
  call `install.ps1`). Sharing the file avoids keeping two copies in sync.
- **The architecture check reads several signals, not just `cl.exe`'s
  banner.** It prefers `VSCMD_ARG_TGT_ARCH`, then the
  `bin\Host<host>\<target>\cl.exe` path convention, and only then the banner.
  The banner alone would be wrong on a localized Visual Studio, where the
  words around the architecture are translated, and a missed detection here
  fails *open*, silently allowing the exact configuration the check exists
  to reject.
- **CI passes `-Yes`, and prompts are TTY-gated regardless.** `setup.ps1` can
  ask questions (currently: whether to download oneMKL, and whether you
  already have OpenBLAS). Any prompt reaching a runner would block until the
  job times out, so `$script:Interactive` is false whenever stdin is
  redirected or the session is non-interactive, and every question must have a
  defensible unattended default. `action.yml` and `run-ci.ps1` additionally
  pass `-Yes`, so the intent survives any future change to that detection.
  This mirrors `install.sh`, which computes `INTERACTIVE` from `[[ -t 0 ]]`
  plus `--yes` for the same reason.
- **Backends are auto-provisioned by default; `-NoDownload` opts out.**
  Windows has no system prefix for third-party libraries, so per-project
  acquisition (what vcpkg, Conan and NuGet exist for) is the ordinary
  practice rather than a workaround, and it is what makes a one-command
  install possible on a bare machine. oneMKL is still *discovered* first
  (`-MklRoot`, `MKLROOT`, `ONEAPI_ROOT`, default oneAPI path), and the
  download is announced rather than silent. `-NoDownload` gives the stricter
  Linux/macOS behavior, where `install.sh` expects a system BLAS and errors
  without one. Everything downloaded lands under the dependency root, so a
  runner's cache and a user's project directory stay self-contained.
- **The MSVC OpenMP flavor is forced to `/openmp:llvm` in RandLAPACK's own
  CMake** (`CMake/rl_build_options.cmake` and the benchmark project), not
  just in RandBLAS. RandLAPACK's `find_package(OpenMP)` runs before the
  submodule's guard, so without this, classic `-openmp` gets cached. Under
  it, MSVC silently ignores the `collapse` clause (warning C4849) that
  `rl_rpchol` relies on, and the "openmp" leg would not test what its name
  claims.
- **Windows executables are staged, not PATH-dependent.** The BLAS backend
  enters BLAS++ as raw library paths, which `TARGET_RUNTIME_DLLS` cannot see,
  so `RANDLAPACK_RUNTIME_DLL_DIRS` stages the backend DLLs beside every
  test/benchmark executable (app-local deployment). The stripped-PATH CI step
  is the regression gate; do not remove it. A process-PATH prepend remains
  in `run-ci.ps1` and in `setup.ps1` (which `install.ps1` runs).
  RandLAPACK's executables do not rely on it. It was kept for the RandBLAS
  submodule's own test executables, which no Windows build compiles since
  `install.ps1` turned them off; removing it is a separate change.

### Dependencies

- **BLAS++ and LAPACK++ come from the BallisticLA forks, pinned in one
  file.** [`installers/dependency-pins.env`](../installers/dependency-pins.env)
  names the [blaspp](https://github.com/BallisticLA/blaspp) and
  [lapackpp](https://github.com/BallisticLA/lapackpp) forks and a full commit
  hash for each, plus a tag on those commits.
  `install.sh`, `setup.ps1` and every workflow read it, and the
  `pins` job keeps it honest.
  [DEPENDENCIES.md](DEPENDENCIES.md#why-blas-and-lapack-come-from-forks)
  explains why the forks exist and lists the fixes they carry.
- **The pins are commits, never branch names, and the cache keys carry
  them.** A branch tip moves, so a cache hit could restore a different
  revision than a miss builds.
- **Every other Windows dependency is pinned to an immutable ref** and comes
  from its canonical upstream.
- **No lane builds the extras against MKL.** The extras `ToeplitzLinOp` and
  its test need MKL's FFT and are built only when RandBLAS has MKL support;
  core-linux's extras build uses OpenBLAS and skips them, and the Windows
  MKL legs build core only. The same holds for
  `benchmark/bench_toeplitz_ls`, which the benchmark builds skip without
  MKL. Run that test and compile that benchmark locally.

## Caches

Dependencies (BLAS++, LAPACK++, Random123, plus oneMKL, Intel OpenMP,
OpenBLAS and GoogleTest on Windows) are built or downloaded once and cached;
a cache-miss run is several minutes slower than a warm one.

| Cache key prefix | Used by | Lives beside |
|------------------|---------|--------------|
| `core-deps-<OS>-v<N>` | core-linux, core-macos (both jobs), coverage (shares core-linux's key) | `runner.workspace`, the checkout's parent (`*-install`) |
| `installer-deps-<OS>-v<N>` | install-linux | `deps-install/` in the workspace |
| `windows-*-r<N>` (per backend + shared) | core-windows (`build-windows`, `windows-spaced-path`), install-windows | `runner.workspace\windows-deps` |
| `cuda-deps-<OS>-cuda<version>-sm<archs>-...-v<N>` | cuda-compile | `/opt/randlapack-cuda-deps` in the container |
| none: a directory `cuda<version>-sm<archs>-blaspp-<commit>-lapackpp-<commit>-v<N>` | gpu-tests | Separate caches in `$HOME/ci-cache` inside Agentbox and `~/ci-cache` on pbody (mounted at `/ci-cache` in Docker). Each keeps the new entry and the two newest others |

- **To force a rebuild** against fresh upstream clones, bump the `-v`/`-r`
  suffix in the relevant key. When a recipe in `setup.ps1` changes, bump the
  `-r<N>` on the affected keys in `action.yml`.
- **Changing a pin rebuilds BLAS++/LAPACK++ with no suffix bump.** They are
  built at the commits in `installers/dependency-pins.env`, and every key
  that caches them carries those commits.
- **Random123 is unpinned in the core lanes and the GPU lanes**, which
  clone its default branch, so bumping `-v<N>` (for gpu-tests,
  `CACHE_REVISION` in `cuda-ci.sh`) is also how they pick up a new
  Random123.
- **The GPU lanes' caches carry the CUDA version and architectures**, since
  BLAS++ compiles CUDA kernels for them. The cuda-compile key spells the CUDA
  version out. Bump it with the image tag. On pbody the image sets
  `CUDA_VERSION`. In Agentbox the job reads it from `$CUDA_HOME/version.json`.
- **Only commits confirmed to be on `main` may update a GPU test cache.**
  On pbody other commits see a read-only mount, so a pull request cannot
  leave altered libraries for later runs. A cache miss then builds the
  dependencies inside the disposable container. If the comparison with
  `main` fails on a push, Agentbox uses a temporary cache for that run.
- **The core-macos key carries "accelerate" and "ilp64" tags**, because
  earlier caches hold dependencies built without `-Dblas=accelerate`, or
  LP64.
- **The Windows keys use MANUAL revision literals** (plus the pinned
  BLAS++/LAPACK++ commits), never `hashFiles()`. That helper resolves paths
  relative to the workspace root, and the install-script workflow checks the
  repo out under `RandLAPACK\`, where `hashFiles()` silently returns an empty
  string, so two workflows would read and write *different* caches.
- **Cache paths start from `runner.workspace` and never contain `..`.**
  `actions/cache` refuses to save a path with `..` in it ("Relative pathing
  '.' and '..' is not allowed"), so a cache spelled that way restores nothing
  and is never saved, without failing the job.
