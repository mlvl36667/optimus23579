cmake_minimum_required(VERSION 3.18)
project(llm_alloc_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ---------------------------------------------------------------------------
# LibTorch
# ---------------------------------------------------------------------------
# Point Torch_DIR at the cmake package shipped with the pip `torch` wheel if
# the caller did not supply one explicitly.  Override with:
#   cmake -DTorch_DIR=/path/to/torch/share/cmake/Torch ..
if(NOT Torch_DIR)
  # Prefer a CPU-only LibTorch if present (avoids the CUDA toolkit requirement
  # that the pip cu121 wheel imposes).  Fall back to the pip torch package.
  set(_CPU_TORCH "$ENV{HOME}/.local/lib/libtorch/share/cmake/Torch")
  if(EXISTS "${_CPU_TORCH}")
    set(Torch_DIR "${_CPU_TORCH}")
    message(STATUS "Using CPU LibTorch: ${Torch_DIR}")
  else()
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    execute_process(
      COMMAND "${Python3_EXECUTABLE}" -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'share', 'cmake', 'Torch'))"
      OUTPUT_VARIABLE _TORCH_CMAKE_DIR
      ERROR_VARIABLE _TORCH_FIND_ERROR
      OUTPUT_STRIP_TRAILING_WHITESPACE
      RESULT_VARIABLE _TORCH_FIND_RESULT
    )
    if(_TORCH_FIND_RESULT EQUAL 0 AND EXISTS "${_TORCH_CMAKE_DIR}")
      set(Torch_DIR "${_TORCH_CMAKE_DIR}")
      message(STATUS "Auto-detected Torch_DIR: ${Torch_DIR}")
    else()
      message(FATAL_ERROR
        "Torch was not found using ${Python3_EXECUTABLE}.\n"
        "Create and activate a virtual environment, then install CPU PyTorch:\n"
        "  python3 -m venv .venv\n"
        "  source .venv/bin/activate\n"
        "  python -m pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
        "Reconfigure with -DPython3_EXECUTABLE=/absolute/path/to/.venv/bin/python\n"
        "or supply -DTorch_DIR=/path/to/torch/share/cmake/Torch.\n"
        "Python diagnostic: ${_TORCH_FIND_ERROR}")
    endif()
  endif()
endif()

find_package(Torch REQUIRED)

# The pip LibTorch wheel is built with the pre-C++11 string ABI.  Linking
# against it requires the same ABI flag, otherwise std::string symbols mismatch.
# TORCH_CXX_FLAGS carries -D_GLIBCXX_USE_CXX11_ABI=0 when needed.
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

# ---------------------------------------------------------------------------
# CUDA runtime resolution for CUDA Torch builds.
# ---------------------------------------------------------------------------
# This project is CPU-only, but a CUDA Torch build (conda / pip cu* wheels)
# has libtorch.so NEEDED-linked against libtorch_cuda.so -> libc10_cuda.so, so
# the CUDA libraries come in transitively and the linker must resolve their
# libcudart symbols even though we never call a CUDA op.
#
# The failure
#   libc10_cuda.so: undefined reference to cudaGetDriverEntryPointByVersion
# happens when the system libcudart (/usr/lib/.../libcudart.so.12) is OLDER
# than the one the wheel was built against.  A -L search path is not enough:
# the DT_NEEDED libcudart.so.12 can still be resolved from the implicit
# /usr/lib first.  So we link the bundled libcudart by its FULL PATH (which the
# linker uses to satisfy the undefined symbol) and, as a belt-and-braces
# measure, allow unresolved symbols in the transitively pulled CUDA .so files
# (they are never called in this CPU-only build).
set(LLM_ALLOC_CUDART "")
get_filename_component(_TORCH_LIBDIR "${TORCH_LIBRARY}" DIRECTORY)
if(_TORCH_LIBDIR)
  get_filename_component(_SITE_PKGS "${_TORCH_LIBDIR}/../.." ABSOLUTE)
  foreach(_cand
      "${_SITE_PKGS}/nvidia/cuda_runtime/lib/libcudart.so.12"
      "${_TORCH_LIBDIR}/libcudart.so.12")
    if(EXISTS "${_cand}" AND NOT LLM_ALLOC_CUDART)
      set(LLM_ALLOC_CUDART "${_cand}")
    endif()
  endforeach()
  if(LLM_ALLOC_CUDART)
    message(STATUS "Using bundled CUDA runtime: ${LLM_ALLOC_CUDART}")
    get_filename_component(_CUDART_DIR "${LLM_ALLOC_CUDART}" DIRECTORY)
    list(APPEND CMAKE_BUILD_RPATH "${_CUDART_DIR}" "${_TORCH_LIBDIR}")
    list(APPEND CMAKE_INSTALL_RPATH "${_CUDART_DIR}" "${_TORCH_LIBDIR}")
    # Tolerate unresolved symbols in the pulled-in CUDA .so files.
    set(LLM_ALLOC_LINK_FLAGS "-Wl,--allow-shlib-undefined")
  endif()
endif()

set(LLM_ALLOC_TORCH_LIBS "${TORCH_LIBRARIES}")

# ---------------------------------------------------------------------------
# nlohmann/json (header-only, system install at /usr/include/nlohmann)
# ---------------------------------------------------------------------------
find_package(nlohmann_json QUIET)
if(NOT nlohmann_json_FOUND)
  message(FATAL_ERROR
    "nlohmann/json is required. On Debian/Ubuntu install it with:\n"
    "  sudo apt install nlohmann-json3-dev\n"
    "Then rerun CMake. For a custom installation, set nlohmann_json_DIR.")
endif()

# ---------------------------------------------------------------------------
# Core library
# ---------------------------------------------------------------------------
add_library(llm_alloc STATIC
  src/domain.cpp
  src/simulator.cpp
  src/allocators.cpp
  src/metrics.cpp
  src/batched_simulator.cpp
  src/learning.cpp
  src/mpc.cpp
  src/tiered.cpp
)
target_include_directories(llm_alloc PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(llm_alloc PUBLIC "${LLM_ALLOC_TORCH_LIBS}")
if(LLM_ALLOC_CUDART)
  # Full-path libcudart ahead of everything so DT_NEEDED libcudart.so.12
  # resolves against the bundled (newer) runtime, not the system one.
  target_link_libraries(llm_alloc PUBLIC "${LLM_ALLOC_CUDART}")
  target_link_options(llm_alloc PUBLIC "${LLM_ALLOC_LINK_FLAGS}")
endif()
if(nlohmann_json_FOUND)
  target_link_libraries(llm_alloc PUBLIC nlohmann_json::nlohmann_json)
endif()

# ---------------------------------------------------------------------------
# Build-time metadata (injected into the llm_run banner).
# Resolved at configure time from git; falls back to sensible defaults when
# git or the repository metadata is unavailable.
# ---------------------------------------------------------------------------
find_package(Git QUIET)
set(LLM_GIT_HASH "unknown")
set(LLM_GIT_COMMITS "0")
set(LLM_DEV_SINCE "unknown")
set(LLM_DEVELOPER "unknown")
if(GIT_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git")
  execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse --short HEAD
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    OUTPUT_VARIABLE LLM_GIT_HASH OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
  execute_process(COMMAND "${GIT_EXECUTABLE}" rev-list --count HEAD
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    OUTPUT_VARIABLE LLM_GIT_COMMITS OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
  # Date of the very first commit = "developed since".
  execute_process(COMMAND "${GIT_EXECUTABLE}" log --reverse --format=%cs
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    OUTPUT_VARIABLE _LLM_FIRST_DATES OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
  if(_LLM_FIRST_DATES)
    string(REGEX MATCH "^[^\n]+" LLM_DEV_SINCE "${_LLM_FIRST_DATES}")
  endif()
  # Developer = original author of the first commit.
  execute_process(COMMAND "${GIT_EXECUTABLE}" log --reverse --format=%an
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    OUTPUT_VARIABLE _LLM_AUTHORS OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
  if(_LLM_AUTHORS)
    string(REGEX MATCH "^[^\n]+" LLM_DEVELOPER "${_LLM_AUTHORS}")
  endif()
endif()

string(TIMESTAMP LLM_BUILD_DATE "%Y-%m-%d %H:%M:%S" UTC)
# Version: no project() version is set, so derive one from the commit count.
set(LLM_VERSION "0.1.${LLM_GIT_COMMITS}")

# ---------------------------------------------------------------------------
# Executables
# ---------------------------------------------------------------------------
add_executable(llm_run       apps/run_main.cpp)
target_compile_definitions(llm_run PRIVATE
  LLM_DEVELOPER="${LLM_DEVELOPER}"
  LLM_DEV_SINCE="${LLM_DEV_SINCE}"
  LLM_VERSION="${LLM_VERSION}"
  LLM_GIT_HASH="${LLM_GIT_HASH}"
  LLM_BUILD_DATE="${LLM_BUILD_DATE}"
  LLM_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
  LLM_BUILD_TYPE="${CMAKE_BUILD_TYPE}"
)
add_executable(llm_benchmark apps/benchmark_main.cpp)
add_executable(llm_sweep     apps/sweep_main.cpp)
add_executable(llm_shadow    apps/shadow_main.cpp)
add_executable(llm_tiered    apps/tiered_main.cpp)
foreach(_app llm_run llm_benchmark llm_sweep llm_shadow llm_tiered)
  target_link_libraries(${_app} PRIVATE llm_alloc)
endforeach()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
enable_testing()
add_executable(llm_tests
  tests/test_main.cpp
  tests/test_core.cpp
  tests/test_batched.cpp
  tests/test_tiered.cpp
)
target_link_libraries(llm_tests PRIVATE llm_alloc)
add_test(NAME llm_tests COMMAND llm_tests)
add_test(NAME llm_shadow_smoke COMMAND llm_shadow
  --episodes 2 --dual-period 1 --polish-episodes 1 --n-prompts 5 --eval-streams 2
  --output ${CMAKE_CURRENT_BINARY_DIR}/shadow_smoke.json)
add_test(NAME llm_shadow_fixed_smoke COMMAND llm_shadow
  --mode fixed --horizon-state 1 --initial-price 3.870829
  --episodes 2 --dual-period 1 --polish-episodes 0 --n-prompts 5 --eval-streams 2
  --output ${CMAKE_CURRENT_BINARY_DIR}/shadow_fixed_smoke.json)
