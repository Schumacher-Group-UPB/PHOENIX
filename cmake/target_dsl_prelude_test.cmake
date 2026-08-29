# --- JIT/DSL phase: prelude test harness ---
#
# PHOENIX_dsl_prelude_test — a standalone CUDA executable that compiles the
# Slang complex prelude (via slangc -> CUDA C++, then nvcc) together with a
# thrust::complex reference and runs the correctness + perf comparison
# (tests/dsl/prelude/complex_test_main.cu).
#
# Built only when PHOENIX_DSL=ON, ENABLE_TESTS=ON and the CUDA backend is on
# (the harness is nvcc-compiled and links cudart; see cmake/dsl.cmake). Lives
# entirely under tests/ so the source/ glob of the main PHOENIX executable is
# unaffected.

if(PHOENIX_DSL AND ENABLE_TESTS AND PHOENIX_BACKEND_CUDA)

set(_prelude_slang "${PROJECT_SOURCE_DIR}/include/dsl/prelude/complex.slang")
set(_test_slang   "${PROJECT_SOURCE_DIR}/tests/dsl/prelude/complex_test.slang")
set(_gen_cu       "${CMAKE_BINARY_DIR}/dsl/prelude_test_generated.cu")
set(_gen_spv      "${CMAKE_BINARY_DIR}/dsl/prelude_test_generated.spv")

# Slang -> CUDA C++ (nvcc-compiled into the harness) and Slang -> SPIR-V
# (build-time compile check: the prelude must compile to both targets).
phoenix_emit_slang_cuda(${_gen_cu}  ${_test_slang} ${_prelude_slang})
phoenix_check_slang_spirv(${_gen_spv} ${_test_slang} ${_prelude_slang})

# Keep the SPIR-V check a build dependency of the harness so a failed Slang
# compile breaks the build.
add_custom_target(PHOENIX_dsl_spirv_check DEPENDS ${_gen_spv})

add_executable(PHOENIX_dsl_prelude_test
    ${_gen_cu}
    "${PROJECT_SOURCE_DIR}/tests/dsl/prelude/complex_test_main.cu"
)

target_include_directories(PHOENIX_dsl_prelude_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/tests/dsl/prelude"
)

# Same mixed-compiler nvcc settings as the main GPU target (see
# target_gpu.cmake). The harness launches the emitted __global__ kernels via
# cudaLaunchKernel (host-symbol resolution), so no separable compilation
# (relocatable device code) is needed.
set_target_properties(PHOENIX_dsl_prelude_test PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
)

if(ARCH STREQUAL "none")
    set_property(TARGET PHOENIX_dsl_prelude_test PROPERTY CUDA_ARCHITECTURES OFF)
elseif(ARCH STREQUAL "all")
    set_property(TARGET PHOENIX_dsl_prelude_test PROPERTY CUDA_ARCHITECTURES 60;61;70;72;75;80;86;89;90;100;120)
else()
    set_property(TARGET PHOENIX_dsl_prelude_test PROPERTY CUDA_ARCHITECTURES ${ARCH})
endif()

target_compile_options(PHOENIX_dsl_prelude_test PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
        -std=c++20
        --expt-extended-lambda
        --expt-relaxed-constexpr
        $<$<CXX_COMPILER_ID:MSVC>:-Xcompiler=/std:c++20>
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O3 -Xcompiler=-std=c++20>
    >
)

if(MSVC)
    # Mirror target_gpu.cmake: nvcc must run at -O0 under MSVC (the compiler
    # driver conflicts at higher optimization on this project).
    set_target_properties(PHOENIX_dsl_prelude_test PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED YES
        CUDA_OPTIMIZATION_LEVEL "0"
    )
    target_compile_options(PHOENIX_dsl_prelude_test PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O0>
    )
endif()

find_package(CUDAToolkit REQUIRED)
target_link_libraries(PHOENIX_dsl_prelude_test PRIVATE CUDA::cudart)

set(_dsl_runtime_dir "${RUNTIME_DIR}/dsl")
set_target_properties(PHOENIX_dsl_prelude_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_dsl_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_dsl_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_dsl_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_dsl_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_dsl_runtime_dir}"
)

add_dependencies(PHOENIX_dsl_prelude_test PHOENIX_dsl_spirv_check)

endif() # PHOENIX_DSL AND ENABLE_TESTS AND PHOENIX_BACKEND_CUDA
