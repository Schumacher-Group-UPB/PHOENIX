# --- JIT/DSL phase: parser + skeleton round-trip test ---
#
# PHOENIX_dsl_parser_test — a host-only harness (no nvcc in it) that exercises
# the hand-written DSL parser end to end:
#   1. unit checks: metadata parse, precision resolution (incl. demotion-floor
#      refusal), textually safe substitution, bake-literal validation, binding
#      indices, emitted-source structure (hard PASS/FAIL, exit code);
#   2. device round-trips (informal agreement, no gate; CUDA-only, gated behind
#      PHOENIX_BACKEND_CUDA in the test source): one gp_scalar variant
#      (baked + unbaked scalars) and one summation kernel,
#      DSL -> parser -> emitted Slang -> slangc -> CUDA C++ -> NVRTC ->
#      cuLaunchKernel, outputs compared against references.
#
# The gp_scalar reference is the validated spike body
# (tests/dsl/spike/gp_scalar.slang), emitted at build time with the
# vector-loads defines and NVRTC-compiled at runtime; the summation reference
# is computed on the host. Built only when PHOENIX_DSL=ON and ENABLE_TESTS=ON (cmake/dsl.cmake);
# links the phoenix_dsl_parser library (cmake/dsl_parser.cmake).

if(PHOENIX_DSL AND ENABLE_TESTS)

set(_dsl_gen_dir    "${CMAKE_BINARY_DIR}/dsl")
set(_prelude_slang  "${PROJECT_SOURCE_DIR}/include/dsl/prelude/complex.slang")
set(_spike_slang    "${PROJECT_SOURCE_DIR}/tests/dsl/spike/gp_scalar.slang")

# --- reference emission: the spike gp_scalar body, vector-loads variant ---
# Geometry from kernel params, physics from a params buffer (vector-load path).
# NVRTC'd at runtime (CUDA round-trips only).
set(_ref_defs
    SPIKE_N_C=geom_N_c
    SPIKE_N_R=geom_N_r
    SPIKE_HALO=geom_halo
    SPIKE_CH=geom_ch
    SPIKE_ROW_OFFSET=geom_row_offset
    SPIKE_M_EFF_SCALED=params[0]
    SPIKE_M2_OVER_DX2_P_DY2=params[1]
    SPIKE_ONE_OVER_DY2=params[2]
    SPIKE_ONE_OVER_DX2=params[3]
    SPIKE_ONE_OVER_H_BAR_S=params[4]
    SPIKE_G_C=params[5]
    SPIKE_GAMMA_C=params[6]
)
phoenix_emit_slang_cuda(
    "${_dsl_gen_dir}/parser_ref_gp_scalar_generated.cu"
    ${_spike_slang} ${_prelude_slang}
    defines ${_ref_defs})
add_custom_target(PHOENIX_dsl_parser_ref_emit
    DEPENDS "${_dsl_gen_dir}/parser_ref_gp_scalar_generated.cu")

# --- the harness executable (host-only) ---
add_executable(PHOENIX_dsl_parser_test
    "${PROJECT_SOURCE_DIR}/tests/dsl/parser/parser_test_main.cpp"
    # C1 subplan 06: the document -> DSL source bridge (accessor resolution +
    # scalar catalog) and the system-file parser it consumes. Host-only.
    "${PROJECT_SOURCE_DIR}/source/system/definition/system_parser.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/kernel_binding.cpp"
    # phoenix_dsl_parser (slang_frontend.cpp) routes through PHOENIX::print.
    "${PROJECT_SOURCE_DIR}/source/misc/print.cpp"
)

target_include_directories(PHOENIX_dsl_parser_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
    "${CMAKE_BINARY_DIR}/system"   # generated: systems_gen.hpp (embedded built-ins)
)

target_compile_definitions(PHOENIX_dsl_parser_test PRIVATE
    PHOENIX_SLANGC="$<TARGET_FILE:slangc>"
    PHOENIX_PRELUDE_DIR="${PROJECT_SOURCE_DIR}/include/dsl/prelude"
    PHOENIX_FIXTURES_DIR="${PROJECT_SOURCE_DIR}/tests/dsl/parser"
    PHOENIX_KERNELS_DIR="${PROJECT_SOURCE_DIR}/kernels/dsl"
    PHOENIX_TEST_DIR="${CMAKE_BINARY_DIR}/dsl_parser_test"
    PHOENIX_SPIKE_REF_CU="${_dsl_gen_dir}/parser_ref_gp_scalar_generated.cu"
)

set_target_properties(PHOENIX_dsl_parser_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

target_link_libraries(PHOENIX_dsl_parser_test PRIVATE
    phoenix_dsl_parser
)

# The CUDA device round-trips (NVRTC + cuLaunchKernel) need the toolkit, the
# moved-out CUDA JIT compiler and the arch-tagged-thrust ABI fix. A Vulkan-only
# build still builds the test: the unit checks run, the round-trips are skipped
# (the test main guards them with PHOENIX_BACKEND_CUDA).
if(PHOENIX_BACKEND_CUDA)
    find_package(CUDAToolkit REQUIRED)
    # CUDAToolkit_INCLUDE_DIRS is a `;`-list (CUDA >= 13 adds include/cccl), which
    # would split the preprocessor macro; use only the primary include directory.
    list(GET CUDAToolkit_INCLUDE_DIRS 0 _phoenix_cuda_include)
    target_compile_definitions(PHOENIX_dsl_parser_test PRIVATE
        PHOENIX_BACKEND_CUDA
        PHOENIX_CUDA_INCLUDE="${_phoenix_cuda_include}"
    )
    target_sources(PHOENIX_dsl_parser_test PRIVATE
        "${PROJECT_SOURCE_DIR}/source/backend/cuda/jit_compiler.cpp"
    )
    target_link_libraries(PHOENIX_dsl_parser_test PRIVATE
        CUDA::cudart
        CUDA::cuda_driver
        CUDA::nvrtc
    )
endif()

add_dependencies(PHOENIX_dsl_parser_test PHOENIX_dsl_parser_ref_emit)

set(_dsl_runtime_dir "${RUNTIME_DIR}/dsl")
set_target_properties(PHOENIX_dsl_parser_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_dsl_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_dsl_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_dsl_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_dsl_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_dsl_runtime_dir}"
)

endif() # PHOENIX_DSL AND ENABLE_TESTS
