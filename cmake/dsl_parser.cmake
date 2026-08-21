# --- B234 JIT/DSL phase (subplan 13): DSL parser + skeleton library ---
#
# phoenix_dsl_parser — host-only (no CUDA) static library: the hand-written
# DSL metadata parser, precision/substitution pass, per-backend skeleton
# assembly, kernel emitter and summation emitter. Consumed by the subplan-13
# round-trip test (target_dsl_parser_test.cmake) and later by the main solver
# (subplan 15). Built only when PHOENIX_DSL=ON; source/dsl/ is excluded from
# the main source glob (sources.cmake), so ordinary solver builds never build
# or link it.

if(PHOENIX_DSL)

add_library(phoenix_dsl_parser STATIC
    "${PROJECT_SOURCE_DIR}/source/dsl/kernel_format.cpp"
    "${PROJECT_SOURCE_DIR}/source/dsl/parser.cpp"
    "${PROJECT_SOURCE_DIR}/source/dsl/substitution.cpp"
    "${PROJECT_SOURCE_DIR}/source/dsl/skeleton.cpp"
    "${PROJECT_SOURCE_DIR}/source/dsl/emitter.cpp"
    "${PROJECT_SOURCE_DIR}/source/dsl/summation_emitter.cpp"
    "${PROJECT_SOURCE_DIR}/source/dsl/jit_compiler.cpp"
    "${PROJECT_SOURCE_DIR}/source/dsl/jit_cache.cpp"
)

target_include_directories(phoenix_dsl_parser PUBLIC "${PROJECT_SOURCE_DIR}/include")
set_target_properties(phoenix_dsl_parser PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

# The JitCompiler drives the I1 pipeline (slangc -> CUDA C++ -> NVRTC -> PTX ->
# cuModuleLoadData), so the library links the NVRTC + driver-API libraries.
# Subplan 15: the main solver binary links phoenix_dsl_parser and gets these
# transitively.
find_package(CUDAToolkit REQUIRED)
target_link_libraries(phoenix_dsl_parser PUBLIC CUDA::nvrtc CUDA::cuda_driver)

endif() # PHOENIX_DSL
