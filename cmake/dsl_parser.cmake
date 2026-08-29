# --- JIT/DSL phase: DSL parser + skeleton library ---
#
# phoenix_dsl_parser — host-only (no CUDA) static library: the hand-written
# DSL metadata parser, precision/substitution pass, per-backend skeleton
# assembly, kernel emitter and summation emitter, the shared slangc frontend and
# the disk cache. The CUDA tail of the JIT pipeline (JitCompiler: NVRTC +
# cuModuleLoadData) is NOT here — it lives in source/backend/cuda/jit_compiler.cpp
# and is linked only into CUDA consumers (cmake/target_gpu.cmake, the CUDA-gated
# tests). Consumed by the round-trip test (target_dsl_parser_test.cmake) and by
# the main solver. Built only when PHOENIX_DSL=ON; source/dsl/ is excluded from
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
    "${PROJECT_SOURCE_DIR}/source/dsl/slang_frontend.cpp"
    "${PROJECT_SOURCE_DIR}/source/dsl/jit_cache.cpp"
)

target_include_directories(phoenix_dsl_parser PUBLIC "${PROJECT_SOURCE_DIR}/include")
set_target_properties(phoenix_dsl_parser PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

endif() # PHOENIX_DSL
