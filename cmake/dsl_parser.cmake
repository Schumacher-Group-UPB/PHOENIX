add_library(phoenix_dsl_parser STATIC
    "${PROJECT_SOURCE_DIR}/source/dsl/kernel_format.cpp"
    "${PROJECT_SOURCE_DIR}/source/dsl/parser.cpp"
    "${PROJECT_SOURCE_DIR}/source/dsl/substitution.cpp"
    "${PROJECT_SOURCE_DIR}/source/dsl/skeleton.cpp"
    "${PROJECT_SOURCE_DIR}/source/dsl/emitter.cpp"
    "${PROJECT_SOURCE_DIR}/source/dsl/summation_emitter.cpp"
    "${PROJECT_SOURCE_DIR}/source/dsl/fused_emitter.cpp"
    "${PROJECT_SOURCE_DIR}/source/dsl/slang_frontend.cpp"
    "${PROJECT_SOURCE_DIR}/source/dsl/jit_cache.cpp"
)

target_include_directories(phoenix_dsl_parser PUBLIC "${PROJECT_SOURCE_DIR}/include")
set_target_properties(phoenix_dsl_parser PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)
