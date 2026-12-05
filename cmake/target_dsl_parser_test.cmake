if(ENABLE_TESTS)

set(_dsl_gen_dir    "${CMAKE_BINARY_DIR}/dsl")
set(_prelude_slang  "${PROJECT_SOURCE_DIR}/include/dsl/prelude/complex.slang")
set(_spike_slang    "${PROJECT_SOURCE_DIR}/tests/dsl/spike/gp_scalar.slang")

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

add_executable(PHOENIX_dsl_parser_test
    "${PROJECT_SOURCE_DIR}/tests/dsl/parser/parser_test_main.cpp"
    "${PROJECT_SOURCE_DIR}/tests/dsl/parser/parser_unit_tests.cpp"
    "${PROJECT_SOURCE_DIR}/tests/dsl/parser/parser_roundtrip_tests.cpp"
    "${PROJECT_SOURCE_DIR}/tests/dsl/parser/parser_halo_tests.cpp"
    "${PROJECT_SOURCE_DIR}/tests/dsl/parser/parser_fused_tests.cpp"
    "${PROJECT_SOURCE_DIR}/tests/dsl/parser/parser_prelude_tests.cpp"
    "${PROJECT_SOURCE_DIR}/tests/dsl/parser/parser_envelope_tests.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/envelope.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/envelope_layers.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/envelope_evaluate.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/envelope_expression.cpp"
    "${PROJECT_SOURCE_DIR}/source/analysis/observable_expr.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/envelope_compute.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/active_system.cpp"
    "${PROJECT_SOURCE_DIR}/tests/dsl/parser/test_device.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/system_parser.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/system_parser_declarations.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/system_parser_validate.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/parser_text.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/parser_expression.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/parser_attributes.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/builtin_scalars.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/kernel_binding.cpp"
    "${PROJECT_SOURCE_DIR}/source/backend/kernel_key.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print_progress.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print_text.cpp"
)

target_include_directories(PHOENIX_dsl_parser_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
    "${CMAKE_BINARY_DIR}/system"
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

if(PHOENIX_BACKEND_CUDA)
    find_package(CUDAToolkit REQUIRED)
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

if(PHOENIX_BACKEND_VULKAN)
    target_sources(PHOENIX_dsl_parser_test PRIVATE
        "${PROJECT_SOURCE_DIR}/source/backend/vulkan/vk_context.cpp"
        "${PROJECT_SOURCE_DIR}/source/backend/vulkan/vk_vma_impl.cpp"
        "${PROJECT_SOURCE_DIR}/source/backend/vulkan/vk_allocation_registry.cpp"
        "${PROJECT_SOURCE_DIR}/source/backend/vulkan/buffer_vulkan.cpp"
        "${PROJECT_SOURCE_DIR}/source/backend/vulkan/vk_kernel_layout.cpp"
        "${PROJECT_SOURCE_DIR}/source/backend/vulkan/vk_kernel_program.cpp"
        "${PROJECT_SOURCE_DIR}/source/backend/buffer.cpp"
        "${PROJECT_SOURCE_DIR}/source/misc/commandline_io.cpp"
    )
    target_link_libraries(PHOENIX_dsl_parser_test PRIVATE
        PHOENIX::vulkan_deps
        nlohmann_json::nlohmann_json
    )
    add_prettycmd_definitions(PHOENIX_dsl_parser_test)
    add_dependencies(PHOENIX_dsl_parser_test slangc)
    if(MSVC)
        target_compile_options(PHOENIX_dsl_parser_test PRIVATE /EHsc /Zc:preprocessor)
    endif()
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

endif()
