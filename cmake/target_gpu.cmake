if(PHOENIX_BACKEND_CUDA)
    find_program(NVCC_EXECUTABLE nvcc)
    if(NOT NVCC_EXECUTABLE)
        message(FATAL_ERROR "PHOENIX_BACKEND_CUDA=ON but nvcc not found")
    endif()

    set(CMAKE_CUDA_COMPILER "${NVCC_EXECUTABLE}" CACHE FILEPATH "" FORCE)
    enable_language(CUDA)
endif()

add_executable(${EXE_NAME} ${CUDA_SOURCES} ${HOST_SOURCES})

if(PHOENIX_BACKEND_CUDA)
    set_target_properties(${EXE_NAME} PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON)

    if(ARCH STREQUAL "none")
        set_property(TARGET ${EXE_NAME} PROPERTY CUDA_ARCHITECTURES OFF)
    elseif(ARCH STREQUAL "all")
        set_property(TARGET ${EXE_NAME} PROPERTY CUDA_ARCHITECTURES 60;61;70;72;75;80;86;89;90;100;120)
    else()
        set_property(TARGET ${EXE_NAME} PROPERTY CUDA_ARCHITECTURES ${ARCH})
    endif()
endif()

find_package(OpenMP)
target_link_libraries(${EXE_NAME} PRIVATE OpenMP::OpenMP_CXX)

if(PHOENIX_BACKEND_CUDA)
    target_compile_options(${EXE_NAME} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:
            -O3
            -std=c++20
            -rdc=true
            --expt-extended-lambda
            --expt-relaxed-constexpr
            $<$<CXX_COMPILER_ID:MSVC>:-Xcompiler=/std:c++20>
            $<$<CXX_COMPILER_ID:MSVC>:-Xcompiler=/Zc:preprocessor>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=-std=c++20>
            -Wno-deprecated-gpu-targets
        >
    )
endif()

target_compile_options(${EXE_NAME} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:
        $<$<CXX_COMPILER_ID:MSVC>:/std:c++20>
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-std=c++20>
    >
)

if(PHOENIX_BACKEND_CUDA)
    target_compile_options(${EXE_NAME} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/openmp>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>
    )
endif()
target_compile_options(${EXE_NAME} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:$<$<CXX_COMPILER_ID:MSVC>:/openmp>>
    $<$<COMPILE_LANGUAGE:CXX>:$<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fopenmp>>
)

if(PHOENIX_BACKEND_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(${EXE_NAME} PRIVATE CUDA::cudart CUDA::cufft CUDA::curand)
    if(TARGET CUDA::cudadevrt)
        target_link_libraries(${EXE_NAME} PRIVATE CUDA::cudadevrt)
    endif()
    target_link_libraries(${EXE_NAME} PRIVATE CUDA::nvrtc CUDA::cuda_driver)
endif()

target_link_libraries(${EXE_NAME} PRIVATE PHOENIX::fftw PHOENIX::fftwf)
if(NOT FFTW_FOUND)
    add_dependencies(${EXE_NAME} fftw3-build fftw3f-build)
endif()

add_prettycmd_definitions (${EXE_NAME})
target_link_libraries     (${EXE_NAME} PRIVATE nlohmann_json::nlohmann_json)
enable_sfml               (${EXE_NAME})

target_link_libraries(${EXE_NAME} PRIVATE phoenix_dsl_parser)
target_include_directories(${EXE_NAME} PRIVATE "${CMAKE_BINARY_DIR}/dsl")
target_include_directories(${EXE_NAME} PRIVATE "${CMAKE_BINARY_DIR}/system")
target_compile_definitions(${EXE_NAME} PRIVATE
    PHOENIX_SLANGC="$<TARGET_FILE:slangc>"
    PHOENIX_PRELUDE_DIR="${PROJECT_SOURCE_DIR}/include/dsl/prelude"
)

if(PHOENIX_BACKEND_CUDA)
    target_compile_definitions(${EXE_NAME} PRIVATE
        THRUST_DISABLE_ABI_NAMESPACE
        THRUST_IGNORE_ABI_NAMESPACE_ERROR
    )

    if(MSVC)
        set_target_properties(${EXE_NAME} PROPERTIES
            CUDA_STANDARD 20
            CUDA_STANDARD_REQUIRED YES
            CUDA_OPTIMIZATION_LEVEL "0"
        )
        target_compile_options(${EXE_NAME} PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-O0>
        )
    endif()
endif()

set(gpu_runtime_dir "${RUNTIME_DIR}")
set_target_properties(${EXE_NAME} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${gpu_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${gpu_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${gpu_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${gpu_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${gpu_runtime_dir}"
)

target_compile_definitions(${EXE_NAME} PRIVATE PHOENIX_VERSION="${PHOENIX_VERSION}" GIT_COMMIT="${GIT_COMMIT}")

if(PHOENIX_BACKEND_CUDA)
    target_compile_definitions(${EXE_NAME} PRIVATE PHOENIX_BACKEND_CUDA)
endif()

if(PHOENIX_BACKEND_VULKAN)
    target_link_libraries(${EXE_NAME} PRIVATE PHOENIX::vulkan_deps)
endif()

if(PHOENIX_DEV_BUILD)
    add_custom_command(TARGET ${EXE_NAME} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:${EXE_NAME}>
            "${gpu_runtime_dir}/${EXE_NAME}_development_${DEV_TIMESTAMP}${CMAKE_EXECUTABLE_SUFFIX}"
        VERBATIM
    )
endif()

add_dependencies(FinalMessage ${EXE_NAME})
