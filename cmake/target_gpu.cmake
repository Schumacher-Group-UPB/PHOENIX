find_program(NVCC_EXECUTABLE nvcc)
if(NOT NVCC_EXECUTABLE)
    message(FATAL_ERROR "BUILD_ARCH=gpu but nvcc not found")
endif()

set(CMAKE_CUDA_COMPILER "${NVCC_EXECUTABLE}" CACHE FILEPATH "" FORCE)
enable_language(CUDA)

# Mixed-compiler target: CUDA_SOURCES (.cu) are compiled by nvcc, HOST_SOURCES
# (.cpp) by the host compiler, and everything is linked into one binary.
add_executable(${EXE_NAME} ${CUDA_SOURCES} ${HOST_SOURCES})

set_target_properties(${EXE_NAME} PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON)

# Architecture flags
if(ARCH STREQUAL "none")
    set_property(TARGET ${EXE_NAME} PROPERTY CUDA_ARCHITECTURES OFF)
elseif(ARCH STREQUAL "all")
    set_property(TARGET ${EXE_NAME} PROPERTY CUDA_ARCHITECTURES 60;61;70;72;75;80;86;89;90;100;120)
else()
    set_property(TARGET ${EXE_NAME} PROPERTY CUDA_ARCHITECTURES ${ARCH})
endif()

find_package(OpenMP) # Windows...
target_link_libraries(${EXE_NAME} PRIVATE OpenMP::OpenMP_CXX)

# CUDA compile options (nvcc-compiled sources).
target_compile_options(${EXE_NAME} PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
        -O3
        -std=c++20
        -rdc=true
        --expt-extended-lambda
        --expt-relaxed-constexpr
        $<$<CXX_COMPILER_ID:MSVC>:-Xcompiler=/std:c++20>
        # CUDA >= 13 ships CCCL headers that require the standard-conforming MSVC preprocessor
        $<$<CXX_COMPILER_ID:MSVC>:-Xcompiler=/Zc:preprocessor>
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=-std=c++20>
        -Wno-deprecated-gpu-targets
    >
)

# Host (CXX) compile options.
target_compile_options(${EXE_NAME} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:
        $<$<CXX_COMPILER_ID:MSVC>:/std:c++20>
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-std=c++20>
    >
)

# OpenMP for both language groups (host .cpp files use omp.h too).
target_compile_options(${EXE_NAME} PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/openmp>
    $<$<COMPILE_LANGUAGE:CXX>:$<$<CXX_COMPILER_ID:MSVC>:/openmp>>
)
target_compile_options(${EXE_NAME} PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>
    $<$<COMPILE_LANGUAGE:CXX>:$<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fopenmp>>
)

find_package(CUDAToolkit REQUIRED)
target_link_libraries(${EXE_NAME} PRIVATE CUDA::cudart CUDA::cufft CUDA::curand)
if(TARGET CUDA::cudadevrt)
    target_link_libraries(${EXE_NAME} PRIVATE CUDA::cudadevrt)
endif()

# Host-side FFTW (Compute::Host::FFT, GUI analysis) — provided by cmake/fftw.cmake.
target_link_libraries(${EXE_NAME} PRIVATE PHOENIX::fftw PHOENIX::fftwf)
if(NOT FFTW_FOUND)
    add_dependencies(${EXE_NAME} fftw3-build fftw3f-build)
endif()

add_prettycmd_definitions (${EXE_NAME})
target_link_libraries     (${EXE_NAME} PRIVATE nlohmann_json::nlohmann_json)
enable_sfml               (${EXE_NAME})

# The solver runs on JIT-compiled DSL kernels. Link the DSL parser + JitCompiler
# library (which brings CUDA::nvrtc + the driver API transitively), expose the
# runtime toolchain via compile definitions, and add the build dir holding the
# embedded kernel sources (kernels/dsl/ -> dsl/kernels_gen.hpp).
target_link_libraries(${EXE_NAME} PRIVATE phoenix_dsl_parser)
target_include_directories(${EXE_NAME} PRIVATE "${CMAKE_BINARY_DIR}/dsl")
target_compile_definitions(${EXE_NAME} PRIVATE
    PHOENIX_SLANGC="$<TARGET_FILE:slangc>"
    PHOENIX_PRELUDE_DIR="${PROJECT_SOURCE_DIR}/include/dsl/prelude"
)

# Mixed-compiler ABI fix: nvcc defines __CUDA_ARCH_LIST__ and therefore puts
# thrust into an arch-tagged inline namespace (thrust::THRUST_200700_520_NS),
# while the host compiler (cl.exe) does not, producing a different mangled
# name for the same thrust type. Disabling thrust's ABI namespace uniformly
# makes both compilers use plain `thrust::`.
#
# Type::complex is std::complex now (include/core/types.hpp), so the original
# reason for this — keeping Type::complex mangling identical across the .cpp/.cu
# boundary — is gone. It is kept because the CUDA backend still uses thrust
# directly (rng_cuda's device_vector<curandState>, the reduction type tags in
# backend/cuda/solver/dispatcher.cu). Drop it once those are gone too.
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

# Straight into bin/. The old bin/gpu/ split existed to separate the CPU and GPU
# builds; there has been no CPU backend since subplan 02. bin/dsl/ and bin/vulkan/
# still exist for the test executables, which are a different kind of artifact.
set(gpu_runtime_dir "${RUNTIME_DIR}")
set_target_properties(${EXE_NAME} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${gpu_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${gpu_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${gpu_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${gpu_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${gpu_runtime_dir}"
)

target_compile_definitions(${EXE_NAME} PRIVATE PHOENIX_VERSION="${PHOENIX_VERSION}" GIT_COMMIT="${GIT_COMMIT}")

# Compile-time backend activation: the backends linked into this binary.
# PHOENIX_BACKEND_CUDA is always set (BUILD_ARCH=gpu only); the Vulkan backend
# adds PHOENIX_BACKEND_VULKAN when it is configured in.
target_compile_definitions(${EXE_NAME} PRIVATE PHOENIX_BACKEND_CUDA)

# PHOENIX::vulkan_deps carries PHOENIX_BACKEND_VULKAN plus the VULKAN_HPP_*/VMA_*
# configuration macros (cmake/vulkan.cmake). nvcc-side sources see the macros
# too, which is harmless — no .cu includes a Vulkan header — and necessary, since
# source/backend/dispatcher_factory.cu is nvcc-compiled and must see
# PHOENIX_BACKEND_VULKAN to construct DispatcherVulkan.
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
