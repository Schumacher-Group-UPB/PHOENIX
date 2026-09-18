# The main solver executable.
#
# Backend-neutral by construction: the sources are host C++ (solver, system, GUI,
# backend-neutral backend code), and the ONLY nvcc-compiled tree is
# source/backend/cuda/ when PHOENIX_BACKEND_CUDA=ON. A Vulkan-only build
# (-DPHOENIX_BACKEND_CUDA=OFF -DPHOENIX_BACKEND_VULKAN=ON) never enables the CUDA
# language and needs no CUDA toolkit at all.

# CUDA backend: discover nvcc and enable the CUDA language. Must run before
# add_executable (CMake needs the language registered to compile the .cu files).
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

    # Architecture flags
    if(ARCH STREQUAL "none")
        set_property(TARGET ${EXE_NAME} PROPERTY CUDA_ARCHITECTURES OFF)
    elseif(ARCH STREQUAL "all")
        set_property(TARGET ${EXE_NAME} PROPERTY CUDA_ARCHITECTURES 60;61;70;72;75;80;86;89;90;100;120)
    else()
        set_property(TARGET ${EXE_NAME} PROPERTY CUDA_ARCHITECTURES ${ARCH})
    endif()
endif()

find_package(OpenMP) # Windows...
target_link_libraries(${EXE_NAME} PRIVATE OpenMP::OpenMP_CXX)

if(PHOENIX_BACKEND_CUDA)
    # CUDA compile options (the nvcc-compiled backend/cuda tree).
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
endif()

# Host (CXX) compile options.
target_compile_options(${EXE_NAME} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:
        $<$<CXX_COMPILER_ID:MSVC>:/std:c++20>
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-std=c++20>
    >
)

# OpenMP for both language groups (host .cpp files use omp.h too).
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
    # The runtime JIT path (KernelRuntimeCUDA -> JitCompiler): NVRTC + driver API.
    # Linked here rather than through phoenix_dsl_parser so that library stays
    # host-only and a Vulkan-only build never touches the CUDA toolkit.
    target_link_libraries(${EXE_NAME} PRIVATE CUDA::nvrtc CUDA::cuda_driver)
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
# library (host-only: slang frontend, emitter, JitCache), expose the runtime
# toolchain via compile definitions, and add the build dir holding the embedded
# kernel sources (kernels/dsl/ -> dsl/kernels_gen.hpp).
target_link_libraries(${EXE_NAME} PRIVATE phoenix_dsl_parser)
target_include_directories(${EXE_NAME} PRIVATE "${CMAKE_BINARY_DIR}/dsl")
# Embedded built-in system definitions (systems/*.system -> system/systems_gen.hpp).
target_include_directories(${EXE_NAME} PRIVATE "${CMAKE_BINARY_DIR}/system")
target_compile_definitions(${EXE_NAME} PRIVATE
    PHOENIX_SLANGC="$<TARGET_FILE:slangc>"
    PHOENIX_PRELUDE_DIR="${PROJECT_SOURCE_DIR}/include/dsl/prelude"
)

if(PHOENIX_BACKEND_CUDA)
    # Mixed-compiler ABI fix: nvcc defines __CUDA_ARCH_LIST__ and therefore puts
    # thrust into an arch-tagged inline namespace (thrust::THRUST_200700_520_NS),
    # while the host compiler (cl.exe) does not, producing a different mangled
    # name for the same thrust type. Disabling thrust's ABI namespace uniformly
    # makes both compilers use plain `thrust::`.
    #
    # Type::complex is std::complex now (include/core/types.hpp), so the original
    # reason for this — keeping Type::complex mangling identical across the
    # .cpp/.cu boundary — is gone. It is kept because the CUDA backend still uses
    # thrust directly (rng_cuda's device_vector<curandState>). The defines only
    # reach nvcc-compiled TUs now, since no host TU pulls thrust any more.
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
# PHOENIX_BACKEND_CUDA is set only when the CUDA backend is configured in; the
# Vulkan backend adds PHOENIX_BACKEND_VULKAN via PHOENIX::vulkan_deps below.
if(PHOENIX_BACKEND_CUDA)
    target_compile_definitions(${EXE_NAME} PRIVATE PHOENIX_BACKEND_CUDA)
endif()

# PHOENIX::vulkan_deps carries PHOENIX_BACKEND_VULKAN plus the VULKAN_HPP_*/VMA_*
# configuration macros (cmake/vulkan.cmake). The dispatcher factory
# (source/backend/dispatcher_factory.cpp) must see it to construct
# DispatcherVulkan.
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
