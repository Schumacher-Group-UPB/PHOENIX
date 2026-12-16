if(PHOENIX_BACKEND_CUDA)
    # Let -T cuda=<version> (Visual Studio generator) or an explicit
    # -DCMAKE_CUDA_COMPILER select the toolkit. Only fall back to PATH
    # discovery when neither did: forcing PATH's nvcc here would silently
    # ignore -T cuda=13.x on machines that also have an older toolkit first
    # on PATH (the VS generator overrides the cache entry later, but the
    # intent must stay explicit).
    if(NOT CMAKE_CUDA_COMPILER AND NOT CMAKE_GENERATOR_TOOLSET MATCHES "^cuda=")
        find_program(NVCC_EXECUTABLE nvcc)
        if(NOT NVCC_EXECUTABLE)
            message(FATAL_ERROR "PHOENIX_BACKEND_CUDA=ON but nvcc not found")
        endif()

        set(CMAKE_CUDA_COMPILER "${NVCC_EXECUTABLE}" CACHE FILEPATH "" FORCE)
    endif()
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
    # nvcc forwards -Xcompiler arguments verbatim to the host compiler, so each
    # flag must be guarded by the host compiler id: gcc reads `/openmp` as an
    # input file and dies with "cannot specify '-o' with '-c' ... multiple files".
    target_compile_options(${EXE_NAME} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:$<$<CXX_COMPILER_ID:MSVC>:-Xcompiler=/openmp>>
        $<$<COMPILE_LANGUAGE:CUDA>:$<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=-fopenmp>>
    )
endif()
target_compile_options(${EXE_NAME} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:$<$<CXX_COMPILER_ID:MSVC>:/openmp>>
    $<$<COMPILE_LANGUAGE:CXX>:$<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fopenmp>>
)

if(PHOENIX_BACKEND_CUDA)
    find_package(CUDAToolkit REQUIRED)
    # cudart is linked STATICALLY: nvcc's per-TU fat-binary registration
    # (__cudaRegisterFatBinary) runs at static-init time, before main, so a
    # delay-loaded cudart would abort the process before we could probe. Static
    # cudart has no load-time DLL and keeps the CUDA toolkit optional.
    target_link_libraries(${EXE_NAME} PRIVATE CUDA::cudart_static CUDA::cufft CUDA::curand)
    if(TARGET CUDA::cudadevrt)
        target_link_libraries(${EXE_NAME} PRIVATE CUDA::cudadevrt)
    endif()
    target_link_libraries(${EXE_NAME} PRIVATE CUDA::nvrtc CUDA::cuda_driver)

    # Windows: make the CUDA runtime an optional, delay-loaded dependency so the
    # binary STARTS on a machine without CUDA. The device seam and the dispatcher
    # factory probe at runtime (see backend/cuda/cuda_availability.cpp) and either
    # fall back to Vulkan or report a clean error instead of a load-time crash.
    # The DLL names come from the linked CUDA::* targets, so they always match the
    # toolkit the binary was built against.
    if(WIN32)
        # The imported targets expose the .lib, not the DLL, so resolve the real
        # DLL names from the toolkit. CUDA 12.x keeps them in <toolkit>/bin;
        # CUDA 13+ moved them to <toolkit>/bin/x64.
        set(PHOENIX_CUDA_DLL_SEARCH_DIRS "${CUDAToolkit_BIN_DIR}")
        if(EXISTS "${CUDAToolkit_BIN_DIR}/x64")
            list(APPEND PHOENIX_CUDA_DLL_SEARCH_DIRS "${CUDAToolkit_BIN_DIR}/x64")
        endif()

        function(phoenix_cuda_dll_name out_var pattern)
            foreach(_dir IN LISTS PHOENIX_CUDA_DLL_SEARCH_DIRS)
                file(GLOB _hits "${_dir}/${pattern}")
                foreach(_hit IN LISTS _hits)
                    get_filename_component(_name "${_hit}" NAME)
                    # Skip the '.alt' variants (e.g. nvrtc64_120_0.alt.dll).
                    if(NOT _name MATCHES "\\.alt\\.")
                        set(${out_var} "${_name}" PARENT_SCOPE)
                        return()
                    endif()
                endforeach()
            endforeach()
            set(${out_var} "" PARENT_SCOPE)
        endfunction()

        # cudart is static (above), so only the toolkit DLLs actually touched at
        # runtime are delay-loaded. curand is device-header-only in PHOENIX (no
        # host curand_* calls), so it is not an import either.
        phoenix_cuda_dll_name(_cufft_dll "cufft64_*.dll")
        phoenix_cuda_dll_name(_nvrtc_dll "nvrtc64_*.dll")

        if(NOT _cufft_dll OR NOT _nvrtc_dll)
            message(FATAL_ERROR
                "PHOENIX: could not locate the CUDA toolkit DLLs under "
                "'${CUDAToolkit_BIN_DIR}' or its 'x64' subdirectory.\n"
                "  cuFFT: '${_cufft_dll}'\n"
                "  NVRTC: '${_nvrtc_dll}'\n"
                "The CUDA toolkit installation appears incomplete; install its "
                "runtime components or point CMAKE_CUDA_COMPILER_TOOLKIT_ROOT at "
                "a complete toolkit.")
        endif()

        target_link_options(${EXE_NAME} PRIVATE
            "/DELAYLOAD:${_cufft_dll}"
            "/DELAYLOAD:${_nvrtc_dll}"
            # The driver (nvcuda.dll) is delay-loaded too so the binary starts
            # even on a machine with no NVIDIA driver at all.
            "/DELAYLOAD:nvcuda.dll"
        )
        target_link_libraries(${EXE_NAME} PRIVATE delayimp)
        target_compile_definitions(${EXE_NAME} PRIVATE
            PHOENIX_CUDA_DLL_CUFFT="${_cufft_dll}"
            PHOENIX_CUDA_DLL_NVRTC="${_nvrtc_dll}"
            PHOENIX_CUDA_DLL_DRIVER="nvcuda.dll"
        )
        message(STATUS "PHOENIX: CUDA toolkit DLLs delay-loaded: ${_cufft_dll}, ${_nvrtc_dll}, nvcuda.dll")
    endif()

    # Build-time toolkit root. The runtime uses it to load the matching DLLs
    # (CUDA 13 moved them to bin/x64) and the JIT uses it for NVRTC headers and
    # nvdisasm, instead of trusting whichever toolkit CUDA_PATH happens to name.
    if(CMAKE_CUDA_COMPILER_TOOLKIT_ROOT)
        set(_cuda_toolkit_root "${CMAKE_CUDA_COMPILER_TOOLKIT_ROOT}")
    else()
        get_filename_component(_cuda_toolkit_root "${CUDAToolkit_BIN_DIR}" DIRECTORY)
    endif()
    set(_cuda_generated_dir "${CMAKE_BINARY_DIR}/generated")
    file(MAKE_DIRECTORY "${_cuda_generated_dir}")
    file(WRITE "${_cuda_generated_dir}/cuda_toolkit_path.hpp"
        "// Generated by cmake/target_gpu.cmake -- do not edit.\n"
        "#pragma once\n"
        "#define PHOENIX_CUDA_TOOLKIT_ROOT R\"PHX(${_cuda_toolkit_root})PHX\"\n")
    target_include_directories(${EXE_NAME} PRIVATE "${_cuda_generated_dir}")

    message(STATUS "PHOENIX: CUDA toolkit ${CUDAToolkit_VERSION} at ${_cuda_toolkit_root}")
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
