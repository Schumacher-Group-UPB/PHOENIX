add_executable(${EXE_NAME} ${CPP_SOURCES} ${CPU_WRAPPERS})

target_compile_options(${EXE_NAME} PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-fopenmp -x c++ -funroll-loops -finline-limit=20000>
    $<$<CXX_COMPILER_ID:MSVC>:/openmp>
)
set_target_properties(${EXE_NAME} PROPERTIES CXX_STANDARD 23)

if(TUNE STREQUAL "native")
    target_compile_options(${EXE_NAME} PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-mtune=native -march=native>)
endif()

find_package(OpenMP REQUIRED)
target_link_libraries(${EXE_NAME} PRIVATE OpenMP::OpenMP_CXX)

find_package(FFTW QUIET COMPONENTS Float Double)
if(FFTW_FOUND)
    target_link_libraries(${EXE_NAME} PRIVATE FFTW::Float FFTW::Double)
else()
    message(WARNING "FFTW not found – cpu target will link successfully only if FFTW symbols are not required at run-time.")
    target_link_libraries(${EXE_NAME} PRIVATE fftw3f fftw3)
endif()

target_compile_definitions(${EXE_NAME} PRIVATE USE_CPU)

add_precision_definitions (${EXE_NAME})
add_prettycmd_definitions (${EXE_NAME})
add_numa                  (${EXE_NAME})
target_link_libraries     (${EXE_NAME} PRIVATE nlohmann_json::nlohmann_json)
enable_sfml               (${EXE_NAME})

set(cpu_runtime_dir "${RUNTIME_DIR}/cpu")
set_target_properties(${EXE_NAME} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${cpu_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${cpu_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${cpu_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${cpu_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${cpu_runtime_dir}"
)

target_compile_definitions(${EXE_NAME} PRIVATE PHOENIX_VERSION="${PHOENIX_VERSION}" GIT_COMMIT="${GIT_COMMIT}")

if(PHOENIX_DEV_BUILD)
    add_custom_command(TARGET ${EXE_NAME} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:${EXE_NAME}>
            "${cpu_runtime_dir}/${EXE_NAME}_development_${DEV_TIMESTAMP}${CMAKE_EXECUTABLE_SUFFIX}"
        VERBATIM
    )
endif()

add_dependencies(FinalMessage ${EXE_NAME})
