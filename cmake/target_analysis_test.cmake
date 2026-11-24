if(ENABLE_TESTS)

file(GLOB PHOENIX_ANALYSIS_SOURCES CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/source/analysis/*.cpp")

add_executable(PHOENIX_analysis_test
    "${PROJECT_SOURCE_DIR}/tests/analysis/analysis_test.cpp"
    ${PHOENIX_ANALYSIS_SOURCES}
    "${PROJECT_SOURCE_DIR}/source/compute/host/fft.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/commandline_io.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print_progress.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print_text.cpp"
)

target_include_directories(PHOENIX_analysis_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
    "${CMAKE_BINARY_DIR}/system"
)

target_link_libraries(PHOENIX_analysis_test PRIVATE PHOENIX::fftw PHOENIX::fftwf)
if(TARGET fftw3-build)
    add_dependencies(PHOENIX_analysis_test fftw3-build fftw3f-build)
endif()

add_prettycmd_definitions(PHOENIX_analysis_test)

set_target_properties(PHOENIX_analysis_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)
if(MSVC)
    target_compile_options(PHOENIX_analysis_test PRIVATE /EHsc /Zc:preprocessor)
endif()

set(_analysis_test_dir "${RUNTIME_DIR}/analysis")
set_target_properties(PHOENIX_analysis_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_analysis_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_analysis_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_analysis_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_analysis_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_analysis_test_dir}"
)

endif()
