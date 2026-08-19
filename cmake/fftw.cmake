# ---------------------------------------------------------------------------
# FFTW availability for every PHOENIX build (CPU and GPU).
#
# Provides the imported targets
#   PHOENIX::fftw   (double precision,  fftw_*  / libfftw3)
#   PHOENIX::fftwf  (single precision,  fftwf_* / libfftw3f)
# and (for external consumers of the fallback build) the byproducts
#   PHOENIX_FFTW_INCLUDE_DIR  PHOENIX_FFTW_DOUBLE_LIB  PHOENIX_FFTW_FLOAT_LIB
#
# Resolution order:
#   1. find_package(FFTW) for a system installation (Linux/macOS/MSYS2).
#   2. Otherwise build FFTW 3.3.11 from the official tarball. The FFTW GitHub
#      repository is a *codelet generator* repo and cannot be built directly
#      (it requires OCaml), so we must download the release tarball, which
#      contains the generated code plus the experimental CMake build.
#
# FFTW's CMake build produces exactly one precision per configure step, so the
# tarball is configured twice (ENABLE_FLOAT=OFF / ON) as static libraries.
# ---------------------------------------------------------------------------

include(FetchContent)
include(ExternalProject)

set(PHOENIX_FFTW_VERSION "3.3.11")
set(PHOENIX_FFTW_URL "https://www.fftw.org/fftw-${PHOENIX_FFTW_VERSION}.tar.gz")
set(PHOENIX_FFTW_MD5 "40ec8d0447d03b8f01f8c90aa77bd16f")

# --- 1) system package -----------------------------------------------------
find_package(FFTW QUIET COMPONENTS Float Double)
if(FFTW_FOUND)
    add_library(PHOENIX::fftw INTERFACE IMPORTED)
    target_link_libraries(PHOENIX::fftw INTERFACE FFTW::Double)
    add_library(PHOENIX::fftwf INTERFACE IMPORTED)
    target_link_libraries(PHOENIX::fftwf INTERFACE FFTW::Float)
    return()
endif()

message(STATUS "FFTW ${PHOENIX_FFTW_VERSION} not found as a system package — building from the official tarball.")

# --- 2) download + extract the release tarball at configure time -----------
# Extraction happens here (not in ExternalProject) so the api/fftw3.h include
# path already exists when the imported targets are created.
set(_fftw_prefix "${CMAKE_BINARY_DIR}/fftw")
set(_fftw_tarball "${_fftw_prefix}/fftw-${PHOENIX_FFTW_VERSION}.tar.gz")
set(_fftw_src "${_fftw_prefix}/src/fftw-${PHOENIX_FFTW_VERSION}")

# A zero-byte tarball is a failed download; re-fetch instead of skipping.
set(_fftw_tarball_size 0)
if(EXISTS "${_fftw_tarball}")
    file(SIZE "${_fftw_tarball}" _fftw_tarball_size)
endif()
if(NOT EXISTS "${_fftw_tarball}" OR _fftw_tarball_size EQUAL 0)
    if(EXISTS "${_fftw_tarball}")
        file(REMOVE "${_fftw_tarball}")
    endif()
    file(DOWNLOAD
        "${PHOENIX_FFTW_URL}"
        "${_fftw_tarball}"
        EXPECTED_MD5 "${PHOENIX_FFTW_MD5}"
        STATUS _fftw_dl_status
        LOG _fftw_dl_log)
    list(GET _fftw_dl_status 0 _fftw_dl_code)
    if(NOT _fftw_dl_code EQUAL 0)
        message(FATAL_ERROR
            "FFTW tarball download failed (${_fftw_dl_status}).\n"
            "${_fftw_dl_log}")
    endif()
endif()

if(NOT EXISTS "${_fftw_src}/api/fftw3.h")
    file(MAKE_DIRECTORY "${_fftw_prefix}/src")
    file(ARCHIVE_EXTRACT INPUT "${_fftw_tarball}" DESTINATION "${_fftw_prefix}/src")
endif()

# --- 3) two static builds (double + single precision) ----------------------
# The tarball is installed into a fixed prefix (${_fftw_prefix}/install) so the
# library paths are identical regardless of the generator's build configuration.
# Multi-config generators (Visual Studio) otherwise drop the .lib into a
# per-config subdirectory, which imported targets cannot reference.
set(_fftw_install_prefix "${_fftw_prefix}/install")
set(_fftw_common_args
    -DBUILD_SHARED_LIBS=OFF
    -DBUILD_TESTS=OFF
    -DDISABLE_FORTRAN=ON
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_INSTALL_PREFIX=${_fftw_install_prefix}
    # The FFTW tarball declares a pre-3.5 cmake_minimum_required; CMake >= 4
    # removed compatibility below 3.5, so force a floor for policy purposes.
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5
)

set(_fftw_double_build "${_fftw_prefix}/double-build")
set(_fftw_float_build  "${_fftw_prefix}/float-build")

set(PHOENIX_FFTW_DOUBLE_LIB "${_fftw_install_prefix}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}fftw3${CMAKE_STATIC_LIBRARY_SUFFIX}")
set(PHOENIX_FFTW_FLOAT_LIB  "${_fftw_install_prefix}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}fftw3f${CMAKE_STATIC_LIBRARY_SUFFIX}")
set(PHOENIX_FFTW_INCLUDE_DIR "${_fftw_src}/api")

ExternalProject_Add(fftw3-build
    DOWNLOAD_COMMAND ""
    SOURCE_DIR   "${_fftw_src}"
    BINARY_DIR   "${_fftw_double_build}"
    CMAKE_ARGS   ${_fftw_common_args} -DENABLE_FLOAT=OFF
    BUILD_BYPRODUCTS "${PHOENIX_FFTW_DOUBLE_LIB}"
    EXCLUDE_FROM_ALL TRUE
)

ExternalProject_Add(fftw3f-build
    DOWNLOAD_COMMAND ""
    SOURCE_DIR   "${_fftw_src}"
    BINARY_DIR   "${_fftw_float_build}"
    CMAKE_ARGS   ${_fftw_common_args} -DENABLE_FLOAT=ON
    BUILD_BYPRODUCTS "${PHOENIX_FFTW_FLOAT_LIB}"
    EXCLUDE_FROM_ALL TRUE
)

# --- 4) imported targets ----------------------------------------------------
add_library(PHOENIX::fftw STATIC IMPORTED GLOBAL)
set_target_properties(PHOENIX::fftw PROPERTIES
    IMPORTED_LOCATION "${PHOENIX_FFTW_DOUBLE_LIB}"
    INTERFACE_INCLUDE_DIRECTORIES "${PHOENIX_FFTW_INCLUDE_DIR}")

add_library(PHOENIX::fftwf STATIC IMPORTED GLOBAL)
set_target_properties(PHOENIX::fftwf PROPERTIES
    IMPORTED_LOCATION "${PHOENIX_FFTW_FLOAT_LIB}"
    INTERFACE_INCLUDE_DIRECTORIES "${PHOENIX_FFTW_INCLUDE_DIR}")
