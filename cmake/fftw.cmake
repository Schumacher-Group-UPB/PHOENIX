# FFTW provides PHOENIX::fftw (double) + PHOENIX::fftwf (single). The FFTW GitHub
# repository is a codelet generator that requires OCaml and cannot be built
# directly, so when no system package is found the official release tarball is
# downloaded and built instead.

include(ExternalProject)

set(PHOENIX_FFTW_VERSION "3.3.11")
set(PHOENIX_FFTW_URL "https://www.fftw.org/fftw-${PHOENIX_FFTW_VERSION}.tar.gz")
set(PHOENIX_FFTW_MD5 "40ec8d0447d03b8f01f8c90aa77bd16f")

find_package(FFTW QUIET COMPONENTS Float Double)
if(FFTW_FOUND)
    add_library(PHOENIX::fftw INTERFACE IMPORTED)
    target_link_libraries(PHOENIX::fftw INTERFACE FFTW::Double)
    add_library(PHOENIX::fftwf INTERFACE IMPORTED)
    target_link_libraries(PHOENIX::fftwf INTERFACE FFTW::Float)
    return()
endif()

message(STATUS "FFTW ${PHOENIX_FFTW_VERSION} not found as a system package — building from the official tarball.")

set(_fftw_prefix "${CMAKE_BINARY_DIR}/fftw")
set(_fftw_tarball "${_fftw_prefix}/fftw-${PHOENIX_FFTW_VERSION}.tar.gz")
set(_fftw_src "${_fftw_prefix}/src/fftw-${PHOENIX_FFTW_VERSION}")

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

set(_fftw_install_prefix "${_fftw_prefix}/install")
set(_fftw_common_args
    -DBUILD_SHARED_LIBS=OFF
    -DBUILD_TESTS=OFF
    -DDISABLE_FORTRAN=ON
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_INSTALL_PREFIX=${_fftw_install_prefix}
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

# Both builds install into the same prefix, so they must not run in parallel:
# concurrent `file INSTALL` steps race on the shared headers and fail with
# "cannot set modification time on .../fftw3.f". Serialise them explicitly.
ExternalProject_Add(fftw3f-build
    DOWNLOAD_COMMAND ""
    SOURCE_DIR   "${_fftw_src}"
    BINARY_DIR   "${_fftw_float_build}"
    CMAKE_ARGS   ${_fftw_common_args} -DENABLE_FLOAT=ON
    BUILD_BYPRODUCTS "${PHOENIX_FFTW_FLOAT_LIB}"
    DEPENDS      fftw3-build
    EXCLUDE_FROM_ALL TRUE
)

add_library(PHOENIX::fftw STATIC IMPORTED GLOBAL)
set_target_properties(PHOENIX::fftw PROPERTIES
    IMPORTED_LOCATION "${PHOENIX_FFTW_DOUBLE_LIB}"
    INTERFACE_INCLUDE_DIRECTORIES "${PHOENIX_FFTW_INCLUDE_DIR}")

add_library(PHOENIX::fftwf STATIC IMPORTED GLOBAL)
set_target_properties(PHOENIX::fftwf PROPERTIES
    IMPORTED_LOCATION "${PHOENIX_FFTW_FLOAT_LIB}"
    INTERFACE_INCLUDE_DIRECTORIES "${PHOENIX_FFTW_INCLUDE_DIR}")
