# phoenix_embed_resource(<input> <output-header-relative-path> <symbol>)
#
#   <input>   absolute or PROJECT_SOURCE_DIR-relative path to the binary file
#   <output>  path under ${CMAKE_BINARY_DIR}/generated/, e.g. "resources/logo_png.hpp"
#   <symbol>  C++ identifier, e.g. logo_png
#
# Emits a header matching the hand-written resources/font.hpp convention:
#
#   namespace PHOENIX::Misc::Resources {
#   inline std::vector<uint8_t> <symbol> = { 0x.., ... };
#   }
#
# The header is written at CONFIGURE time so the binary stays standalone (no
# runtime file dependency) while the source file remains the single source of
# truth. Regenerates when the input changes; the write is skipped when the
# content is already up to date, so a re-configure that does not touch the
# input does not force a rebuild of the translation units that include it.
function(phoenix_embed_resource INPUT OUTPUT SYMBOL)
    if(NOT EXISTS "${INPUT}")
        message(FATAL_ERROR
            "phoenix_embed_resource: input file not found: ${INPUT}")
    endif()

    file(READ "${INPUT}" hex_data HEX)
    # hex_data is one long lowercase hex string, e.g. "89504e47...".
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," bytes "${hex_data}")
    # Split into a CMake list (comma -> semicolon). The final comma leaves one
    # trailing empty element; drop it.
    string(REPLACE "," ";" byte_list "${bytes}")
    list(REMOVE_ITEM byte_list "")

    # Wrap 12 bytes per line to match resources/font.hpp (keeps editors and
    # MSVC's line-length limit happy). Note: CMake's string(REGEX) has no
    # support for {n,m} repetition, so the wrap is built in a loop instead.
    set(line "")
    set(body "")
    set(count 0)
    foreach(b IN LISTS byte_list)
        if(count GREATER 0)
            string(APPEND line " ")
        endif()
        string(APPEND line "${b},")
        math(EXPR count "${count} + 1")
        if(count EQUAL 12)
            string(APPEND body "${line}\n  ")
            set(line "")
            set(count 0)
        endif()
    endforeach()
    if(NOT line STREQUAL "")
        string(APPEND body "${line}\n  ")
    endif()

    set(content
"#pragma once
#include <vector>

namespace PHOENIX::Misc::Resources {

inline std::vector<uint8_t> ${SYMBOL} = {
  ${body}};

} // namespace PHOENIX::Misc::Resources
")

    set(out_path "${CMAKE_BINARY_DIR}/generated/${OUTPUT}")
    get_filename_component(out_dir "${out_path}" DIRECTORY)
    file(MAKE_DIRECTORY "${out_dir}")

    # Only write when the content actually changed: file(WRITE) always bumps the
    # file timestamp, which would invalidate every TU that includes the header
    # on every configure.
    set(existing "")
    if(EXISTS "${out_path}")
        file(READ "${out_path}" existing)
    endif()
    if(NOT "${content}" STREQUAL "${existing}")
        file(WRITE "${out_path}" "${content}")
    endif()

    # Editing the input (the PNG) must re-trigger a configure so the header is
    # regenerated — without this the "source of truth" property only holds for
    # the first configure.
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${INPUT}")
endfunction()
