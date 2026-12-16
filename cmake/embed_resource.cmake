function(phoenix_embed_resource INPUT OUTPUT SYMBOL)
    if(NOT EXISTS "${INPUT}")
        message(FATAL_ERROR
            "phoenix_embed_resource: input file not found: ${INPUT}")
    endif()

    file(READ "${INPUT}" hex_data HEX)

    # "0011aabb.." -> "0x00, 0x11, 0xaa, 0xbb, .." in a single regex pass. The
    # old per-byte foreach cost ~23 s of configure time for the ~420 KB icon
    # font; the regex pass plus the wrap below take well under a second.
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1, " pairs "${hex_data}")

    # Wrap the byte list at 8 bytes per line. CMake's regex engine only supports
    # backreferences \1..\9, hence 8 capture groups (16 hex digits).
    string(REGEX REPLACE
        "(0x[0-9a-f][0-9a-f], )(0x[0-9a-f][0-9a-f], )(0x[0-9a-f][0-9a-f], )(0x[0-9a-f][0-9a-f], )(0x[0-9a-f][0-9a-f], )(0x[0-9a-f][0-9a-f], )(0x[0-9a-f][0-9a-f], )(0x[0-9a-f][0-9a-f], )"
        "\\1\\2\\3\\4\\5\\6\\7\\8\n  " body "${pairs}")
    # Drop the trailing space the wrap leaves before each newline.
    string(REPLACE ", \n" ",\n" body "${body}")

    # The bytes are emitted as a constexpr array (placed in .rdata) and exposed
    # through a vector built once at startup. Brace-initialising a large
    # std::vector directly makes MSVC emit per-byte initialisation code, which
    # cost ~3 MB of .text for the ~420 KB icon font; the array keeps it at
    # ~420 KB of .rdata. The vector preserves the .data()/.size() interface the
    # existing consumers use.
    set(content
"#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace PHOENIX::Misc::Resources {

inline constexpr std::uint8_t ${SYMBOL}_data[] = {
  ${body}};
inline constexpr std::size_t ${SYMBOL}_size = sizeof( ${SYMBOL}_data );

inline std::vector<std::uint8_t> ${SYMBOL}( ${SYMBOL}_data,
                                            ${SYMBOL}_data + ${SYMBOL}_size );

} // namespace PHOENIX::Misc::Resources
")

    set(out_path "${CMAKE_BINARY_DIR}/generated/${OUTPUT}")
    get_filename_component(out_dir "${out_path}" DIRECTORY)
    file(MAKE_DIRECTORY "${out_dir}")

    set(existing "")
    if(EXISTS "${out_path}")
        file(READ "${out_path}" existing)
    endif()
    if(NOT "${content}" STREQUAL "${existing}")
        file(WRITE "${out_path}" "${content}")
    endif()

    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${INPUT}")
endfunction()
