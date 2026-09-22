function(phoenix_embed_resource INPUT OUTPUT SYMBOL)
    if(NOT EXISTS "${INPUT}")
        message(FATAL_ERROR
            "phoenix_embed_resource: input file not found: ${INPUT}")
    endif()

    file(READ "${INPUT}" hex_data HEX)
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," bytes "${hex_data}")
    string(REPLACE "," ";" byte_list "${bytes}")
    list(REMOVE_ITEM byte_list "")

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

    set(existing "")
    if(EXISTS "${out_path}")
        file(READ "${out_path}" existing)
    endif()
    if(NOT "${content}" STREQUAL "${existing}")
        file(WRITE "${out_path}" "${content}")
    endif()

    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${INPUT}")
endfunction()
