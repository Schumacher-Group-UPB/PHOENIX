find_program(DOXYGEN_EXECUTABLE doxygen)

if(DOXYGEN_EXECUTABLE)
    add_custom_target(
        docs
        COMMAND "${DOXYGEN_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/Doxyfile"
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
        COMMENT "Generating API documentation into build/doxygen"
        VERBATIM
    )
    message(STATUS "  docs target            : doxygen ${DOXYGEN_EXECUTABLE}")
else()
    message(STATUS "  docs target            : disabled (doxygen not found)")
endif()
