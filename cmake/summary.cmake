string(TIMESTAMP BUILD_TIME "%Y-%m-%d %H:%M:%S")

# The compiled-in backend set, for the build summary. Mirrors
# BackendRegistry::all() (include/backend/backend.hpp): cuda behind
# PHOENIX_BACKEND_CUDA, vulkan behind PHOENIX_BACKEND_VULKAN. The first in the
# list is the runtime default; at least one must be enabled.
set(_SUMMARY_BACKENDS "")
if(PHOENIX_BACKEND_CUDA)
    list(APPEND _SUMMARY_BACKENDS "cuda")
endif()
if(PHOENIX_BACKEND_VULKAN)
    list(APPEND _SUMMARY_BACKENDS "vulkan")
endif()
string(JOIN ", " _SUMMARY_BACKENDS_STR ${_SUMMARY_BACKENDS})

add_custom_target(FinalMessage ALL
    COMMAND ${CMAKE_COMMAND} -E echo ""
    COMMAND ${CMAKE_COMMAND} -E echo "=============================================="
    COMMAND ${CMAKE_COMMAND} -E echo "==           PHOENIX BUILD SYSTEM           "
    COMMAND ${CMAKE_COMMAND} -E echo "=============================================="
    COMMAND ${CMAKE_COMMAND} -E echo "==  Version        : ${PHOENIX_VERSION}"
    COMMAND ${CMAKE_COMMAND} -E echo "==  Build Type     : $<CONFIG>"
    COMMAND ${CMAKE_COMMAND} -E echo "==  Backends       : ${_SUMMARY_BACKENDS_STR}"
    COMMAND ${CMAKE_COMMAND} -E echo "==  Output Path    : ${RUNTIME_DIR}"
    COMMAND ${CMAKE_COMMAND} -E echo "==  Built At       : ${BUILD_TIME}"
    COMMAND ${CMAKE_COMMAND} -E echo "=============================================="
    COMMAND ${CMAKE_COMMAND} -E echo ">> Summary:"
    COMMAND ${CMAKE_COMMAND} -E echo "   -  Precision       : host fp64, device runtime --precision"
    COMMAND ${CMAKE_COMMAND} -E echo "   -  GUI (SFML+ImGui): ${SFML} $<$<BOOL:${SFML_STATIC}>:[static]>"
    COMMAND ${CMAKE_COMMAND} -E echo "   -  Test targets    : ${ENABLE_TESTS}"
    COMMAND ${CMAKE_COMMAND} -E echo "Phoenix is now ready!"
    COMMENT "Final build summary"
)

# Conditionally add optional hints
if(NOT SFML)
    add_custom_command(TARGET FinalMessage PRE_BUILD
        COMMAND ${CMAKE_COMMAND} -E echo "     i  To enable SFML+ImGui GUI, use: -DSFML=ON")
endif()

if(NOT PRECISION STREQUAL "fp64")
    add_custom_command(TARGET FinalMessage PRE_BUILD
        COMMAND ${CMAKE_COMMAND} -E echo "     i  Device precision is runtime: pass --precision fp16|fp32|fp64 (default fp32; host is always fp64)")
endif()

if(NOT PHOENIX_BACKEND_VULKAN)
    add_custom_command(TARGET FinalMessage PRE_BUILD
        COMMAND ${CMAKE_COMMAND} -E echo "     i  To build the headless Vulkan compute backend, use: -DPHOENIX_BACKEND_VULKAN=ON")
endif()

if(NOT PHOENIX_DSL)
    add_custom_command(TARGET FinalMessage PRE_BUILD
        COMMAND ${CMAKE_COMMAND} -E echo "     i  To build the Slang DSL toolchain + prelude harness, use: -DPHOENIX_DSL=ON")
endif()

if(NOT ENABLE_TESTS)
    add_custom_command(TARGET FinalMessage PRE_BUILD
        COMMAND ${CMAKE_COMMAND} -E echo "     i  To build the verification executables (PHOENIX_dsl_parser_test, PHOENIX_vulkan_*), use: -DENABLE_TESTS=ON")
endif()
