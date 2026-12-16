# ---------------------------------------------------------------------------
# FontAwesome Free (solid) icon font
#
# The GUI icon glyphs live in the Private Use Area of this font (see
# include/gui/core/icons.hpp). The TTF is NOT committed to the repository: it is
# fetched once at configure time into the build tree and then embedded into the
# binary by phoenix_embed_resource(), so the executable stays self-contained and
# the repo ships no font.
#
# Pinned to the 6.5.2 tag - the FontAwesome version the icon codepoints in
# icons.hpp were taken from - and verified by SHA-256, so neither a moved ref
# nor a corrupt transfer can silently change the glyphs. To build without
# network access, point -DPHOENIX_FA_SOLID_TTF at an existing fa-solid-900.ttf.
# ---------------------------------------------------------------------------

set(PHOENIX_FA_VERSION "6.5.2")
set(PHOENIX_FA_SOLID_SHA256
    "b4990d0d0c5f5d38d62e936eea120674e584c7eea8dcee38a975c0cf9a37539b")
set(PHOENIX_FA_SOLID_URL
    "https://raw.githubusercontent.com/components/font-awesome/${PHOENIX_FA_VERSION}/webfonts/fa-solid-900.ttf")

set(PHOENIX_FA_SOLID_TTF
    "${CMAKE_BINARY_DIR}/downloads/fa-solid-900.ttf"
    CACHE FILEPATH
    "FontAwesome solid TTF embedded in the GUI binary (downloaded when missing)")

if(NOT EXISTS "${PHOENIX_FA_SOLID_TTF}")
    message(STATUS
        "PHOENIX: downloading FontAwesome ${PHOENIX_FA_VERSION} solid font")
    file(DOWNLOAD "${PHOENIX_FA_SOLID_URL}" "${PHOENIX_FA_SOLID_TTF}"
        EXPECTED_HASH SHA256=${PHOENIX_FA_SOLID_SHA256}
        TLS_VERIFY ON
        STATUS _fa_download_status)
    list(GET _fa_download_status 0 _fa_download_code)
    if(NOT _fa_download_code EQUAL 0)
        list(GET _fa_download_status 1 _fa_download_error)
        file(REMOVE "${PHOENIX_FA_SOLID_TTF}")
        message(FATAL_ERROR
            "PHOENIX: could not fetch the FontAwesome font.\n"
            "  URL:    ${PHOENIX_FA_SOLID_URL}\n"
            "  Target: ${PHOENIX_FA_SOLID_TTF}\n"
            "  Error:  ${_fa_download_error}\n"
            "Download fa-solid-900.ttf manually and reconfigure with "
            "-DPHOENIX_FA_SOLID_TTF=<path> to build offline.")
    endif()
endif()
