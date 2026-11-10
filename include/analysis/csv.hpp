#pragma once

/**
 * @file csv.hpp
 * @brief GUI-independent CSV and path helpers for the analysis writers.
 */

#include <string>
#include <vector>

namespace PHOENIX::Analysis {

/**
 * @brief Makes @p s safe as one filename component and strips an ImGui "##id" suffix.
 * @param[in] s [const std::string&] TODO
 * @return [std::string] TODO
 * @note Mirrors Gui::sanitiseFileComponent; the two must stay byte-identical.
 */
std::string sanitiseFileComponent( const std::string& s );

/**
 * @brief Appends a numeric suffix until the candidate path is free.
 * @param[in] dir [const std::string&] TODO
 * @param[in] fname [const std::string&] TODO
 * @return [std::string] TODO
 * @note Mirrors Gui::uniqueExportPath; the two must stay byte-identical.
 */
std::string uniqueExportPath( const std::string& dir, const std::string& fname );

/**
 * @brief Writes @p header and one CSV line per entry of @p rows, quoting per RFC 4180.
 * @param[in] path [const std::string&] TODO
 * @param[in] header [const std::vector<std::string>&] TODO
 * @param[in] rows [const std::vector<std::vector<std::string>>&] TODO
 * @return [bool] false when @p path cannot be opened.
 * @note Mirrors Gui::writeCsvFile; the two must stay byte-identical.
 */
bool writeCsvFile( const std::string& path,
                   const std::vector<std::string>& header,
                   const std::vector<std::vector<std::string>>& rows );

}
