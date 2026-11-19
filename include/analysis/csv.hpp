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
 * @param[in] s [const std::string&] Label or path component to sanitise.
 * @return [std::string] Copy with the ImGui suffix removed and every character outside [A-Za-z0-9+._-] replaced by '_'.
 * @note Mirrors Gui::sanitiseFileComponent; the two must stay byte-identical.
 */
std::string sanitiseFileComponent( const std::string& s );

/**
 * @brief Appends a numeric suffix until the candidate path is free.
 * @param[in] dir [const std::string&] Directory that receives the file.
 * @param[in] fname [const std::string&] Preferred file name, optionally with an extension.
 * @return [std::string] "dir/fname", or "dir/stem_N.ext" with the smallest N >= 2 for which the path does not exist.
 * @note Mirrors Gui::uniqueExportPath; the two must stay byte-identical.
 */
std::string uniqueExportPath( const std::string& dir, const std::string& fname );

/**
 * @brief Writes @p header and one CSV line per entry of @p rows, quoting per RFC 4180.
 * @param[in] path [const std::string&] Destination file, truncated if it exists.
 * @param[in] header [const std::vector<std::string>&] Column names written as the first line; omitted when empty.
 * @param[in] rows [const std::vector<std::vector<std::string>>&] Row cells; every row is written as given, with no padding to the header width.
 * @return [bool] false when @p path cannot be opened.
 * @note Mirrors Gui::writeCsvFile; the two must stay byte-identical.
 */
bool writeCsvFile( const std::string& path,
                   const std::vector<std::string>& header,
                   const std::vector<std::vector<std::string>>& rows );

}
