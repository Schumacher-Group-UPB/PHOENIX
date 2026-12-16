#pragma once

/**
 * @file tool_locator.hpp
 * @brief Finding and running the external command-line tools of the JIT back ends.
 *
 * Shared by the slangc lookup and by both backends' disassembler lookups. The declarations use
 * only std types, so the nvcc-compiled CUDA runtime can call them.
 */

#include <string>
#include <vector>

namespace PHOENIX::Tool {

/**
 * @brief Whether @p path names an existing regular file.
 * @param[in] path [const std::string&] The candidate path; empty is never a file.
 * @return [bool] True for an existing regular file.
 */
bool isRegularFile( const std::string& path );

/**
 * @brief Splits PATH into its directory entries, in search order.
 * @return [std::vector<std::string>] The entries as written, possibly including empty ones; empty
 * when PATH is unset.
 */
std::vector<std::string> pathEntries();

/**
 * @brief Finds an executable by searching @p dirs in order and then PATH.
 * @param[in] name [const std::string&] The executable name without the platform suffix.
 * @param[in] dirs [const std::vector<std::string>&] Directories searched before PATH.
 * @return [std::string] The path of the first regular file named `<name><suffix>`, or an empty
 * string when none exists.
 */
std::string findExecutable( const std::string& name, const std::vector<std::string>& dirs );

/**
 * @brief Reads a whole file as text.
 * @param[in] path [const std::string&] The file to read.
 * @return [std::string] The contents; empty when the file cannot be opened.
 */
std::string readTextFile( const std::string& path );

/**
 * @brief Runs a disassembler command and returns the text it produced.
 * The command line is handed to the shell, prefixed with `call ` on Windows so a quoted
 * executable path survives cmd.exe.
 * @param[in] command [const std::string&] The full command line; it must write its result to @p output_path.
 * @param[in] output_path [const std::string&] The file the command writes.
 * @return [std::string] The file's contents, or an empty string when the command failed.
 */
std::string runToolToText( const std::string& command, const std::string& output_path );

}
