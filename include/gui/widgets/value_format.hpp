#pragma once

#ifdef SFML_RENDER

/**
 * @file value_format.hpp
 * @brief The GUI's one scheme for unit labels and number formatting.
 *
 * Axis and column labels read `Quantity (unit)` with the units below; readouts go through
 * formatValue() so the same quantity prints the same way in every window.
 */

#include <string>

namespace PHOENIX::Gui {

namespace Unit {

constexpr const char* kPs    = "ps";            ///< Picoseconds.
constexpr const char* kFs    = "fs";            ///< Femtoseconds.
constexpr const char* kPerPs = "1/ps";          ///< Frequency.
constexpr const char* kUm    = "\xC2\xB5m";     ///< Micrometres (UTF-8 micro sign).
constexpr const char* kPerUm = "1/\xC2\xB5m";   ///< Wave number.

/**
 * @brief Physical quantity of a displayed number; selects its unit and number format.
 */
enum class Kind {
    Time,       ///< Simulation time or timestep, in ps (below 0.1 ps shown in fs).
    Length,     ///< Position or size, in micrometres.
    Frequency,  ///< Temporal frequency, in 1/ps.
    WaveNumber, ///< Spatial frequency, in 1/micrometre.
    Amplitude,  ///< Wavefunction values and densities (no unit; scientific notation at extremes).
    Fraction,   ///< A ratio in [0, 1], shown as a percentage.
    Count,      ///< An integer count.
    Generic,    ///< A plain number with four significant digits.
};

}

/**
 * @brief The unit text of a quantity kind.
 * @param[in] kind [Unit::Kind] Quantity kind.
 * @return [const char*] The unit (for example "1/ps"), or an empty string when the kind has none.
 */
const char* unitOf( Unit::Kind kind );

/**
 * @brief Formats a number with the shared scheme of its kind.
 * Four significant digits; Amplitude and Generic values below 1e-3 or from 1e5 up switch to scientific
 * notation; a time below 0.1 ps is shown in fs; a fraction is a percentage.
 * @param[in] v [double] Value in the kind's base unit (ps, um, 1/ps, 1/um).
 * @param[in] kind [Unit::Kind] Quantity kind.
 * @param[in] with_unit [bool] Append the unit, separated by a space.
 * @return [std::string] The formatted text.
 */
std::string formatValue( double v, Unit::Kind kind, bool with_unit = true );

/**
 * @brief printf-style formatting of one number.
 * @param[in] v [double] Value to format.
 * @param[in] fmt [const char*] printf format with exactly one floating-point conversion.
 * @return [std::string] The formatted text, truncated at 63 characters.
 */
std::string formatNumber( double v, const char* fmt = "%.4g" );

/**
 * @brief Axis or column label `Quantity (unit)`.
 * @param[in] quantity [const char*] Quantity name, for example "Time".
 * @param[in] unit [const char*] Unit text; an empty or null unit yields just the quantity.
 * @return [std::string] The label.
 */
std::string axisLabel( const char* quantity, const char* unit );

/**
 * @brief Axis or column label `Quantity (unit)` with the unit of a quantity kind.
 * @param[in] quantity [const char*] Quantity name, for example "Frequency".
 * @param[in] kind [Unit::Kind] Quantity kind whose unit is appended.
 * @return [std::string] The label.
 */
std::string axisLabel( const char* quantity, Unit::Kind kind );

/**
 * @brief Typesets a unit expression for display.
 * `mum` becomes the micro sign + m, `*` becomes a middle dot and `^n` becomes superscript digits,
 * so `ps^-1`, `eV*mum^2` and `ps^-1*mum^2` read as ps⁻¹, eV·µm² and ps⁻¹·µm².
 * @param[in] unit [const std::string&] Unit as declared in the registry or the system document; may be empty.
 * @return [std::string] UTF-8 text for the unit column.
 */
std::string typesetUnit( const std::string& unit );

}

#endif
