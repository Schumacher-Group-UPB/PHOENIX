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
 * @brief A time unit and the factor that converts picoseconds into it.
 */
struct TimeScale {
    double      factor; ///< Multiplier from ps to the unit.
    const char* unit;   ///< Unit text (UTF-8): fs, ps, ns, us (micro sign), ms or s.
};

/**
 * @brief The time unit that shows a duration with a magnitude of at least 1 where possible.
 * fs below 0.1 ps, ps up to 1e3 ps, then ns, us (micro sign), ms and s in steps of 1e3. Pass the larger of several
 * values to give them a common unit. The magnitude is rounded to the four significant digits that
 * formatTimeIn() prints before the unit is chosen, so a value just below a boundary reads "1 ns", never "1000 ps".
 * @param[in] ps [double] Duration in picoseconds; only its magnitude matters.
 * @return [TimeScale] Unit and conversion factor.
 */
TimeScale timeScaleFor( double ps );

/**
 * @brief Formats a time in picoseconds with a given unit: four significant digits, the unit appended on request.
 * @param[in] ps [double] Time in picoseconds.
 * @param[in] scale [const TimeScale&] Unit to express it in, from timeScaleFor().
 * @param[in] with_unit [bool] Append the unit, separated by a space.
 * @return [std::string] The formatted text, for example "17.39 ns".
 */
std::string formatTimeIn( double ps, const TimeScale& scale, bool with_unit = true );

/**
 * @brief Formats a progress `value / total` of times in picoseconds in one shared auto-scaled unit.
 * @param[in] value_ps [double] Elapsed time in picoseconds.
 * @param[in] total_ps [double] Total time in picoseconds; the larger magnitude of the two chooses the unit.
 * @return [std::string] For example "17.39 / 51.04 ns".
 */
std::string formatTimeProgress( double value_ps, double total_ps );

/**
 * @brief Formats a number with the shared scheme of its kind.
 * Four significant digits; Amplitude and Generic values below 1e-3 or from 1e5 up switch to scientific
 * notation; a time with its unit is auto-scaled (see timeScaleFor()) while a time without unit stays in ps
 * (fs below 0.1 ps); a fraction is a percentage.
 * @param[in] v [double] Value in the kind's base unit (ps, um, 1/ps, 1/um).
 * @param[in] kind [Unit::Kind] Quantity kind.
 * @param[in] with_unit [bool] Append the unit, separated by a space. A time is then converted to the unit
 *        timeScaleFor() picks; without it the bare number is in ps (fs below 0.1 ps).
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
