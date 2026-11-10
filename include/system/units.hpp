#pragma once

/**
 * @file units.hpp
 * @brief SI unit grammar, scaling and quantity parsing for CLI/config input.
 *
 * The SI table is hardcoded; a system may pick a different internal base unit per
 * dimension and declare custom units. A bare number is read in the base unit, a suffixed
 * number is scaled into it.
 */

#include <array>
#include <optional>
#include <string>
#include <vector>

namespace PHOENIX::Units {

/**
 * @brief The independent SI dimensions the grammar understands.
 * @note Energy is an independent dimension pivoted on the joule, not derived from
 * mass/length/time, so systems can name `eV` directly.
 */
enum class Dim { Length = 0, Time, Mass, Energy, Charge, Temperature, Angle };

inline constexpr int kDimCount = 7; ///< Number of independent dimensions.

/**
 * @brief Lower-case name of a dimension (`-- Units --` left-hand side).
 * @param[in] d [Dim] TODO
 * @return [const char*] TODO
 */
const char* dimensionName( Dim d );
/**
 * @brief Resolve a dimension name (case-insensitive). False when unknown.
 * @param[in] name [const std::string&] TODO
 * @param[in,out] out [Dim&] TODO
 * @return [bool] TODO
 */
bool dimensionFromName( const std::string& name, Dim& out );

/**
 * @brief A vector of integer exponents, one per independent dimension.
 */
struct DimVec {
    std::array<int, kDimCount> e{}; ///< exponents, index by Dim

    /**
     * @brief TODO
     * @param[in] other [const DimVec&] TODO
     * @return [bool] TODO
     */
    bool operator==( const DimVec& other ) const { return e == other.e; }
    /**
     * @brief TODO
     * @param[in] other [const DimVec&] TODO
     * @return [bool] TODO
     */
    bool operator!=( const DimVec& other ) const { return !( *this == other ); }

    /**
     * @brief True when every exponent is zero.
     * @return [bool] TODO
     */
    bool dimensionless() const;
    /**
     * @brief Formats the exponents as `length^2*time^-1`, or "1" when dimensionless.
     * @return [std::string] TODO
     */
    std::string toString() const;
};

/**
 * @brief A unit expression: its dimensions and the factor to SI base units.
 * @note `siFactor` converts a value in this unit to the SI base of each dimension and
 * compounds by multiplying the factors of the terms.
 */
struct UnitExpr {
    DimVec      dims;       ///< Dimension exponents.
    double      siFactor = 1.0; ///< value_in_unit * siFactor = value_in_SI_base
    std::string text;       ///< The expression as written (or the unit name).

    /**
     * @brief TODO
     * @param[in] other [const UnitExpr&] TODO
     * @return [bool] TODO
     */
    bool operator==( const UnitExpr& other ) const {
        return dims == other.dims && siFactor == other.siFactor;
    }
    /**
     * @brief Human-readable form ("1" for dimensionless).
     * @return [std::string] TODO
     */
    std::string toString() const { return text.empty() ? dims.toString() : text; }
};

/**
 * @brief Record of one parsed quantity, for logging the conversion.
 */
struct Conversion {
    bool        applied = false; ///< A unit suffix was present.
    std::string input;           ///< The original token.
    double      inputValue = 0.0;///< The numeric part as written.
    std::string unitText;        ///< The suffix as written.
    double      outputValue = 0.0;///< The value in `expected` units.
    std::string expectedText;    ///< The expected (base/declared) unit.
    double      factor = 1.0;    ///< siFactor(suffix) / siFactor(expected).
};

/**
 * @brief The run's unit table: standard SI units plus per-dimension base units and any
 * custom units the active system declares.
 */
class UnitSystem {
   public:
    /**
     * @brief Build the standard SI table with SI base units.
     * The base defaults take their factors from the table, so no factor literal is
     * written twice.
     */
    UnitSystem();

    /**
     * @brief Set the internal/base unit for a dimension.
     * @param[in] dimension [const std::string&] dimension name (length/time/...).
     * @param[in] unit [const std::string&] a recognised unit name of that dimension (e.g. "mum").
     * @param[in,out] err [std::string&] TODO
     * @return [bool] false with @p err set when the dimension or unit is unknown, or the
     *         unit does not have exactly that dimension.
     */
    bool setBaseUnit( const std::string& dimension, const std::string& unit, std::string& err );

    /**
     * @brief Defines `name = factor * ref`, replacing an existing token of that name.
     * @param[in] name [const std::string&] TODO
     * @param[in] factor [double] TODO
     * @param[in] ref [const std::string&] an existing unit expression (e.g. "mum", "eV*mum^2").
     * @param[in,out] err [std::string&] TODO
     * @return [bool] false with @p err set when @p name is empty or @p ref does not parse.
     */
    bool addCustomUnit( const std::string& name, double factor, const std::string& ref, std::string& err );

    /**
     * @brief Parse a unit expression ("mum", "eV*mum^2", "ps^-1", "1/mum^2").
     * A single known token short-circuits the expression grammar, which is the
     * common case.
     * @param[in] text [const std::string&] TODO
     * @param[in,out] err [std::string&] TODO
     * @return [std::optional<UnitExpr>] nullopt + `err` set on an unknown token or malformed expression.
     */
    std::optional<UnitExpr> parse( const std::string& text, std::string& err ) const;

    /**
     * @brief The base (internal) unit expression for a dimension.
     * @param[in] d [Dim] TODO
     * @return [const UnitExpr&] TODO
     */
    const UnitExpr& baseExpr( Dim d ) const { return base_[(std::size_t)d]; }
    /**
     * @brief The base unit's name for a dimension (e.g. "mum").
     * @param[in] d [Dim] TODO
     * @return [const std::string&] TODO
     */
    const std::string& baseName( Dim d ) const { return base_[(std::size_t)d].text; }

    /**
     * @brief True when @p name is a standard or custom unit token.
     * @param[in] name [const std::string&] TODO
     * @return [bool] TODO
     */
    bool hasUnit( const std::string& name ) const;
    /**
     * @brief Look up a single unit token by name; false when unknown.
     * @param[in] name [const std::string&] TODO
     * @param[in,out] out [UnitExpr&] TODO
     * @return [bool] TODO
     */
    bool unitExpr( const std::string& name, UnitExpr& out ) const { return lookup( name, out ); }

   private:
    std::vector<std::pair<std::string, UnitExpr>> table_; ///< TODO
    std::array<UnitExpr, (std::size_t)kDimCount>  base_; ///< TODO

    /**
     * @brief Resolve one name; a standard SI unit wins over a custom unit of the same name.
     * @param[in] name [const std::string&] TODO
     * @param[in,out] out [UnitExpr&] TODO
     * @return [bool] TODO
     */
    bool lookup( const std::string& name, UnitExpr& out ) const;
};

/**
 * @brief Parse `text` (a number with an optional unit suffix) into `expected`'s units.
 * Power-of-ten unit pairs take an exact path: the decimal point of the literal
 * magnitude is shifted by the difference of the two exponents and converted
 * once, so `0.02mm` is exactly 20 and not 19.999999999999996. Otherwise the
 * ratio is multiplied in long double and snapped to the shortest decimal within
 * a few ulps, because a factor like 0.0254 has no exact binary form while the
 * physical value (one inch) is a clean decimal.
 * @param[in] us [const UnitSystem&] TODO
 * @param[in] text [const std::string&] TODO
 * @param[in] expected [const UnitExpr&] TODO
 * @param[in,out] out [double&] TODO
 * @param[in,out] err [std::string&] Set on failure: a non-number, or an unknown or mismatched unit. Trailing
 * garbage is never silently dropped.
 * @param[in,out] conv [Conversion*] When non-null, records the conversion for logging.
 * @return [bool] TODO
 */
bool parseQuantity( const UnitSystem& us, const std::string& text, const UnitExpr& expected,
                    double& out, std::string& err, Conversion* conv = nullptr );

/**
 * @brief Compact number formatting for logs (trailing zeros trimmed).
 * @param[in] v [double] TODO
 * @return [std::string] TODO
 */
std::string formatNumber( double v );

}

