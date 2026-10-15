#pragma once

/**
 * @file units.hpp
 * @brief SI unit grammar, scaling and quantity parsing for CLI/config input.
 *
 * The unit grammar and the standard SI table are HARDCODED here; a system file
 * may select a different base (internal) unit per dimension and may define
 * custom units through its `-- Units --` section. Every conversion is expressed
 * through SI base units (metre, second, kilogram, joule, coulomb, kelvin,
 * radian), so a value written with any recognised unit can be re-expressed in
 * the run's internal unit for its dimension.
 *
 * The solver stores each physical quantity in its own internal (base) unit. For
 * a length that base is `mum`, for a time `ps`, etc. — but the module does not
 * assume that: the base is whatever the active system declares (or the SI
 * default when it declares nothing). A bare number is read as already being in
 * the base / declared unit; a suffixed number is scaled from its unit to the
 * base.
 */

#include <array>
#include <optional>
#include <string>
#include <vector>

namespace PHOENIX::Units {

/**
 * @brief The independent SI dimensions the grammar understands.
 *
 * Energy is treated as an independent dimension (pivoted on the joule) rather
 * than derived from mass/length/time, so systems can name `eV` directly.
 */
enum class Dim { Length = 0, Time, Mass, Energy, Charge, Temperature, Angle };

/** @brief Number of independent dimensions. */
inline constexpr int kDimCount = 7;

/** @brief Lower-case name of a dimension (`-- Units --` left-hand side). */
const char* dimensionName( Dim d );
/** @brief Resolve a dimension name (case-insensitive). False when unknown. */
bool dimensionFromName( const std::string& name, Dim& out );

/** @brief A vector of integer exponents, one per independent dimension. */
struct DimVec {
    std::array<int, kDimCount> e{}; ///< exponents, index by Dim

    bool operator==( const DimVec& other ) const { return e == other.e; }
    bool operator!=( const DimVec& other ) const { return !( *this == other ); }

    /** @brief True when every exponent is zero. */
    bool dimensionless() const;
    /** @brief Human-readable form, e.g. "length^2*time^-1" ("1" when dimensionless). */
    std::string toString() const;
};

/**
 * @brief A unit expression: its dimensions and the factor to SI base units.
 *
 * `siFactor` is the multiplier that converts a value expressed in this unit to
 * the SI base unit of each dimension (e.g. `mum` -> 1e-6, `ps` -> 1e-12,
 * `eV*mum^2` -> 1.602176634e-19 * 1e-12). Compound expressions multiply the
 * factors of their terms.
 */
struct UnitExpr {
    DimVec      dims;       ///< Dimension exponents.
    double      siFactor = 1.0; ///< value_in_unit * siFactor = value_in_SI_base
    std::string text;       ///< The expression as written (or the unit name).

    bool operator==( const UnitExpr& other ) const {
        return dims == other.dims && siFactor == other.siFactor;
    }
    /** @brief Human-readable form ("1" for dimensionless). */
    std::string toString() const { return text.empty() ? dims.toString() : text; }
};

/** @brief Record of one parsed quantity, for logging the conversion. */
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
 * @brief The run's unit table: a standard SI set plus per-dimension base units
 *        and any custom units declared by the active system.
 */
class UnitSystem {
   public:
    /** @brief Build the standard SI table with SI base units. */
    UnitSystem();

    /**
     * @brief Set the internal/base unit for a dimension.
     * @param dimension  dimension name (length/time/...).
     * @param unit       a recognised unit name of that dimension (e.g. "mum").
     */
    bool setBaseUnit( const std::string& dimension, const std::string& unit, std::string& err );

    /**
     * @brief Define a custom unit `name = factor * ref`.
     * @param ref  an existing unit expression (e.g. "mum", "eV*mum^2").
     */
    bool addCustomUnit( const std::string& name, double factor, const std::string& ref, std::string& err );

    /**
     * @brief Parse a unit expression ("mum", "eV*mum^2", "ps^-1", "1/mum^2").
     * @return nullopt + `err` set on an unknown token or malformed expression.
     */
    std::optional<UnitExpr> parse( const std::string& text, std::string& err ) const;

    /** @brief The base (internal) unit expression for a dimension. */
    const UnitExpr& baseExpr( Dim d ) const { return base_[(std::size_t)d]; }
    /** @brief The base unit's name for a dimension (e.g. "mum"). */
    const std::string& baseName( Dim d ) const { return base_[(std::size_t)d].text; }

    /** @brief Whether `name` is a recognised (standard or custom) unit token. */
    bool hasUnit( const std::string& name ) const;
    /** @brief Look up a single unit token by name; false when unknown. */
    bool unitExpr( const std::string& name, UnitExpr& out ) const { return lookup( name, out ); }

   private:
    // name -> unit expression (standard SI first, then custom overrides).
    std::vector<std::pair<std::string, UnitExpr>> table_;
    std::array<UnitExpr, (std::size_t)kDimCount>  base_;

    bool lookup( const std::string& name, UnitExpr& out ) const;
};

/**
 * @brief Parse `text` (a number with an optional unit suffix) into `expected`'s
 *        units.
 *
 * No suffix: the number is already in `expected`. With a suffix: the suffix's
 * dimensions must match `expected`'s; the result is scaled by
 * siFactor(suffix)/siFactor(expected). `conv` (when non-null) records the
 * conversion for logging. Returns false and fills `err` on failure (a non-number
 * or an unknown / mismatched unit) — trailing garbage is never silently dropped.
 */
bool parseQuantity( const UnitSystem& us, const std::string& text, const UnitExpr& expected,
                    double& out, std::string& err, Conversion* conv = nullptr );

/** @brief Compact number formatting for logs (trailing zeros trimmed). */
std::string formatNumber( double v );

} // namespace PHOENIX::Units
