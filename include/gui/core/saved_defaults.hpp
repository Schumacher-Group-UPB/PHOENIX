#pragma once

/**
 * @file saved_defaults.hpp
 * @brief The baseline of "revert to saved default": a snapshot of every settable registry parameter.
 */

#include <map>
#include <string>

#include "system/parameter_registry.hpp"

namespace PHOENIX::Gui {

/**
 * @brief Snapshot of the registry values at the time a configuration was saved or launched, keyed by display name.
 * Covers every parameter that has a getter and a setter, runtime-editable or not, so a launch-only value can be reverted in the setup too.
 */
class SavedDefaults {
   public:
    /**
     * @brief Replaces the snapshot with the current values of every parameter that can be read and written.
     * @param[in,out] sys [SystemParameters&] Parameters to read.
     */
    void capture( SystemParameters& sys ) {
        values_.clear();
        for ( const auto& d : ParameterRegistry::all() )
            if ( d.get && d.set ) store( d, d.get( sys ) );
    }

    /**
     * @brief Records the saved value of one parameter, replacing an earlier one.
     * @param[in] d [const ParameterDescriptor&] Descriptor; one without a display name is ignored.
     * @param[in] value [const ParamValue&] Value to restore later.
     */
    void store( const ParameterDescriptor& d, const ParamValue& value ) {
        if ( d.display_name ) values_[d.display_name] = value;
    }

    /**
     * @brief Whether nothing was captured.
     * @return [bool] true when the snapshot is empty.
     */
    bool empty() const { return values_.empty(); }

    /**
     * @brief The saved value of a parameter.
     * @param[in] d [const ParameterDescriptor&] Descriptor to look up.
     * @return [const ParamValue*] The saved value, or nullptr when the parameter was not captured.
     */
    const ParamValue* find( const ParameterDescriptor& d ) const {
        if ( !d.display_name ) return nullptr;
        const auto it = values_.find( d.display_name );
        return it == values_.end() ? nullptr : &it->second;
    }

    /**
     * @brief Whether the current value of a parameter differs from its saved value.
     * @param[in,out] sys [SystemParameters&] Parameters to read.
     * @param[in] d [const ParameterDescriptor&] Descriptor to compare.
     * @return [bool] true when the parameter was captured and its value changed since.
     */
    bool differs( SystemParameters& sys, const ParameterDescriptor& d ) const {
        return d.get && differsFrom( d, d.get( sys ) );
    }

    /**
     * @brief Whether a value differs from the saved value of a parameter.
     * @param[in] d [const ParameterDescriptor&] Descriptor to compare.
     * @param[in] current [const ParamValue&] Value to compare with the saved one.
     * @return [bool] true when the parameter was captured and @p current prints differently.
     */
    bool differsFrom( const ParameterDescriptor& d, const ParamValue& current ) const {
        const ParamValue* saved = find( d );
        return saved && paramValueToString( *saved ) != paramValueToString( current );
    }

   private:
    std::map<std::string, ParamValue> values_; ///< Saved values by display name.
};

}
