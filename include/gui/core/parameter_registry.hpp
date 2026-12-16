#pragma once

#ifdef SFML_RENDER

/**
 * @file parameter_registry.hpp
 * @brief GUI-side helpers over the shared ParameterRegistry.
 */

#include "gui/core/gui_context.hpp"
#include "system/parameter_registry.hpp"

namespace PHOENIX::Gui {

    using ::PHOENIX::ParameterDescriptor;
    using ::PHOENIX::ParamCategory;
    using ::PHOENIX::ParamType;
    using ::PHOENIX::ParamValue;
    using ::PHOENIX::categoryTitle;
    using ::PHOENIX::parseParamValue;
    using ::PHOENIX::paramValueToString;
    using ::PHOENIX::encodeDtSchedule;
    using ::PHOENIX::decodeDtSchedule;
    using ::PHOENIX::sortDtSchedule;
    using ::PHOENIX::ParameterRegistry::all;
    using ::PHOENIX::ParameterRegistry::findParameter;

/**
 * @brief Whether @p d is editable in the given context.
 *
 * Running allows only what can be applied to a live solver (`runtime_updatable`);
 * Setup allows anything the registry can write. `requires_restart` is vacuous
 * before there is anything to restart, and the documentation-only descriptors have
 * no setter, so `d.set != nullptr` already excludes them.
 * @param[in] d [const ParameterDescriptor&] Descriptor to test.
 * @param[in] c [ParamEditContext] Edit context, Running or Setup.
 * @return [bool] True when runtime-updatable (Running) or when a setter exists (Setup).
 * @note The six STRUCTURAL parameters have no setter on purpose: the Setup window
 * stages them as text rather than writing them into a live SystemParameters.
 */
inline bool editableIn( const ParameterDescriptor& d, ParamEditContext c ) {
    return c == ParamEditContext::Running ? d.runtime_updatable : d.set != nullptr;
}

}

#endif
