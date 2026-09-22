#pragma once

#ifdef SFML_RENDER

/**
 * @file parameter_registry.hpp
 * @brief GUI-side helpers over the shared ParameterRegistry.
 */

#include "gui/core/gui_context.hpp" // ParamEditContext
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
    using ::PHOENIX::ParameterRegistry::all;
    using ::PHOENIX::ParameterRegistry::findParameter;

/**
 * @brief Is this parameter editable in the given context?
 *
 * Running - only what can be applied to a live solver (`runtime_updatable`).
 * Setup   - anything the registry can actually write. `requires_restart` is
 *           vacuous before there is anything to restart, and the ~30
 *           documentation-only descriptors (envelope syntax, SI scalings,
 *           --benchmark, ...) have no setter, so `d.set != nullptr` already
 *           excludes them. The six STRUCTURAL parameters also have no setter,
 *           on purpose (see launch_runstring.hpp) — they are staged as text in
 *           the Setup window rather than written into a live SystemParameters.
 */
inline bool editableIn( const ParameterDescriptor& d, ParamEditContext c ) {
    return c == ParamEditContext::Running ? d.runtime_updatable : d.set != nullptr;
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
