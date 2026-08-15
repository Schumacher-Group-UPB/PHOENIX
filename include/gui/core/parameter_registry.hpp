#pragma once

#ifdef SFML_RENDER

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
} // namespace PHOENIX::Gui

#endif // SFML_RENDER
