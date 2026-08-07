#pragma once

#ifdef SFML_RENDER

#include <vector>
#include "system/system_parameters.hpp"

namespace PHOENIX::Gui {

enum class ParamCategory { Time, Physics, Solver, Output, Misc };

struct ParameterDescriptor {
    const char* cli_key;         // Canonical CLI key, e.g. "--gammaC"
    const char* display_name;    // Human-readable label
    const char* tooltip;         // Optional hover tooltip (nullptr = none)
    ParamCategory category;
    bool runtime_updatable;      // Can change during a running simulation?

    Type::real SystemParameters::KernelParameters::*kernel_member = nullptr;
    Type::real SystemParameters::*system_member = nullptr;

    // For CLI matching: space-separated aliases e.g. "gamma_C gammac gamma_c"
    const char* aliases = nullptr;
};

namespace ParameterRegistry {

inline const std::vector<ParameterDescriptor>& all() {
    using K = SystemParameters::KernelParameters;
    using S = SystemParameters;

    static const std::vector<ParameterDescriptor> registry = {

        // ---- Time Control ----
        { "--tstep", "dt",
          "Fixed timestep [ps]",
          ParamCategory::Time, true,
          &K::dt, nullptr, "dt" },

        { "--tmax", "t_max",
          "Maximum simulation time [ps]",
          ParamCategory::Time, true,
          nullptr, &S::t_max, "tend" },

        { "--outEvery", "Output every",
          "How often output matrices are written [ps]",
          ParamCategory::Time, true,
          nullptr, &S::output_every },

        // ---- Physics ----
        { "--gammaC", "Gamma C (\xce\xb3_c)",
          "Polariton decay rate [ps\xe2\x81\xbb\xc2\xb9], must be \xe2\x89\xa5 0",
          ParamCategory::Physics, true,
          &K::gamma_c, nullptr, "gamma_C gammac gamma_c" },

        { "--gammaR", "Gamma R (\xce\xb3_r)",
          "Reservoir decay rate [ps\xe2\x81\xbb\xc2\xb9], must be \xe2\x89\xa5 0",
          ParamCategory::Physics, true,
          &K::gamma_r, nullptr, "gamma_R gammar gamma_r" },

        { "--gc", "g_c",
          "Polariton-polariton interaction strength [ps\xe2\x81\xbb\xc2\xb9 \xce\xbcm\xc2\xb2], can be negative",
          ParamCategory::Physics, true,
          &K::g_c, nullptr, "g_c" },

        { "--gr", "g_r",
          "Polariton-reservoir interaction strength [ps\xe2\x81\xbb\xc2\xb9 \xce\xbcm\xc2\xb2]",
          ParamCategory::Physics, true,
          &K::g_r, nullptr, "g_r" },

        { "--R", "R",
          "Stimulated scattering rate from reservoir to polariton mode [ps\xe2\x81\xbb\xc2\xb9 \xce\xbcm\xc2\xb2]",
          ParamCategory::Physics, true,
          &K::R, nullptr, "R" },

        { "--g_pm", "g_pm",
          "TE-TM cross-polarisation coupling (only active in twin mode)",
          ParamCategory::Physics, true,
          &K::g_pm, nullptr, "gpm g_PM" },

        { "--deltaLT", "delta_LT",
          "TE-TM energy splitting [meV] (only active in twin mode)",
          ParamCategory::Physics, true,
          &K::delta_LT, nullptr, "delta_LT deltalt dlt" },

        { "--meff", "m_eff",
          "Effective mass ratio relative to free exciton-polariton mass (1 = standard), must be \xe2\x89\xa0 0",
          ParamCategory::Physics, true,
          &K::m_eff, nullptr, "m_eff" },

        { "--dw", "Stochastic amplitude",
          "Amplitude of the stochastic noise term added at each timestep; 0 = no noise",
          ParamCategory::Physics, true,
          &K::stochastic_amplitude, nullptr, "dw" },

        // ---- Solver ----
        { "--fftEvery", "FFT every",
          "How often FFT-based normalisation is applied [ps]",
          ParamCategory::Solver, true,
          nullptr, &S::fft_every },

        { "--tol", "Tolerance",
          "Adaptive timestepping tolerance",
          ParamCategory::Solver, true,
          nullptr, &S::tolerance },

        { "--rkvdt", "dt_min",
          "Minimum adaptive timestep",
          ParamCategory::Solver, true,
          nullptr, &S::dt_min },

        { "--rkvdt", "dt_max",
          "Maximum adaptive timestep",
          ParamCategory::Solver, true,
          nullptr, &S::dt_max },

        // ---- Structural (runtime_updatable = false → config-load warnings only) ----
        { "--N", "N",         nullptr, ParamCategory::Misc, false },
        { "--L", "L",         nullptr, ParamCategory::Misc, false },
        { "--subgrids", "subgrids", nullptr, ParamCategory::Misc, false },
        { "--boundary", "boundary", nullptr, ParamCategory::Misc, false },
        { "--pump", "pump",   nullptr, ParamCategory::Misc, false },
        { "--potential", "potential", nullptr, ParamCategory::Misc, false },
        { "--pulse", "pulse", nullptr, ParamCategory::Misc, false },
        { "--fftMask", "fftMask", nullptr, ParamCategory::Misc, false },
        { "--initialState", "initialState", nullptr, ParamCategory::Misc, false },
        { "--initState", "initState", nullptr, ParamCategory::Misc, false },
        { "--initialReservoir", "initialReservoir", nullptr, ParamCategory::Misc, false },
        { "--initReservoir", "initReservoir", nullptr, ParamCategory::Misc, false },
        { "-tetm", "-tetm",   nullptr, ParamCategory::Misc, false },
        { "-dense", "-dense", nullptr, ParamCategory::Misc, false },
    };

    return registry;
}

} // namespace ParameterRegistry

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
