/**
 * @file compare_mode.cpp
 * @brief The `--compare` run mode.
 */

#include "compare_mode.hpp"

#include <filesystem>
#include <string>

#include "analysis/snapshot_compare.hpp"
#include "misc/print.hpp"
#include "system/system_parameters.hpp"

namespace PHOENIX::CompareMode {

int run( const SystemParameters& system ) {
    const CompareConfig& cfg = system.compare;
    Analysis::CompareRequest req;
    req.a         = cfg.a;
    req.b         = cfg.b;
    req.normalize = cfg.normalize;
    req.name      = cfg.name;
    req.delta     = cfg.delta == "abs"     ? Analysis::DeltaKind::AbsDelta
                  : cfg.delta == "phase"   ? Analysis::DeltaKind::PhaseDelta
                  : cfg.delta == "abs2"    ? Analysis::DeltaKind::Abs2Delta
                                           : Analysis::DeltaKind::Complex;
    req.out_dir   = system.filehandler.outputPath.empty() ? std::string( "." ) : system.filehandler.outputPath;
    std::filesystem::create_directories( req.out_dir );

    Analysis::CompareResult res;
    if ( !Analysis::runCompare( req, res ) ) {
        PHOENIX::print::error( "--compare failed: " + res.error );
        return 1;
    }
    PHOENIX::print::info( "Compare: l2_diff=" + std::to_string( res.metrics.l2_diff ) +
                          " max_abs_dev=" + std::to_string( res.metrics.max_abs_dev ) +
                          " overlap=" + std::to_string( res.metrics.overlap ) );
    PHOENIX::print::info( "Wrote " + res.csv_path + " and " + res.delta_path );
    return 0;
}

}
