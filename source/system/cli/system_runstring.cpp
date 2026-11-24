/**
 * @file system_runstring.cpp
 * @brief SystemParameters::toRunstring and the runstring round-trip check.
 * Each emitter below is the inverse of one clause parser in source/system/cli/. The two must
 * stay in sync: a value that a parser accepts but no emitter writes does not survive a relaunch.
 */

#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#include "analysis/vocabulary.hpp"
#include "system/system_parameters.hpp"
#include "system/parameter_registry.hpp"
#include "backend/backend.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "system/cli_clause_helpers.hpp"

namespace PHOENIX {

namespace {

/**
 * @brief Emits `--N`, `--L`, `--time` and, when scheduled, `--fft`.
 * @param[in] sys [const SystemParameters&] Parameters to serialise.
 * @param[in,out] ss [std::ostringstream&] Runstring under construction.
 */
void emitGridAndTime( const SystemParameters& sys, std::ostringstream& ss ) {
    ss << "--N " << sys.p.N_c << " " << sys.p.N_r << "\n";
    ss << "--L " << formatRealShort( (double)sys.p.L_x ) << " " << formatRealShort( (double)sys.p.L_y ) << "\n";

    ss << "--time " << formatRealShort( (double)sys.t_max );
    if ( !sys.do_overwrite_dt )
        ss << " step " << formatRealShort( (double)sys.base_dt );
    for ( const auto& [t, dt] : sys.dt_schedule )
        ss << " at " << formatRealShort( (double)t ) << " step " << formatRealShort( (double)dt );
    ss << "\n";
    if ( sys.fftScheduled() ) {
        ss << "--fft every " << formatRealShort( (double)sys.fft_cadence.value ) << cadenceUnitName( sys.fft_cadence.unit );
        if ( sys.fft_cadence.exact ) ss << " exactly";
        if ( sys.fft_cadence.once ) ss << " once";
        ss << "\n";
    }
}

/**
 * @brief Emits the `--solver` clause.
 * @param[in] sys [const SystemParameters&] Parameters to serialise.
 * @param[in,out] ss [std::ostringstream&] Runstring under construction.
 */
void emitSolver( const SystemParameters& sys, std::ostringstream& ss ) {
    ss << "--solver " << sys.toSolverClause() << "\n";
}

/**
 * @brief Emits the device and runtime flags, the system block, `--noise` and `--imagTime`.
 * @param[in] sys [const SystemParameters&] Parameters to serialise.
 * @param[in,out] ss [std::ostringstream&] Runstring under construction.
 */
void emitRuntime( const SystemParameters& sys, std::ostringstream& ss ) {
    if ( sys.backend != BackendRegistry::defaultBackend().name )
        ss << "--backend " << sys.backend << "\n";

    if ( sys.precision != DSL::PrecisionCeiling::FP32 )
        ss << "--precision " << DSL::precisionCeilingName( sys.precision ) << "\n";
    if ( sys.cuda_device != 0 )
        ss << "--gpu " << sys.cuda_device << "\n";
    if ( sys.omp_max_threads != cli::defaultOmpThreads() )
        ss << "--threads " << sys.omp_max_threads << "\n";
    if ( sys.bake_parameters )
        ss << "-bake\n";

    ss << sys.toSystemRunstring();

    if ( sys.noise_type != "gauss" || sys.noise_correlation_length != Type::real( 1 ) || sys.rng_engine != "philox" ) {
        ss << "--noise " << sys.noise_type;
        if ( sys.noise_correlation_length != Type::real( 1 ) )
            ss << " corr " << sys.noise_correlation_length;
        if ( sys.rng_engine != "philox" )
            ss << " engine " << sys.rng_engine;
        ss << "\n";
    }
    if ( sys.use_imaginary_time && sys.imag_time_amplitude != 0 )
        ss << "--imagTime " << sys.imag_time_amplitude << "\n";
}

/**
 * @brief Emits `--path`, `--name` and the per-phase `--process output initial|interval|final` clauses.
 * @param[in] sys [const SystemParameters&] Parameters to serialise.
 * @param[in,out] ss [std::ostringstream&] Runstring under construction.
 */
void emitOutputFiles( const SystemParameters& sys, std::ostringstream& ss ) {
    if ( sys.filehandler.workspacePath != "data/" )
        ss << "--path " << PHOENIX::CLIO::quoteArg( sys.filehandler.workspacePath ) << "\n";
    if ( !sys.filehandler.outputName.empty() )
        ss << "--name " << PHOENIX::CLIO::quoteArg( sys.filehandler.outputName ) << "\n";
    if ( sys.filehandler.outputFiletypeExplicit )
        ss << "--process output type " << sys.filehandler.outputFiletype << "\n";
    if ( sys.filehandler.fileout_precision != -1 )
        ss << "--process output precision " << sys.filehandler.fileout_precision << "\n";
    auto append_rule_fmt = [&]( const OutputRule& r ) {
        if ( r.format_set ) ss << " type " << r.format;
        if ( r.precision_set ) ss << " precision " << r.precision;
    };
    if ( sys.output_disabled ) {
        ss << "--process output never\n";
    } else {
        if ( sys.output_plan.initial.configured ) {
            if ( !sys.output_plan.initial.enabled ) {
                ss << "--process output initial never\n";
            } else {
                ss << "--process output initial";
                if ( sys.output_plan.initial.hasKeys() ) ss << " " << joinComma( sys.output_plan.initial.keys );
                append_rule_fmt( sys.output_plan.initial );
                ss << "\n";
            }
        }
        if ( sys.output_plan.interval.configured ) {
            if ( !sys.output_plan.interval.enabled ) {
                ss << "--process output interval never\n";
            } else {
                const Cadence& ic = sys.output_schedule.effective( OutputChannel::Series );
                ss << "--process output interval every " << formatRealShort( (double)ic.value ) << cadenceUnitName( ic.unit );
                if ( ic.exact ) ss << " exactly";
                if ( sys.output_plan.interval.hasKeys() ) ss << " " << joinComma( sys.output_plan.interval.keys );
                append_rule_fmt( sys.output_plan.interval );
                ss << "\n";
            }
        }
        if ( sys.output_plan.final_rule.configured ) {
            if ( !sys.output_plan.final_rule.enabled ) {
                ss << "--process output final never\n";
            } else {
                ss << "--process output final";
                if ( sys.output_plan.final_rule.hasKeys() ) ss << " " << joinComma( sys.output_plan.final_rule.keys );
                append_rule_fmt( sys.output_plan.final_rule );
                ss << "\n";
            }
        }
    }
}

/**
 * @brief Emits the global `--process output` selection, the `--process <channel>` clauses, the `at` dumps and the `matrices` clause.
 * @param[in] sys [const SystemParameters&] Parameters to serialise.
 * @param[in,out] ss [std::ostringstream&] Runstring under construction.
 */
void emitOutputSelection( const SystemParameters& sys, std::ostringstream& ss ) {
    if ( !sys.output_disabled )
    {
        const bool keys_default = ( joinComma( sys.output_keys ) == "mat,scalar" );
        const Cadence& g = sys.output_schedule.global;
        const bool cadence_default = g.enabled &&
                                     g.unit == CadenceUnit::Seconds &&
                                     g.value == 0.5 &&
                                     !g.exact;
        const bool global_fmt = sys.output_plan.global_format_set || sys.output_plan.global_precision_set;
        if ( !sys.output_keys.empty() && ( !keys_default || !cadence_default || global_fmt ) ) {
            ss << "--process output ";
            if ( !keys_default ) ss << joinComma( sys.output_keys ) << " ";
            else                 ss << "mat,scalar ";
            ss << "every " << formatRealShort( (double)g.value ) << cadenceUnitName( g.unit );
            if ( g.exact ) ss << " exactly";
            if ( sys.output_plan.global_format_set ) ss << " type " << sys.output_plan.global_format;
            if ( sys.output_plan.global_precision_set ) ss << " precision " << sys.output_plan.global_precision;
            ss << "\n";
        }
        for ( int c = 0; c < kOutputChannelCount; ++c ) {
            const auto ch = static_cast<OutputChannel>( c );
            if ( !sys.output_schedule.isOverridden( ch ) ) continue;
            const std::vector<AtTime>& at = sys.output_schedule.at[static_cast<std::size_t>( c )];
            const bool phase_clock = ( ch == OutputChannel::Series && sys.output_plan.interval.configured ) ||
                                     ( ch == OutputChannel::History && ( sys.output_plan.matrices.configured || sys.do_output_history_matrix ) );
            const Cadence& cad = sys.output_schedule.effective( ch );
            if ( phase_clock && at.empty() ) continue;
            ss << "--process " << outputChannelName( ch );
            if ( cad.enabled && !phase_clock ) {
                ss << " every " << formatRealShort( (double)cad.value ) << cadenceUnitName( cad.unit );
                if ( cad.exact ) ss << " exactly";
            }
            if ( !at.empty() ) ss << " at " << formatAtTimes( at );
            else if ( !cad.enabled ) ss << " never";
            ss << "\n";
        }
    }

    if ( !sys.output_disabled && sys.do_output_history_matrix ) {
        std::string hline = "--process output matrices";
        const Cadence& hc = sys.output_schedule.effective( OutputChannel::History );
        hline += " every " + formatRealShort( (double)hc.value ) + cadenceUnitName( hc.unit );
        if ( hc.exact ) hline += " exactly";
        const Type::uint32 inc_x = sys.history_matrix_output_increment_x == 0 ? 1u : sys.history_matrix_output_increment_x;
        const Type::uint32 inc_y = sys.history_matrix_output_increment_y == 0 ? 1u : sys.history_matrix_output_increment_y;
        if ( sys.history_matrix_start_x != 0 || sys.history_matrix_end_x != sys.p.N_c ||
             sys.history_matrix_start_y != 0 || sys.history_matrix_end_y != sys.p.N_r )
            hline += " zone " + std::to_string( sys.history_matrix_start_x ) + " " + std::to_string( sys.history_matrix_end_x )
                   + " " + std::to_string( sys.history_matrix_start_y ) + " " + std::to_string( sys.history_matrix_end_y );
        if ( inc_x != 1u || inc_y != 1u ) {
            hline += " downsample " + std::to_string( inc_x );
            if ( inc_x != inc_y ) hline += " " + std::to_string( inc_y );
        }
        if ( sys.output_history_start_time > 0.0 )
            hline += " time " + formatRealShort( (double)sys.output_history_start_time );
        if ( sys.output_history_end_time > 0.0 )
            hline += " end " + formatRealShort( (double)sys.output_history_end_time );
        if ( !sys.output_plan.batch.empty() )
            hline += " batch " + sys.output_plan.batch;
        if ( sys.output_plan.matrices.hasKeys() )
            hline += " " + joinComma( sys.output_plan.matrices.keys );
        if ( sys.output_plan.matrices.format_set ) hline += " type " + sys.output_plan.matrices.format;
        if ( sys.output_plan.matrices.precision_set ) hline += " precision " + std::to_string( sys.output_plan.matrices.precision );
        ss << hline << "\n";
    }
    if ( !sys.output_disabled && sys.output_plan.at_rule.configured && !sys.output_plan.at_rule.enabled ) {
        ss << "--process output at never\n";
    } else if ( !sys.output_disabled && !sys.output_plan.at_times.empty() ) {
        ss << "--process output ";
        if ( sys.output_plan.at_rule.hasKeys() ) ss << joinComma( sys.output_plan.at_rule.keys ) << " ";
        ss << "at " << formatAtTimes( sys.output_plan.at_times );
        if ( sys.output_plan.at_rule.format_set ) ss << " type " << sys.output_plan.at_rule.format;
        if ( sys.output_plan.at_rule.precision_set ) ss << " precision " << sys.output_plan.at_rule.precision;
        ss << "\n";
    }
}

/**
 * @brief Emits `--boundary`, the random-initialisation flags and the envelope blocks.
 * @param[in] sys [const SystemParameters&] Parameters to serialise.
 * @param[in,out] ss [std::ostringstream&] Runstring under construction.
 */
void emitInputs( const SystemParameters& sys, std::ostringstream& ss ) {
    if ( sys.p.boundary_x == sys.p.boundary_y ) {
        ss << "--boundary " << formatBoundarySpec( sys.p.boundary_x ) << "\n";
    } else {
        ss << "--boundary " << formatBoundarySpec( sys.p.boundary_x ) << " "
           << formatBoundarySpec( sys.p.boundary_y ) << "\n";
    }

    if ( sys.random_seed != 0 )
        ss << "--seed " << sys.random_seed << "\n";
    if ( sys.randomly_initialize_system ) {
        ss << "--initRandom " << sys.random_system_amplitude << " " << sys.random_seed;
        if ( sys.init_noise_type != "uniform" )
            ss << " " << sys.init_noise_type;
        if ( sys.init_noise_type == "perlin" && sys.init_noise_correlation_length != Type::real( 1 ) )
            ss << " corr " << sys.init_noise_correlation_length;
        ss << "\n";
    }

    for ( const System::EnvelopeSlot& s : sys.envelope_registry.slots() ) {
        if ( !s.envelope || s.envelope->size() == 0 ) continue;
        ss << s.envelope->toRunstring( s.name, true );
    }
}

/**
 * @brief Keyword of a window function in the `win` clause.
 * @param[in] type [int] WindowFnType.
 * @return [const char*] `gauss`, `hann`, `blackman` or `flat`.
 */
const char* windowFnName( int type ) {
    const std::size_t k = ( type >= 0 && type < (int)PHOENIX::Analysis::kWindowFnNames.size() ) ? (std::size_t)type : PHOENIX::Analysis::kWindowFnNames.size() - 1;
    return PHOENIX::Analysis::kWindowFnNames[k];
}

/**
 * @brief Emits the analysis track clauses.
 * @param[in] sys [const SystemParameters&] Parameters to serialise.
 * @param[in,out] ss [std::ostringstream&] Runstring under construction.
 */
void emitAnalysis( const SystemParameters& sys, std::ostringstream& ss ) {
    for ( const auto& spec : sys.analysis_point_tracks ) {
        ss << "--trackPoint " << spec.matrix << " " << spec.col << " " << spec.row
           << " tagname " << ( spec.tag.empty() ? spec.out_suffix : spec.tag )
           << ( spec.enable_fft ? " fft" : "" )
           << " window " << spec.hist_window
           << " comp " << spec.comp
           << " peak " << spec.peak_threshold
           << " maxtracks " << spec.max_tracks
           << " tol " << spec.track_tolerance
           << " gap " << spec.max_gap
           << ( spec.apply_smoothing ? " win " + std::string( windowFnName( spec.window_fn ) ) : std::string() )
           << ( spec.apply_smoothing && spec.window_fn == PHOENIX::Analysis::WindowFnGaussian
                    ? " sigma " + std::to_string( spec.window_sigma ) + " power " + std::to_string( spec.window_power )
                    : std::string() )
           << ( spec.auto_track ? "" : " autotrack off" );
        if ( spec.band ) ss << " band " << spec.band_lo << " " << spec.band_hi;
        ss << ( spec.spacing ? " spacing" : "" )
           << " out " << spec.out_suffix << "\n";
    }
    for ( const auto& spec : sys.analysis_cut_tracks ) {
        ss << "--trackCut " << spec.matrix << " " << ( spec.slice_axis == 0 ? "x" : "y" ) << " "
           << spec.slice_index
           << " tagname " << ( spec.tag.empty() ? spec.out_suffix : spec.tag )
           << ( spec.enable_sfft ? " sfft" : "" )
           << ( spec.enable_tfft ? " tfft" : "" )
           << " window " << spec.hist_window
           << " comp " << spec.comp
           << ( spec.track_argmax ? " track" : "" )
           << " out " << spec.out_suffix << "\n";
    }
    for ( const auto& spec : sys.analysis_matrix_stats ) {
        ss << "--matrixStats " << spec.matrix
           << " tagname " << ( spec.tag.empty() ? spec.out_suffix : spec.tag )
           << " every " << spec.every
           << " out " << spec.out_suffix << "\n";
    }
    for ( const auto& spec : sys.analysis_topology_tracks ) {
        ss << "--trackTopology " << spec.matrix
           << " tagname " << ( spec.tag.empty() ? spec.out_suffix : spec.tag )
           << " center " << spec.center_x << " " << spec.center_y
           << " radius " << spec.radius
           << " min_radius " << spec.min_radius
           << " threshold " << spec.threshold
           << " dip " << spec.min_dip
           << " min_size " << spec.min_size
           << " comp " << spec.comp
           << ( spec.core_local_min ? "" : " localmin off" )
           << " every " << spec.every
           << " out " << spec.out_suffix << "\n";
    }
    for ( const auto& spec : sys.analysis_mode_tracks ) {
        ss << "--trackMode " << spec.matrix
           << " reference "
           << ( spec.reference_source == "initial"  ? std::string( "initial" )
              : spec.reference_source == "envelope" ? "envelope " + spec.reference_file
                                                    : PHOENIX::CLIO::quoteArg( spec.reference_file ) )
           << " tagname " << ( spec.tag.empty() ? spec.out_suffix : spec.tag )
           << " comp " << spec.comp
           << " every " << spec.every
           << " out " << spec.out_suffix << "\n";
    }
}

/**
 * @brief Emits `--jit` when any JIT policy differs from the default.
 * @param[in] sys [const SystemParameters&] Parameters to serialise.
 * @param[in,out] ss [std::ostringstream&] Runstring under construction.
 */
void emitJit( const SystemParameters& sys, std::ostringstream& ss ) {
    constexpr int prec = std::numeric_limits<Type::real>::max_digits10;
    const JitConfig def{};
    std::ostringstream kw;
    kw << std::setprecision( prec );
    if ( sys.jit.stall == JitConfig::Stall::Always ) {
        kw << " stall";
    } else if ( sys.jit.stall == JitConfig::Stall::After ) {
        if ( sys.jit.stall_for > Type::real( 0 ) )
            kw << " stallfor " << sys.jit.stall_for;
        else
            kw << " stall";
    }
    if ( sys.jit.always_recompile ) kw << " alwaysrecompile";
    if ( !sys.jit.cache_dir.empty() ) kw << " cache " << PHOENIX::CLIO::quoteArg( sys.jit.cache_dir );
    if ( sys.jit.no_cache ) kw << " nocache";
    if ( !sys.jit.prewarm ) kw << " noprewarm";
    if ( sys.jit.workers != def.workers ) kw << " workers " << sys.jit.workers;
    if ( sys.jit.verbose ) kw << " verbose";
    if ( sys.jit.debug.dump_kernels ) {
        kw << " debug";
        if ( !sys.jit.debug.filter.empty() ) kw << " " << sys.jit.debug.filter;
        if ( sys.jit.debug.to_stdout ) kw << " stdout";
        if ( sys.jit.debug.dump_cuda ) kw << " cuda";
        if ( sys.jit.debug.dump_asm ) kw << " asm";
        if ( !sys.jit.debug.path.empty() ) kw << " path " << PHOENIX::CLIO::quoteArg( sys.jit.debug.path );
    }
    if ( !kw.str().empty() )
        ss << "--jit" << kw.str() << "\n";
}

/**
 * @brief Emits `--autotune` when any autotune setting differs from the default.
 * @param[in] sys [const SystemParameters&] Parameters to serialise.
 * @param[in,out] ss [std::ostringstream&] Runstring under construction.
 */
void emitAutotune( const SystemParameters& sys, std::ostringstream& ss ) {
    const AutotuneConfig def{};
    const bool non_default = sys.autotune.enabled || sys.autotune.force || !sys.autotune.path.empty() ||
                             sys.autotune.block_sizes != def.block_sizes ||
                             sys.autotune.warmup != def.warmup || sys.autotune.reps != def.reps;
    if ( non_default ) {
        std::ostringstream kw;
        if ( sys.autotune.force ) kw << " force";
        if ( !sys.autotune.enabled ) kw << " off";
        if ( sys.autotune.warmup != def.warmup ) kw << " warmup " << sys.autotune.warmup;
        if ( sys.autotune.reps != def.reps ) kw << " reps " << sys.autotune.reps;
        if ( !sys.autotune.path.empty() ) kw << " path " << PHOENIX::CLIO::quoteArg( sys.autotune.path );
        if ( sys.autotune.block_sizes != def.block_sizes ) {
            kw << " blocks";
            for ( const auto b : sys.autotune.block_sizes )
                kw << " " << b;
        }
        ss << "--autotune" << kw.str() << "\n";
    }
}

/**
 * @brief Emits `--timeline` with its offset.
 * @param[in] sys [const SystemParameters&] Parameters to serialise.
 * @param[in,out] ss [std::ostringstream&] Runstring under construction.
 */
void emitTimeline( const SystemParameters& sys, std::ostringstream& ss ) {
    if ( !sys.timeline_filepath.empty() ) {
        ss << "--timeline " << PHOENIX::CLIO::quoteArg( sys.timeline_filepath );
        if ( sys.timeline.time_offset != Type::real( 0 ) )
            ss << " offset " << sys.timeline.time_offset;
        ss << "\n";
    }
}

}

std::string SystemParameters::toRunstring() const {
    std::ostringstream ss;
    ss << std::setprecision( std::numeric_limits<Type::real>::max_digits10 );

    emitGridAndTime( *this, ss );
    emitSolver( *this, ss );
    emitRuntime( *this, ss );
    emitOutputFiles( *this, ss );
    emitOutputSelection( *this, ss );
    emitInputs( *this, ss );
    emitAnalysis( *this, ss );
    emitJit( *this, ss );
    emitAutotune( *this, ss );
    emitTimeline( *this, ss );

    return ss.str();
}

int runstringRoundtripTest( const SystemParameters& system ) {
    const std::string a = system.toRunstring();

    PHOENIX::print::info( "--------------------------- Runstring Round Trip (A) -----------------------------", PHOENIX::print::Style::Bold );
    PHOENIX::print::raw( a );

    std::vector<std::string> tokens;
    tokens.push_back( "phoenix" );
    for ( auto& t : PHOENIX::CLIO::tokenizeRunstring( a ) ) tokens.push_back( std::move( t ) );
    std::vector<char*> argv;
    argv.reserve( tokens.size() );
    for ( auto& t : tokens ) argv.push_back( t.data() );

    const std::uint64_t warnings_before = PHOENIX::print::warningCount();
    SystemParameters reparsed( (int)argv.size(), argv.data() );
    const std::uint64_t reparse_warnings = PHOENIX::print::warningCount() - warnings_before;
    const std::string b = reparsed.toRunstring();

    PHOENIX::print::info( "--------------------------- Runstring Round Trip (B) -----------------------------", PHOENIX::print::Style::Bold );
    PHOENIX::print::raw( b );

    const auto split = []( const std::string& s ) {
        std::vector<std::string> out;
        std::istringstream iss( s );
        std::string line;
        while ( std::getline( iss, line ) ) out.push_back( line );
        return out;
    };
    const auto la = split( a );
    const auto lb = split( b );

    std::vector<std::string> diffs;
    for ( size_t i = 0; i < std::max( la.size(), lb.size() ); i++ ) {
        const std::string x = i < la.size() ? la[i] : std::string( "<missing>" );
        const std::string y = i < lb.size() ? lb[i] : std::string( "<missing>" );
        if ( x != y )
            diffs.push_back( "line " + std::to_string( i + 1 ) + ":  A: '" + x + "'  B: '" + y + "'" );
    }

    if ( reparse_warnings > 0 ) {
        PHOENIX::print::error( "Runstring round trip FAIL: re-parsing the emitted runstring raised "
                               + std::to_string( reparse_warnings ) + " warning(s)", PHOENIX::print::Style::ColorText );
        return 1;
    }
    if ( diffs.empty() ) {
        PHOENIX::print::success( "Runstring round trip PASS (" + std::to_string( la.size() ) + " lines, A == B)", PHOENIX::print::Style::ColorText );
        return 0;
    }
    PHOENIX::print::error( "Runstring round trip FAIL: " + std::to_string( diffs.size() ) + " differing line(s)", PHOENIX::print::Style::ColorText );
    for ( const auto& d : diffs )
        PHOENIX::print::error( d );
    return 1;
}
}
