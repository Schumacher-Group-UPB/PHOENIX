/**
 * @file phoenix_resume.cpp
 * @brief Applies a loaded `.phoenix` project to a live session and gathers save data.
 */

#include "system/phoenix_resume.hpp"

#include "core/types.hpp"
#include "dsl/kernel_format.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "session/simulation_session.hpp"
#include "solver/solver.hpp"
#include "system/definition/active_system.hpp"
#include "system/definition/matrix_registry.hpp"
#include "system/system_parameters.hpp"

#include <functional>
#include <iostream>
#include <map>
#include <utility>

namespace PHOENIX {

namespace {

/**
 * @brief Uploads one archived matrix into the state slot it names.
 * Matches the slot by declared name or `& output` name, so it is
 * system-independent. Only a `State`-role slot is restored: RK stage buffers are
 * scratch and an unmatched matrix (an input envelope, an auxiliary) is
 * regenerated from the runstring. `setFromHost` is a no-op on a matrix that was
 * never constructed, so the feature flags alone decide gating.
 * @param[in,out] solver [Solver&] Solver whose matching state matrix receives the saved values.
 * @param[in] m [const PhoenixMatrix&] Saved matrix: name, complexity and host values.
 */
void restoreStateMatrix( Solver& solver, const PhoenixMatrix& m ) {
    auto& mc = solver.matrix;
    for ( const System::MatrixSlot& slot : mc.registry().slots() ) {
        if ( slot.output_name != m.name && slot.name != m.name ) continue;
        if ( slot.role != System::MatrixRole::State ) return;
        MatrixContainer::SlotHandle h = mc.handleFor( slot.name );
        if ( m.is_complex && h.complex_mat ) h.complex_mat->setFromHost( m.complex_data );
        else if ( !m.is_complex && h.real_mat ) h.real_mat->setFromHost( m.real_data );
        return;
    }
}

/**
 * @brief Puts the saved refined-level cores of a project into the levels of a zoned run.
 * A project without cores (saved without zones or before cores were stored) leaves the levels as the
 * initialization interpolated them from the restored base, which is reported. Cores written for other zones
 * than the run's are refused, as are cores for a run without zones.
 * @param[in,out] solver [Solver&] Solver whose levels receive the cores; its base state is already restored.
 * @param[in] project [const PhoenixLoadData&] Loaded project holding the cores.
 * @param[in] note [const std::function<void( const std::string& )>&] Receives the status line of the fallback.
 * @param[in,out] err [std::string&] Receives the refusal.
 * @return [bool] false with @p err set when the cores do not belong to the run's zones.
 */
bool restoreLevelCores( Solver& solver, const PhoenixLoadData& project, const std::function<void( const std::string& )>& note, std::string& err ) {
    const bool zoned = solver.zoneHierarchy() != nullptr;
    if ( project.patches.empty() ) {
        if ( zoned ) {
            note( "--project import: the project holds no refinement-zone level cores; the levels are interpolated from the restored base" );
            solver.reinterpolateLevels();
        }
        return true;
    }
    if ( !zoned ) {
        err = "--project import: the project holds refinement-zone level cores but this run has no zones; use `exclude matrices` to resume without them";
        return false;
    }
    std::map<std::string, Output::PatchSet> cores;
    for ( const PhoenixPatches& p : project.patches ) cores.emplace( p.name, p.set );
    try {
        solver.applyLevelCores( cores );
    } catch ( const std::exception& e ) {
        err = std::string( "--project import: " ) + e.what() + "; the project's zones come from its runstring (remove the extra --zone options) or use `exclude matrices`";
        return false;
    }
    return true;
}

/**
 * @brief True when any saved matrix does not fit the run's grid.
 * @param[in] project [const PhoenixLoadData&] Loaded project holding the saved matrices.
 * @param[in] system [const SystemParameters&] Run configuration supplying the grid size N_r x N_c.
 * @return [bool] True when any saved matrix has a row or column count different from the run's grid.
 */
bool hasMismatchedGrid( const PhoenixLoadData& project, const SystemParameters& system ) {
    const std::size_t want_nr = system.p.N_r;
    const std::size_t want_nc = system.p.N_c;
    for ( const auto& m : project.matrices )
        if ( m.rows != want_nr || m.cols != want_nc ) return true;
    return false;
}

/**
 * @brief Re-parses a project's embedded system text as a load-time guard.
 * The active system was already selected from this text, so this only turns a
 * corrupt embed into a clear error instead of a downstream allocation surprise.
 * @param[in] project [const PhoenixLoadData&] Loaded project whose `system_definition` text is parsed; an empty text is accepted.
 * @param[in,out] err [std::string&] Receives the formatted diagnostics when the definition is invalid.
 * @return [bool] false with @p err set to the formatted diagnostics when it is invalid.
 */
bool validateEmbeddedSystem( const PhoenixLoadData& project, std::string& err ) {
    if ( project.system_definition.empty() ) return true;
    const std::string name = project.system_name.empty() ? "embedded system" : project.system_name;
    const System::SystemParseResult r = System::parseSystemSource( project.system_definition, name );
    if ( !r.ok() ) {
        err = "embedded system definition '" + name + "' is invalid:\n" +
              System::formatDiagnostics( r.diagnostics, name );
        return false;
    }
    return true;
}

}

bool applyLoadedProject( SimulationSession& session, const ProjectDirective& directive, std::string& err,
                         std::vector<std::string>* log ) {
    PhoenixLoadData project;
    if ( !PhoenixProject::load( directive.file, project, err ) ) return false;
    return applyLoadedProjectData( session, project, directive, err, log );
}

bool applyLoadedProjectData( SimulationSession& session, PhoenixLoadData& project,
                             const ProjectDirective& directive, std::string& err,
                             std::vector<std::string>* log ) {
    SystemParameters& system = session.system();
    Solver*           solver = session.solver();
    if ( !solver ) {
        err = "--project import: solver not initialized";
        return false;
    }

    if ( !validateEmbeddedSystem( project, err ) ) return false;

    const auto note = [&]( const std::string& m ) {
        if ( log ) log->push_back( m );
        else PHOENIX::print::warn( m );
    };

    bool grid_converted = false;
    if ( !project.matrices.empty() && hasMismatchedGrid( project, system ) ) {
        const std::vector<int> want_N = { (int)system.p.N_c, (int)system.p.N_r };
        if ( !PhoenixProject::convertMatrices( project, DSL::precisionCeilingName( system.precision ),
                                               want_N, err ) ) {
            return false;
        }
        note( "--project import: saved grid differs from the current run; matrices were interpolated (physical equivalence)" );
        grid_converted = true;
    }

    if ( directive.replay ) {
        if ( !project.timeline_json.empty() && system.timeline.events.empty() ) {
            if ( !system.timeline.loadFromString( project.timeline_json ) ) {
                err = "--project import replay: failed to parse timeline.json";
                return false;
            }
        }
        return true;
    }

    if ( !projectExcludes( directive, "state" ) && project.state.present ) {
        system.p.t        = (Type::real)project.state.t;
        system.iteration  = (Type::uint32)project.state.iteration;
        if ( project.state.dt > 0.0 ) system.p.dt = (Type::real)project.state.dt;

        const std::string want_engine = project.state.rng_engine.empty() ? system.rng_engine : project.state.rng_engine;
        if ( want_engine != system.rng_engine ) {
            note( "--project import: saved RNG engine '" + want_engine + "' differs from '"
                  + system.rng_engine + "'; noise stream is restored as physical equivalence only" );
        } else {
            solver->reseedRandomNumberGenerator( (Type::uint32)project.state.rng_seed );
            solver->setRngStep( project.state.rng_step );
        }
    }

    if ( !projectExcludes( directive, "matrices" ) ) {
        for ( const auto& m : project.matrices ) {
            restoreStateMatrix( *solver, m );
        }
        if ( grid_converted && !project.patches.empty() ) {
            note( "--project import: the level cores belong to the saved grid and are dropped; the levels are interpolated from the restored base" );
            project.patches.clear();
        }
        if ( !restoreLevelCores( *solver, project, note, err ) ) return false;
    }

    return true;
}

bool buildProjectSaveData( SimulationSession& session, PhoenixProfile profile, PhoenixSaveData& data,
                           std::string& err ) {
    SystemParameters& system = session.system();
    Solver*           solver = session.solver();

    session.syncAnalysisSpecs();
    data = PhoenixSaveData{};
    data.profile     = profile;
    data.runstring   = system.toRunstring();
    data.precision   = DSL::precisionCeilingName( system.precision );
    data.backend     = system.backend;
    data.N           = { (int)system.p.N_c, (int)system.p.N_r };
    data.subgrids    = { (int)system.p.subgrids_columns, (int)system.p.subgrids_rows };
    data.L           = { system.p.L_x, system.p.L_y };
    data.iterator    = system.iterator;
    data.execution_mode = executionModeName( system.execution_mode );
    data.rng_engine  = system.rng_engine;
    data.rng_seed    = system.random_seed;
    data.matrix_format = system.filehandler.outputFiletype.empty() ? std::string( "npy" )
                                                                  : system.filehandler.outputFiletype;

    data.system_name = system.system_name.empty() ? System::activeSystemSourceName() : system.system_name;
    data.system_definition = System::activeSystemText();
    data.system_hash = PhoenixProject::hashSystem( data.system_definition );

    if ( profile == PhoenixProfile::ConfigOnly ) return true;

    if ( !solver ) return true;

    data.has_state  = true;
    data.t          = system.p.t;
    data.dt         = system.p.dt;
    data.iteration  = system.iteration;
    data.rng_step   = (Type::uint32)solver->rngStep();

    MatrixContainer& mc = solver->matrix;
    const bool       fft_scheduled = system.fftScheduled();

    auto guardAllows = [&]( const System::MatrixSlot& slot ) {
        if ( !slot.only_when ) return true;
        const auto it = system.guard_defines.find( *slot.only_when );
        return it == system.guard_defines.end() ? true : it->second != 0;
    };
    auto addComplex = [&]( const std::string& name, Type::host_vector<Type::complex> values ) {
        if ( values.empty() ) return;
        PhoenixMatrix pm;
        pm.name         = name;
        pm.rows         = (std::size_t)system.p.N_r;
        pm.cols         = (std::size_t)system.p.N_c;
        pm.is_complex   = true;
        pm.complex_data = std::move( values );
        data.matrices.push_back( std::move( pm ) );
    };
    auto addReal = [&]( const std::string& name, Type::host_vector<Type::real> values ) {
        if ( values.empty() ) return;
        PhoenixMatrix pm;
        pm.name      = name;
        pm.rows      = (std::size_t)system.p.N_r;
        pm.cols      = (std::size_t)system.p.N_c;
        pm.is_complex = false;
        pm.real_data  = std::move( values );
        data.matrices.push_back( std::move( pm ) );
    };

    for ( const System::MatrixSlot& slot : mc.registry().slots() ) {
        if ( !slot.active ) continue;
        if ( !guardAllows( slot ) ) continue;
        if ( !System::selectedForRuntimeOutput( slot, system.finalOutputKeys() ) ) continue;
        MatrixContainer::SlotHandle h = mc.handleFor( slot.name );
        if ( !h.bound ) continue;
        const std::string& base = slot.output_name;

        if ( h.tagged ) {
            if ( slot.fft_scratch && !fft_scheduled ) continue;
            if ( h.tagged->count() == 0 ) continue;
            if ( h.tagged_complex ) {
                Type::host_vector<Type::complex> buffer( (std::size_t)system.p.N_c * system.p.N_r );
                h.tagged->toHostComplex( buffer.data(), buffer.size() );
                addComplex( base, std::move( buffer ) );
            } else {
                Type::host_vector<Type::real> buffer( (std::size_t)system.p.N_c * system.p.N_r );
                h.tagged->toHostReal( buffer.data(), buffer.size() );
                addReal( base, std::move( buffer ) );
            }
            continue;
        }

        if ( h.complex_mat ) {
            const Type::uint32 groups = h.complex_mat->matrixCount();
            for ( Type::uint32 g = 0; g < groups; ++g ) {
                const std::string name = g == 0 ? base : base + "_" + std::to_string( g );
                addComplex( name, h.complex_mat->getFullMatrix( true, g ) );
            }
        } else if ( h.real_mat ) {
            const Type::uint32 groups = h.real_mat->matrixCount();
            for ( Type::uint32 g = 0; g < groups; ++g ) {
                const std::string name = g == 0 ? base : base + "_" + std::to_string( g );
                addReal( name, h.real_mat->getFullMatrix( true, g ) );
            }
        }
    }

    for ( auto& [name, set] : solver->captureLevelCores() ) data.patches.push_back( PhoenixPatches{ name, std::move( set ) } );

    (void)err;
    return true;
}

std::vector<std::string> buildProjectDiff( const std::string& project_runstring,
                                           const std::string& current_runstring ) {
    auto parse = []( const std::string& rs, std::map<std::string, std::string>& out ) {
        std::istringstream lines( rs );
        std::string        line;
        while ( std::getline( lines, line ) ) {
            std::istringstream iss( line );
            std::string        key, val;
            if ( !( iss >> key ) || key[0] == '#' ) continue;
            std::getline( iss, val );
            if ( !val.empty() && val[0] == ' ' ) val.erase( 0, 1 );
            out[key] = val;
        }
    };

    std::map<std::string, std::string> proj, curr;
    parse( project_runstring, proj );
    parse( current_runstring, curr );

    std::vector<std::string> diff;
    std::vector<std::string> keys;
    for ( const auto& [k, v] : proj ) keys.push_back( k );
    for ( const auto& [k, v] : curr )
        if ( proj.find( k ) == proj.end() ) keys.push_back( k );

    for ( const auto& k : keys ) {
        const auto pc = proj.find( k ), cc = curr.find( k );
        const std::string pv = pc == proj.end() ? "" : pc->second;
        const std::string cv = cc == curr.end() ? "" : cc->second;
        if ( pv == cv ) continue;
        if ( cc == curr.end() ) diff.push_back( k + " " + pv + "  (only in project)" );
        else diff.push_back( k + ( cv.empty() ? "" : " " + cv ) + "  (was " + pv + ")" );
    }
    return diff;
}

}

