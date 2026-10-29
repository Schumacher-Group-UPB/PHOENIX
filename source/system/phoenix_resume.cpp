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

#include <iostream>
#include <map>
#include <utility>

namespace PHOENIX {

namespace {

// Upload one archived matrix to the state slot it names. Matching is by the
// declared name or its `& output` name, so it works for any system (gpscalar's
// `wavefunction_plus`, nlse2d's `psi`, ...). Only physical state is restored:
// the RK stage buffers are scratch and recomputed on the next iterate. A matrix
// that matches no state slot (an input envelope, an auxiliary) is ignored —
// those are regenerated from the runstring. setFromHost is a no-op on a matrix
// that was never constructed, so gating by the run's feature flags is enough.
void restoreStateMatrix( Solver& solver, const PhoenixMatrix& m ) {
    auto& mc = solver.matrix;
    for ( const System::MatrixSlot& slot : mc.registry().slots() ) {
        if ( slot.output_name != m.name && slot.name != m.name ) continue;
        if ( slot.role != System::MatrixRole::State ) return; // only physical state is restorable
        MatrixContainer::SlotHandle h = mc.handleFor( slot.name );
        if ( m.is_complex && h.complex_mat ) h.complex_mat->setFromHost( m.complex_data );
        else if ( !m.is_complex && h.real_mat ) h.real_mat->setFromHost( m.real_data );
        return;
    }
}

bool hasMismatchedGrid( const PhoenixLoadData& project, const SystemParameters& system ) {
    const std::size_t want_nr = system.p.N_r;
    const std::size_t want_nc = system.p.N_c;
    for ( const auto& m : project.matrices )
        if ( m.rows != want_nr || m.cols != want_nc ) return true;
    return false;
}

// Re-parse a project's embedded system definition and reject it when it is not a
// valid document. The active system was already selected from this text (via
// System::registerSystemText) before the session was built, so this is a
// load-time guard that turns a corrupt embed into a clear error rather than a
// downstream allocation surprise.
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

} // namespace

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

    // Validate the embedded system definition before applying anything. The
    // system itself was selected from this text at launch.
    if ( !validateEmbeddedSystem( project, err ) ) return false;

    const auto note = [&]( const std::string& m ) {
        if ( log ) log->push_back( m );
        else PHOENIX::print::warn( m );
    };

    // Convert-on-mismatch: if the saved grid differs from this run's, interpolate
    // (physical equivalence, not bit-exact).
    if ( !project.matrices.empty() && hasMismatchedGrid( project, system ) ) {
        const std::vector<int> want_N = { (int)system.p.N_c, (int)system.p.N_r };
        if ( !PhoenixProject::convertMatrices( project, DSL::precisionCeilingName( system.precision ),
                                               want_N, err ) ) {
            return false;
        }
        note( "--project import: saved grid differs from the current run; matrices were interpolated (physical equivalence)" );
    }

    // Replay: recompute from t=0. The config is already applied; just load the
    // embedded timeline so the anchors re-fire.
    if ( directive.replay ) {
        if ( !project.timeline_json.empty() && system.timeline.events.empty() ) {
            if ( !system.timeline.loadFromString( project.timeline_json ) ) {
                err = "--project import replay: failed to parse timeline.json";
                return false;
            }
        }
        return true;
    }

    // Resume (default): restore the clock + RNG stream + matrices.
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
        // The recorded execution plan is keyed by geometry; the grid is unchanged
        // after a same-grid resume, so no re-record is needed. (convertMatrices
        // does not change the run's grid.)
    }

    return true;
}

bool buildProjectSaveData( SimulationSession& session, PhoenixProfile profile, PhoenixSaveData& data,
                           std::string& err ) {
    SystemParameters& system = session.system();
    Solver*           solver = session.solver();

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
    // The matrices are archived in the run's chosen output container.
    data.matrix_format = system.filehandler.outputFiletype.empty() ? std::string( "npy" )
                                                                  : system.filehandler.outputFiletype;

    // Embed the whole active system-definition text for exact
    // provenance/reproduction. Every profile carries it.
    data.system_name = system.system_name.empty() ? System::activeSystemSourceName() : system.system_name;
    data.system_definition = System::activeSystemText();
    data.system_hash = PhoenixProject::hashSystem( data.system_definition );

    // Config-only: no live state or matrices to capture.
    if ( profile == PhoenixProfile::ConfigOnly ) return true;

    if ( !solver ) return true; // no state/matrices without a solver

    data.has_state  = true;
    data.t          = system.p.t;
    data.dt         = system.p.dt;
    data.iteration  = system.iteration;
    data.rng_step   = (Type::uint32)solver->rngStep();

    // Gather every matrix the run actually writes: the active, guard-allowed
    // slots selected by `--output` (the `& output` set by default), complex and
    // real, every allocated group. FFT scratch is included when its filter is
    // scheduled; a scratch that was never allocated is skipped. This mirrors
    // Solver::outputMatrices() so the archive reproduces the on-disk output set.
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

        // FFT scratch/mask: a full-grid tagged buffer, not a subgrid DeviceMatrix.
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

        // Every allocated group (`KEY`, `KEY_1`, ...).
        if ( h.complex_mat ) {
            const Type::uint32 groups = h.complex_mat->matrixCount();
            for ( Type::uint32 g = 0; g < groups; ++g ) {
                const std::string name = g == 0 ? base : base + "_" + std::to_string( g );
                addComplex( name, h.complex_mat->getFullMatrix( /*sync=*/true, g ) );
            }
        } else if ( h.real_mat ) {
            const Type::uint32 groups = h.real_mat->matrixCount();
            for ( Type::uint32 g = 0; g < groups; ++g ) {
                const std::string name = g == 0 ? base : base + "_" + std::to_string( g );
                addReal( name, h.real_mat->getFullMatrix( /*sync=*/true, g ) );
            }
        }
    }

    (void)err;
    return true;
}

std::vector<std::string> buildProjectDiff( const std::string& project_runstring,
                                           const std::string& current_runstring ) {
    // Parse each runstring into key -> value lines (first token = key, rest =
    // the value; a leading '-' flag has no value). Straightforward because a
    // config.runstring is one directive per line.
    auto parse = []( const std::string& rs, std::map<std::string, std::string>& out ) {
        std::istringstream lines( rs );
        std::string        line;
        while ( std::getline( lines, line ) ) {
            std::istringstream iss( line );
            std::string        key, val;
            if ( !( iss >> key ) || key[0] == '#' ) continue;
            std::getline( iss, val );
            if ( !val.empty() && val[0] == ' ' ) val.erase( 0, 1 ); // leading space after key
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

} // namespace PHOENIX

