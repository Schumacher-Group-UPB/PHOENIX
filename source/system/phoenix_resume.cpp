#include "system/phoenix_resume.hpp"

#include "core/types.hpp"
#include "dsl/kernel_format.hpp"
#include "misc/commandline_io.hpp"
#include "session/simulation_session.hpp"
#include "solver/solver.hpp"
#include "system/system_parameters.hpp"

#include <iostream>
#include <utility>

namespace PHOENIX {

namespace {

// Upload a single complex wavefunction/reservoir matrix to the solver (A2 resume).
// Only the physical state is restored: the RK stage buffers are scratch and are
// recomputed on the next iterate, so restoring them is unnecessary (and unsafe if
// the corresponding matrix is not allocated). setFromHost is a no-op on a matrix
// that was never constructed, so gating by the run's feature flags is enough.
void restoreComplexMatrix( Solver& solver, const PhoenixMatrix& m ) {
    auto& mc = solver.matrix;
    const auto& data = m.complex_data;
    if ( m.name == "wavefunction_plus" )   mc.wavefunction_plus.setFromHost( data );
    else if ( m.name == "wavefunction_minus" ) mc.wavefunction_minus.setFromHost( data );
    else if ( m.name == "reservoir_plus" ) mc.reservoir_plus.setFromHost( data );
    else if ( m.name == "reservoir_minus" ) mc.reservoir_minus.setFromHost( data );
}

bool hasMismatchedGrid( const PhoenixLoadData& project, const SystemParameters& system ) {
    const std::size_t want_nr = system.p.N_r;
    const std::size_t want_nc = system.p.N_c;
    for ( const auto& m : project.matrices )
        if ( m.rows != want_nr || m.cols != want_nc ) return true;
    return false;
}

} // namespace

bool applyLoadedProject( SimulationSession& session, const LoadDirective& directive, std::string& err ) {
    PhoenixLoadData project;
    if ( !PhoenixProject::load( directive.file, project, err ) ) return false;

    SystemParameters& system = session.system();
    Solver*           solver = session.solver();
    if ( !solver ) {
        err = "--load: solver not initialized";
        return false;
    }

    // Convert-on-mismatch (D-A2-5): if the saved grid differs from this run's,
    // interpolate (physical equivalence, not bit-exact).
    if ( !project.matrices.empty() && hasMismatchedGrid( project, system ) ) {
        const std::vector<int> want_N = { (int)system.p.N_c, (int)system.p.N_r };
        if ( !PhoenixProject::convertMatrices( project, DSL::precisionCeilingName( system.precision ),
                                               want_N, err ) ) {
            return false;
        }
        std::cout << PHOENIX::CLIO::prettyPrint(
            "--load: saved grid differs from the current run; matrices were interpolated (physical equivalence)",
            PHOENIX::CLIO::Control::Info ) << std::endl;
    }

    // Replay: recompute from t=0. The config is already applied via the CLI
    // precedence path; just load the embedded timeline so the anchors re-fire.
    if ( directive.replay ) {
        if ( !project.timeline_json.empty() && system.timeline.events.empty() ) {
            if ( !system.timeline.loadFromString( project.timeline_json ) ) {
                err = "--load replay: failed to parse timeline.json";
                return false;
            }
        }
        return true;
    }

    // Resume (default): restore the clock + RNG stream + matrices.
    if ( project.state.present ) {
        system.p.t        = (Type::real)project.state.t;
        system.iteration  = (Type::uint32)project.state.iteration;
        if ( project.state.dt > 0.0 ) system.p.dt = (Type::real)project.state.dt;

        const std::string want_engine = project.state.rng_engine.empty() ? system.rng_engine : project.state.rng_engine;
        if ( want_engine != system.rng_engine ) {
            std::cout << PHOENIX::CLIO::prettyPrint(
                "--load: saved RNG engine '" + want_engine + "' differs from '"
                + system.rng_engine + "'; noise stream is restored as physical equivalence only",
                PHOENIX::CLIO::Control::Info ) << std::endl;
        } else {
            solver->reseedRandomNumberGenerator( (Type::uint32)project.state.rng_seed );
            solver->setRngStep( project.state.rng_step );
        }
    }

    if ( !loadExcludes( directive, "matrices" ) ) {
        for ( const auto& m : project.matrices ) {
            if ( m.is_complex ) restoreComplexMatrix( *solver, m );
        }
        // A resize/migration invalidates the recorded execution plan? The plan is
        // keyed by geometry; the grid is unchanged after a same-grid resume, so no
        // re-record is needed. (convertMatrices does not change the run's grid.)
    }

    return true;
}

bool buildEndRunSaveData( SimulationSession& session, PhoenixSaveData& data, std::string& err ) {
    SystemParameters& system = session.system();
    Solver*           solver = session.solver();

    data = PhoenixSaveData{};
    data.profile     = PhoenixProfile::ConfigState;
    data.runstring   = system.toRunstring();
    data.precision   = DSL::precisionCeilingName( system.precision );
    data.backend     = system.backend;
    data.N           = { (int)system.p.N_c, (int)system.p.N_r };
    data.subgrids    = { (int)system.p.subgrids_columns, (int)system.p.subgrids_rows };
    data.L           = { system.p.L_x, system.p.L_y };
    data.iterator    = system.iterator;
    data.rng_engine  = system.rng_engine;
    data.rng_seed    = system.random_seed;

    if ( !solver ) {
        data.profile = PhoenixProfile::ConfigOnly; // no state/matrices to capture
        return true;
    }

    data.has_state  = true;
    data.t          = system.p.t;
    data.dt         = system.p.dt;
    data.iteration  = system.iteration;
    data.rng_step   = (Type::uint32)solver->rngStep();

    // Gather the live physical state (host fp64). getFullMatrix() returns an
    // empty vector for a matrix that was never allocated, which gates the gather.
    auto gather_complex = [&]( DeviceMatrix<Type::complex>& m, const char* name ) {
        Type::host_vector<Type::complex> hv = m.getFullMatrix( /*sync=*/true );
        if ( hv.empty() ) return;
        PhoenixMatrix pm;
        pm.name = name;
        pm.rows = (std::size_t)system.p.N_r;
        pm.cols = (std::size_t)system.p.N_c;
        pm.is_complex = true;
        pm.complex_data = std::move( hv );
        data.matrices.push_back( std::move( pm ) );
    };

    gather_complex( solver->matrix.wavefunction_plus, "wavefunction_plus" );
    if ( system.use_twin_mode ) gather_complex( solver->matrix.wavefunction_minus, "wavefunction_minus" );
    if ( system.use_reservoir ) {
        gather_complex( solver->matrix.reservoir_plus, "reservoir_plus" );
        if ( system.use_twin_mode ) gather_complex( solver->matrix.reservoir_minus, "reservoir_minus" );
    }

    (void)err;
    return true;
}

} // namespace PHOENIX
