#ifdef SFML_RENDER

#include "gui/windows/snapshot_manager.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <thread>
#include "solver/solver.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "system/parameter_registry.hpp"
#include "system/definition/active_system.hpp"
#include "system/phoenix_project.hpp"
#include <nlohmann/json.hpp>

namespace PHOENIX::Gui {

namespace {

// The snapshot's parameter JSON is one flat object: the general keys whose
// descriptors expose a KernelParameters field via kernel_member (keyed by CLI
// key, e.g. "--tstep"), plus the declared non-derived system parameters (keyed
// by declaration name, e.g. "gamma_c" — the same keys older snapshots used).
// Derived values are recomputed from the base values, so they are not stored.
std::string kernelParamsToJson( const SystemParameters::KernelParameters& params,
                                const std::map<std::string, ParamValue>& system_values ) {
    nlohmann::json j = nlohmann::json::object();
    for ( const auto& d : ParameterRegistry::all() ) {
        if ( d.kernel_member && d.cli_key ) j[d.cli_key] = params.*( d.kernel_member );
    }
    for ( const auto& [name, v] : system_values ) {
        if ( const auto* r = std::get_if<Type::real>( &v ) ) j[name] = *r;
        else if ( const auto* i = std::get_if<int>( &v ) ) j[name] = *i;
        else if ( const auto* b = std::get_if<bool>( &v ) ) j[name] = *b;
        else if ( const auto* s = std::get_if<std::string>( &v ) ) j[name] = *s;
    }
    return j.dump();
}

void applyKernelParamsFromJson( SystemParameters::KernelParameters& params,
                                std::map<std::string, ParamValue>& system_values, const std::string& json ) {
    if ( json.empty() ) return;
    auto j = nlohmann::json::parse( json, nullptr, false );
    if ( j.is_discarded() || !j.is_object() ) return;
    for ( const auto& d : ParameterRegistry::all() ) {
        if ( !d.kernel_member || !d.cli_key ) continue;
        const auto it = j.find( d.cli_key );
        if ( it != j.end() && it->is_number() ) params.*( d.kernel_member ) = it->get<Type::real>();
    }
    // Declared system parameters of the ACTIVE system (a key the active system
    // does not declare is ignored).
    for ( const System::ParameterDecl& d : System::activeDocument().params ) {
        if ( d.derived_formula ) continue;
        const auto it = j.find( d.name );
        if ( it == j.end() ) continue;
        if ( it->is_number() ) system_values[d.name] = ParamValue{ it->get<Type::real>() };
        else if ( it->is_boolean() ) system_values[d.name] = ParamValue{ it->get<bool>() };
        else if ( it->is_string() ) system_values[d.name] = ParamValue{ it->get<std::string>() };
    }
}

// The declared (non-derived) system parameters of the active system.
std::map<std::string, ParamValue> captureSystemValues( const SystemParameters& sys ) {
    std::map<std::string, ParamValue> out;
    for ( const System::ParameterDecl& d : System::activeDocument().params ) {
        if ( d.derived_formula || !sys.hasSystemValue( d.name ) ) continue;
        out[d.name] = sys.systemValue( d.name );
    }
    return out;
}

// Adopt one matrix component of a live snapshot (empty vector = absent).
void addSnapshotMatrix( PhoenixSnapshot& ph, const std::string& name,
                        const Type::host_vector<Type::complex>& v, Type::uint32 N_c,
                        Type::uint32 N_r ) {
    if ( v.empty() ) return;
    PhoenixMatrix m;
    m.name     = name;
    m.rows     = N_r;
    m.cols     = N_c;
    m.is_complex = true;
    m.complex_data = v;
    ph.matrices.push_back( std::move( m ) );
}

} // namespace

PhoenixSnapshot toPhoenixSnapshot( const SnapshotManager::Snapshot& s ) {
    PhoenixSnapshot ph;
    ph.label      = s.label;
    ph.time       = s.time;
    ph.N_c        = s.N_c;
    ph.N_r        = s.N_r;
    ph.envelopes  = s.envelopes;
    ph.params_json = kernelParamsToJson( s.params, s.system_values );
    for ( const auto& [name, v] : s.states ) addSnapshotMatrix( ph, name, v, s.N_c, s.N_r );
    return ph;
}

SnapshotManager::Snapshot fromPhoenixSnapshot( const PhoenixSnapshot& ph ) {
    SnapshotManager::Snapshot s;
    s.label   = ph.label;
    s.time    = ph.time;
    s.N_c     = ph.N_c;
    s.N_r     = ph.N_r;
    s.storage = SnapshotStorage::RAM;
    s.envelopes = ph.envelopes;
    applyKernelParamsFromJson( s.params, s.system_values, ph.params_json );
    for ( const auto& m : ph.matrices )
        if ( m.is_complex ) s.states[m.name] = m.complex_data;
    return s;
}

namespace {

// Unique-ish file stem for one snapshot component, e.g. "snap_0001_t50_wf_plus".
std::string snapshotStem( const std::string& label, const std::string& component ) {
    std::string stem;
    for ( char c : label ) stem += ( std::isalnum( (unsigned char)c ) ? c : '_' );
    return "snap_" + stem + "_" + component;
}

// Writes one complex matrix in the PHOENIX txt format (same header/row layout
// as FileHandler::outputMatrixToFile) so loadMatrixFromFile round-trips it.
void writeSnapshotFile( const std::string& path, const Type::host_vector<Type::complex>& data,
                        Type::uint32 N_c, Type::uint32 N_r, double t ) {
    std::ofstream out( path, std::ios::out );
    if ( !out.is_open() ) {
        PHOENIX::print::error( "Unable to open snapshot file '" + path + "'" );
        return;
    }
    out << "# SIZE " << N_c << " " << N_r << " LX 0 LY 0 DX 0 DY 0 TIME " << t << " :: PHOENIX_ MATRIX\n";
    std::stringstream ss;
    for ( size_t i = 0; i < data.size(); i++ ) ss << Math::real( data[i] ) << " ";
    ss << "\n";
    for ( size_t i = 0; i < data.size(); i++ ) ss << Math::imag( data[i] ) << " ";
    ss << "\n";
    out << ss.str();
    out.flush();
    out.close();
}

// Async disk save: copies the host vectors then writes them on a background
// thread so the GUI thread never blocks on disk I/O. One file per state
// component, keyed by its declared name; the returned `state_paths` map is the
// same keying.
std::map<std::string, std::string> saveSnapshotAsync(
        const std::string& dir, const std::string& label,
        std::map<std::string, Type::host_vector<Type::complex>> data,
        Type::uint32 N_c, Type::uint32 N_r, double t ) {
    std::map<std::string, std::string> paths;
    for ( const auto& [name, v] : data ) {
        if ( v.empty() ) continue;
        paths[name] = dir + "/" + snapshotStem( label, name ) + ".txt";
    }
    std::thread( [=]() {
        for ( const auto& [name, v] : data ) {
            const auto it = paths.find( name );
            if ( it != paths.end() && !v.empty() ) writeSnapshotFile( it->second, v, N_c, N_r, t );
        }
    } ).detach();
    return paths;
}

void removeSnapshotFiles( const SnapshotManager::Snapshot& s ) {
    for ( const auto& [name, path] : s.state_paths )
        if ( !path.empty() ) std::filesystem::remove( path );
}

} // namespace

void SnapshotManager::take( Solver& solver ) {
    auto& sys = solver.system;
    auto& mat = solver.matrix;

    Snapshot s;
    s.time    = sys.p.t;
    s.label   = "t = " + std::to_string( sys.p.t ) + " ps";
    // Two snapshots at the same simulation time would collide on label AND
    // disk stem — disambiguate with an ordinal suffix.
    int dup = 0;
    std::string base = s.label;
    const auto exists = [&]( const std::string& lbl ) {
        for ( const auto& ex : snapshots )
            if ( ex.label == lbl ) return true;
        return false;
    };
    while ( exists( s.label ) ) s.label = base + " (" + std::to_string( ++dup ) + ")";
    s.storage = storage_mode;
    // Stamp the geometry: restoreSelected() refuses a snapshot whose grid does
    // not match the live one, which is only reachable because a GUI session can
    // stop and relaunch with a different --N while the snapshot list survives.
    s.N_c = sys.p.N_c;
    s.N_r = sys.p.N_r;

    // Always capture host-side (device -> host once, stored as host_vector), one
    // entry per active state component (arbitrary count).
    for ( const MatrixContainer::StateComponent& c : mat.components() )
        s.states[c.name] = c.current->getHostVector();

    // Full-state capture: envelope runstrings + kernel params so a restore
    // can reconstruct the declared `& envelope` layout and physics.
    for ( const System::EnvelopeSlot& slot : sys.envelope_registry.slots() ) {
        if ( !slot.envelope || slot.envelope->size() == 0 ) continue;
        s.envelopes[slot.name] = slot.envelope->toRunstring( slot.name );
    }
    s.params = sys.kernel_parameters;
    s.system_values = captureSystemValues( sys );

    // Disk (or Both): async-write to <outputPath>/snapshots/.
    if ( storage_mode == SnapshotStorage::Disk || storage_mode == SnapshotStorage::Both ) {
        std::filesystem::create_directories( sys.filehandler.outputPath + "snapshots" );
        s.state_paths = saveSnapshotAsync( sys.filehandler.outputPath + "snapshots", s.label,
                                           s.states, sys.p.N_c, sys.p.N_r, s.time );
    }
    // RAM (or Both): keep the host vectors. Pure Disk: drop them (loaded on restore).
    if ( storage_mode == SnapshotStorage::Disk ) s.states.clear();

    snapshots.push_back( std::move( s ) );
    selected = (int)snapshots.size() - 1;

    // Configurable cap: drop the oldest snapshot(s) when the cap is exceeded and
    // notify. The freshly taken snapshot is always the newest, so it can never
    // be the one trimmed.
    if ( max_snapshots < 1 ) max_snapshots = 1;
    if ( (int)snapshots.size() > max_snapshots ) {
        while ( (int)snapshots.size() > max_snapshots ) {
            removeSnapshotFiles( snapshots.front() );
            snapshots.erase( snapshots.begin() );
        }
        selected = (int)snapshots.size() - 1;
        PHOENIX::print::info( "Snapshot cap (" + std::to_string( max_snapshots ) +
                             ") reached; oldest snapshot(s) trimmed." );
    }

    PHOENIX::print::info( "Snapshot taken!" );
}

std::size_t SnapshotManager::storedBytes() const {
    std::size_t total = 0;
    for ( const auto& s : snapshots )
        for ( const auto& [name, v] : s.states ) total += v.size() * sizeof( Type::complex );
    return total;
}

SnapshotManager::Snapshot SnapshotManager::captureLive( Solver& solver ) {
    auto& sys = solver.system;
    auto& mat = solver.matrix;

    Snapshot s;
    s.time  = sys.p.t;
    s.label = "live state";
    s.N_c   = sys.p.N_c;
    s.N_r   = sys.p.N_r;
    for ( const MatrixContainer::StateComponent& c : mat.components() )
        s.states[c.name] = c.current->getHostVector();
    return s;
}

void SnapshotManager::removeSelected( Solver& ) {
    if ( !hasSelection() ) return;
    removeSnapshotFiles( snapshots[selected] );
    snapshots.erase( snapshots.begin() + selected );
    if ( selected >= (int)snapshots.size() )
        selected = (int)snapshots.size() - 1;
    PHOENIX::print::info( "Snapshot deleted." );
}

void SnapshotManager::restoreSelected( Solver& solver, int reset_flags ) {
    if ( !hasSelection() ) return;
    auto& sys = solver.system;
    auto& mat = solver.matrix;
    auto& s   = snapshots[selected];

    // Geometry gate. Snapshots outlive their run (Stop keeps the list, and the
    // next launch may carry a different --N), but their host vectors are sized
    // for the grid they were taken on. Restoring across a size change could only
    // be done by resizing or truncating, and either would silently hand back a
    // state that is not the one that was captured — so refuse instead. A
    // snapshot with N_c == 0 (unknown grid) is not checked.
    if ( s.N_c != 0 && ( s.N_c != sys.p.N_c || s.N_r != sys.p.N_r ) ) {
        PHOENIX::print::error( "Cannot restore snapshot '" + s.label + "': it was taken on a " +
                             std::to_string( s.N_c ) + "x" + std::to_string( s.N_r ) +
                             " grid, but the current run uses " + std::to_string( sys.p.N_c ) + "x" +
                             std::to_string( sys.p.N_r ) +
                             ". Relaunch with the original grid size to restore it." );
        return;
    }

    // Disk-only snapshots: load files into the RAM fields before restoring.
    loadToRam( solver, s );

    const bool do_params    = ( reset_flags & PHOENIX::SystemParameters::ResetParams ) != 0;
    const bool do_envelopes = ( reset_flags & PHOENIX::SystemParameters::ResetEnvelopes ) != 0;

    // Parameters first: they feed the envelope rebuild below. Unlike "Reset to
    // Initial", a snapshot restore must adopt the SNAPSHOT's captured values,
    // not the run-start ones, so s.params / s.system_values are applied directly
    // instead of resetSimulationState() (which restores initial_*).
    //
    // The solver-derived grid geometry is preserved exactly as
    // resetSimulationState() does: initial_kernel_parameters is snapshotted
    // before Solver::initialize() derives the halo/subgrid layout, so reverting
    // those fields would make every kernel read garbage.
    if ( do_params ) {
        const Type::uint32 saved_halo_size       = sys.kernel_parameters.halo_size;
        const Type::uint32 saved_subgrid_N_c     = sys.kernel_parameters.subgrid_N_c;
        const Type::uint32 saved_subgrid_N_r     = sys.kernel_parameters.subgrid_N_r;
        const Type::uint32 saved_subgrid_N2      = sys.kernel_parameters.subgrid_N2;
        const Type::uint32 saved_subgrid_N2_halo = sys.kernel_parameters.subgrid_N2_with_halo;
        const Type::uint32 saved_subgrid_row_off = sys.kernel_parameters.subgrid_row_offset;

        sys.kernel_parameters = s.params;
        for ( const auto& [name, v] : s.system_values )
            sys.setSystemValue( name, v );

        sys.kernel_parameters.halo_size            = saved_halo_size;
        sys.kernel_parameters.subgrid_N_c          = saved_subgrid_N_c;
        sys.kernel_parameters.subgrid_N_r          = saved_subgrid_N_r;
        sys.kernel_parameters.subgrid_N2           = saved_subgrid_N2;
        sys.kernel_parameters.subgrid_N2_with_halo = saved_subgrid_N2_halo;
        sys.kernel_parameters.subgrid_row_offset   = saved_subgrid_row_off;
        sys.evaluateDerivedFormulas();
        // Parity with the old resetSimulationState() path: re-queue the timeline
        // replay when parameters are restored.
        sys.timeline.resetReplay();
    }

    // Rebuild envelope MATRICES from the restored definitions, into EXISTING
    // storage. ensureMatrix() grows a slot whose group count changed since the
    // snapshot; that is the only device reallocation on this path, and the
    // caller rebuilds the GUI registries afterwards.
    //
    // Deliberately NOT initializeMatricesFromSystem(): that reconstructs every
    // DeviceMatrix, which invalidates the panel/envelope registry pointers (the
    // GUI holds raw DeviceMatrix*) and frees memory the recorded execution plan
    // still references. reinitializeEnvelopeMatrices() re-evaluates into the
    // current storage, exactly like restoreInitial().
    if ( do_envelopes ) {
        for ( const auto& [key, run] : s.envelopes )
            sys.rebuildEnvelope( key, run );
        for ( const System::EnvelopeSlot& slot : sys.envelope_registry.slots() ) {
            if ( !slot.envelope || slot.envelope->size() == 0 ) continue;
            solver.ensureMatrix( slot.name, std::max( 1, slot.envelope->groupSize() ) );
        }
        reinitializeEnvelopeMatrices( solver );
    }

    // A restore can flip a presence guard (the snapshot's envelopes/parameters
    // versus the current run's), materializing a state that was gated off.
    // Reconcile BEFORE the state restore loop so a newly allocated component is
    // filled from the snapshot rather than left at its default.
    solver.refreshGuardsAndReconcile();

    // Restore the state into BOTH the current and the step buffer, matched by
    // component name. The buffer copy matters: the next swapBuffers() would
    // otherwise bring stale propagated data back as the active wavefunction.
    for ( const MatrixContainer::StateComponent& c : mat.components() ) {
        const auto it = s.states.find( c.name );
        if ( it == s.states.end() || it->second.empty() ) continue;
        c.current->setFromHost( it->second );
        if ( c.buffer ) c.buffer->setFromHost( it->second );
    }
    sys.p.t = s.time;
    PHOENIX::print::info( "Restored snapshot: " + s.label );
}

void SnapshotManager::restoreInitial( Solver& solver, int reset_flags ) {
    // Truth table for "Reset to Initial":
    //   ResetMatrices  -> restore wavefunction/reservoir (current + buffers) from
    //                     initial_state_* / initial_reservoir_*; zero the RK / FFT
    //                     scratch; pump/pulse/potential/fft_mask UNTOUCHED.
    //   ResetParams    -> restore kernel_parameters from the startup snapshot.
    //   ResetEnvelopes -> rebuild pump/pulse/potential/fft_mask matrices (and
    //                     refresh the initial_state_* / initial_reservoir_* host
    //                     buffers) from the startup envelope definitions.
    //   Any flag       -> t = 0 and the execution plan is re-recorded.
    auto& sys = solver.system;
    auto& mat = solver.matrix;

    const bool do_matrices  = reset_flags & PHOENIX::SystemParameters::ResetMatrices;
    const bool do_params    = reset_flags & PHOENIX::SystemParameters::ResetParams;
    const bool do_envelopes = reset_flags & PHOENIX::SystemParameters::ResetEnvelopes;

    if ( !do_matrices && !do_params && !do_envelopes ) return;

    // 1. Parameters and envelope DEFINITIONS first: a rebuild must use the
    //    restored values, not the ones the user has been editing at runtime.
    if ( do_params || do_envelopes )
        sys.resetSimulationState( reset_flags & ( PHOENIX::SystemParameters::ResetParams | PHOENIX::SystemParameters::ResetEnvelopes ) );

    // 2. Envelope MATRICES rebuilt from those definitions. Also refreshes the
    //    initial-state / initial-reservoir host buffers, so a matrix restore that
    //    follows produces a genuinely fresh start under the current parameters.
    if ( do_envelopes )
        reinitializeEnvelopeMatrices( solver );

    // A reset can flip a guard back to the startup state (parameters and/or
    // envelopes restored to their launch values), which may allocate or retire
    // a gated component — reconcile before restoring the state.
    solver.refreshGuardsAndReconcile();

    // 3. Simulation STATE: scratch zeroed, state restored, per declared
    //    component (arbitrary count).
    if ( do_matrices ) {
        // Zero SCRATCH matrices first. After an inf/NaN blow-up, stale values in
        // the RK stage matrices, the error matrix, the FFT working buffers and the
        // RNG buffers re-infect the first step. Deliberately NOT the envelope
        // fields: pump/pulse/potential/fft_mask are INPUTS to the step, not state,
        // and zeroing them would delete the pump the run needs.
        for ( const MatrixContainer::StateComponent& c : mat.components() ) {
            if ( c.kstage ) c.kstage->zeroDevice();
            if ( c.fft ) c.fft->zeroDevice();
        }
        mat.rk_error.zeroDevice();
        for ( const MatrixContainer::RegenField& rf : mat.regenFields() ) {
            if ( rf.grid ) rf.grid->zeroDevice();
            if ( rf.full ) rf.full->zeroDevice();
        }

        // Restore each state into BOTH the current and the buffer matrices. The
        // buffer copy matters: the next swapBuffers() would otherwise bring stale
        // propagated data back as the active wavefunction.
        for ( const MatrixContainer::StateComponent& c : mat.components() ) {
            if ( !c.initial ) continue;
            c.current->setFromHost( *c.initial );
            c.buffer->setFromHost( *c.initial );
        }
    }

    // 4. Time and plan re-record.
    sys.p.t = 0.0;
    solver.parameters_are_dirty.store( true );

    // Console summary of what the reset actually touched.
    std::string parts;
    if ( do_matrices )  parts += "matrices";
    if ( do_params )    parts += ( parts.empty() ? "" : ", " ) + std::string( "params" );
    if ( do_envelopes ) parts += ( parts.empty() ? "" : ", " ) + std::string( "envelopes" );
    PHOENIX::print::info( "Reset to Initial (" + parts + ")!" );
}

void SnapshotManager::loadToRam( Solver& solver, Snapshot& s ) {
    if ( s.storage != SnapshotStorage::Disk && s.storage != SnapshotStorage::Both )
        return; // already has RAM data
    if ( !s.states.empty() )
        return; // already loaded

    auto& fh   = solver.system.filehandler;
    const auto N = (size_t)solver.system.p.N_c * solver.system.p.N_r;

    auto loadIfExists = [&]( const std::string& path, Type::host_vector<Type::complex>& out ) {
        if ( path.empty() || !std::filesystem::exists( path ) ) return;
        // Guard: the file header may declare a different grid than the current
        // run. loadMatrixFromFile writes up to 2*N_elements — never load into a
        // buffer sized for a different grid. Verify the header first.
        {
            std::ifstream f( path );
            std::string line;
            if ( !f.is_open() || !std::getline( f, line ) ) return;
            std::istringstream iss( line );
            std::string word;
            std::vector<std::string> tok;
            while ( iss >> word ) tok.push_back( word );
            if ( tok.size() < 4 || tok[0] != "#" || tok[1] != "SIZE" ) return;
            const size_t Nc = (size_t)std::atoll( tok[2].c_str() );
            const size_t Nr = (size_t)std::atoll( tok[3].c_str() );
            // Per-dimension, not just the element count: a 128x256 file has as
            // many elements as the live 256x128 grid but a different row layout.
            if ( Nc == 0 || Nr == 0 || Nc != (size_t)solver.system.p.N_c ||
                 Nr != (size_t)solver.system.p.N_r )
                return; // grid mismatch — don't corrupt current state
        }
        out.resize( N );
        fh.loadMatrixFromFile( path, out.data() );
    };
    for ( const auto& [name, path] : s.state_paths ) {
        Type::host_vector<Type::complex> v;
        loadIfExists( path, v );
        if ( !v.empty() ) s.states[name] = std::move( v );
    }
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
