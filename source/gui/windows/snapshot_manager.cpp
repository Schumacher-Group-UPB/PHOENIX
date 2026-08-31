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
#include "system/parameter_registry.hpp"
#include "system/phoenix_project.hpp"
#include <nlohmann/json.hpp>

namespace PHOENIX::Gui {

namespace {

// KernelParameters is a plain POD handed to the kernels; the only portable,
// registry-backed view of it is the set of real fields the descriptors expose
// via kernel_member. Serialise exactly those (the same set the snapshot-preview
// table reads), so save/restore can never drift from what the registry owns.
std::string kernelParamsToJson( const SystemParameters::KernelParameters& params ) {
    nlohmann::json j = nlohmann::json::object();
    for ( const auto& d : ParameterRegistry::all() ) {
        if ( d.kernel_member && d.cli_key ) j[d.cli_key] = params.*( d.kernel_member );
    }
    return j.dump();
}

void applyKernelParamsFromJson( SystemParameters::KernelParameters& params, const std::string& json ) {
    if ( json.empty() ) return;
    auto j = nlohmann::json::parse( json, nullptr, false );
    if ( j.is_discarded() || !j.is_object() ) return;
    for ( const auto& d : ParameterRegistry::all() ) {
        if ( !d.kernel_member || !d.cli_key ) continue;
        const auto it = j.find( d.cli_key );
        if ( it != j.end() && it->is_number() ) params.*( d.kernel_member ) = it->get<Type::real>();
    }
}

// Adopt one matrix component of a live snapshot (empty vector = absent).
template <typename Vec>
void addSnapshotMatrix( PhoenixSnapshot& ph, const char* name, const Vec& v, Type::uint32 N_c,
                        Type::uint32 N_r ) {
    if ( v.empty() ) return;
    PhoenixMatrix m;
    m.name     = name;
    m.rows     = N_r;
    m.cols     = N_c;
    m.is_complex = true;
    m.complex_data.assign( v.begin(), v.end() );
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
    ph.params_json = kernelParamsToJson( s.params );
    addSnapshotMatrix( ph, "wavefunction_plus",  s.wf_plus,  s.N_c, s.N_r );
    addSnapshotMatrix( ph, "wavefunction_minus", s.wf_minus, s.N_c, s.N_r );
    addSnapshotMatrix( ph, "reservoir_plus",     s.rv_plus,  s.N_c, s.N_r );
    addSnapshotMatrix( ph, "reservoir_minus",    s.rv_minus, s.N_c, s.N_r );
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
    applyKernelParamsFromJson( s.params, ph.params_json );
    for ( const auto& m : ph.matrices ) {
        if ( !m.is_complex ) continue;
        if ( m.name == "wavefunction_plus" )        s.wf_plus  = m.complex_data;
        else if ( m.name == "wavefunction_minus" )  s.wf_minus = m.complex_data;
        else if ( m.name == "reservoir_plus" )      s.rv_plus  = m.complex_data;
        else if ( m.name == "reservoir_minus" )     s.rv_minus = m.complex_data;
    }
    return s;
}

namespace {

// Unique-ish file stem for one snapshot component, e.g. "snap_0001_t50_wf_plus".
std::string snapshotStem( const std::string& label, const char* component ) {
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
        std::cout << PHOENIX::CLIO::prettyPrint( "Unable to open snapshot file '" + path + "'",
                                                 PHOENIX::CLIO::Control::Error ) << std::endl;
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
// thread so the GUI thread never blocks on disk I/O.
void saveSnapshotAsync( std::string dir, const std::string& label,
                        const Type::host_vector<Type::complex> wf_plus, const Type::host_vector<Type::complex> wf_minus,
                        const Type::host_vector<Type::complex> rv_plus, const Type::host_vector<Type::complex> rv_minus,
                        Type::uint32 N_c, Type::uint32 N_r, double t,
                        std::string& out_wf_plus, std::string& out_wf_minus,
                        std::string& out_rv_plus, std::string& out_rv_minus ) {
    const auto base = dir + "/" + snapshotStem( label, "" );
    out_wf_plus = base + "wf_plus.txt";
    out_wf_minus = base + "wf_minus.txt";
    out_rv_plus = base + "rv_plus.txt";
    out_rv_minus = base + "rv_minus.txt";

    std::thread( [=]() {
        if ( !wf_plus.empty() )  writeSnapshotFile( out_wf_plus, wf_plus, N_c, N_r, t );
        if ( !wf_minus.empty() ) writeSnapshotFile( out_wf_minus, wf_minus, N_c, N_r, t );
        if ( !rv_plus.empty() )  writeSnapshotFile( out_rv_plus, rv_plus, N_c, N_r, t );
        if ( !rv_minus.empty() ) writeSnapshotFile( out_rv_minus, rv_minus, N_c, N_r, t );
    } ).detach();
}

void removeSnapshotFiles( const SnapshotManager::Snapshot& s ) {
    for ( const std::string* p : { &s.path_wf_plus, &s.path_wf_minus, &s.path_rv_plus, &s.path_rv_minus } ) {
        if ( !p->empty() ) std::filesystem::remove( *p );
    }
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

    // Always capture host-side (device -> host once, stored as host_vector).
    s.wf_plus = mat.wavefunction_plus.getHostVector();
    s.rv_plus = sys.use_reservoir
        ? mat.reservoir_plus.getHostVector()
        : Type::host_vector<Type::complex>{};
    if ( sys.use_twin_mode ) {
        s.wf_minus = mat.wavefunction_minus.getHostVector();
        s.rv_minus = sys.use_reservoir
            ? mat.reservoir_minus.getHostVector()
            : Type::host_vector<Type::complex>{};
    }

    // Full-state capture: envelope runstrings + kernel params so a restore
    // can reconstruct the pulse/pump/potential layout and physics.
    const auto captureEnv = [&]( const char* key, const PHOENIX::Envelope& env ) {
        if ( env.size() > 0 ) s.envelopes[key] = env.toRunstring( key );
    };
    captureEnv( "pulse",            sys.pulse );
    captureEnv( "pump",             sys.pump );
    captureEnv( "potential",        sys.potential );
    captureEnv( "mask",             sys.mask );
    captureEnv( "fftMask",          sys.fft_mask );
    captureEnv( "initialState",     sys.initial_state );
    captureEnv( "initialReservoir", sys.initial_reservoir );
    s.params = sys.kernel_parameters;

    // Disk (or Both): async-write to <outputPath>/snapshots/.
    if ( storage_mode == SnapshotStorage::Disk || storage_mode == SnapshotStorage::Both ) {
        std::filesystem::create_directories( sys.filehandler.outputPath + "snapshots" );
        saveSnapshotAsync( sys.filehandler.outputPath + "snapshots", s.label,
                           s.wf_plus, s.wf_minus, s.rv_plus, s.rv_minus,
                           sys.p.N_c, sys.p.N_r, s.time,
                           s.path_wf_plus, s.path_wf_minus, s.path_rv_plus, s.path_rv_minus );
    }
    // RAM (or Both): keep the host vectors. Pure Disk: drop them (loaded on restore).
    if ( storage_mode == SnapshotStorage::Disk ) {
        s.wf_plus.clear(); s.wf_minus.clear(); s.rv_plus.clear(); s.rv_minus.clear();
    }

    snapshots.push_back( std::move( s ) );
    selected = (int)snapshots.size() - 1;

    // D-A2-15 configurable cap: drop the oldest snapshot(s) when the cap is
    // exceeded and notify. The freshly taken snapshot is always the newest, so
    // it can never be the one trimmed.
    if ( max_snapshots < 1 ) max_snapshots = 1;
    if ( (int)snapshots.size() > max_snapshots ) {
        while ( (int)snapshots.size() > max_snapshots ) {
            removeSnapshotFiles( snapshots.front() );
            snapshots.erase( snapshots.begin() );
        }
        selected = (int)snapshots.size() - 1;
        std::cout << CLIO::prettyPrint(
                         "Snapshot cap (" + std::to_string( max_snapshots ) +
                             ") reached; oldest snapshot(s) trimmed.",
                         CLIO::Control::Info )
                  << std::endl;
    }

    std::cout << CLIO::prettyPrint( "Snapshot taken!", CLIO::Control::Info ) << std::endl;
}

std::size_t SnapshotManager::storedBytes() const {
    std::size_t total = 0;
    for ( const auto& s : snapshots )
        total += ( s.wf_plus.size() + s.wf_minus.size() + s.rv_plus.size() + s.rv_minus.size() ) *
                 sizeof( Type::complex );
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
    s.wf_plus = mat.wavefunction_plus.getHostVector();
    s.rv_plus = sys.use_reservoir
        ? mat.reservoir_plus.getHostVector()
        : Type::host_vector<Type::complex>{};
    if ( sys.use_twin_mode ) {
        s.wf_minus = mat.wavefunction_minus.getHostVector();
        s.rv_minus = sys.use_reservoir
            ? mat.reservoir_minus.getHostVector()
            : Type::host_vector<Type::complex>{};
    }
    return s;
}

void SnapshotManager::removeSelected( Solver& ) {
    if ( !hasSelection() ) return;
    removeSnapshotFiles( snapshots[selected] );
    snapshots.erase( snapshots.begin() + selected );
    if ( selected >= (int)snapshots.size() )
        selected = (int)snapshots.size() - 1;
    std::cout << CLIO::prettyPrint( "Snapshot deleted.", CLIO::Control::Info ) << std::endl;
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
    // snapshot from before this field existed has N_c == 0 and is not checked.
    if ( s.N_c != 0 && ( s.N_c != sys.p.N_c || s.N_r != sys.p.N_r ) ) {
        std::cout << CLIO::prettyPrint(
                         "Cannot restore snapshot '" + s.label + "': it was taken on a " +
                             std::to_string( s.N_c ) + "x" + std::to_string( s.N_r ) +
                             " grid, but the current run uses " + std::to_string( sys.p.N_c ) + "x" +
                             std::to_string( sys.p.N_r ) +
                             ". Relaunch with the original grid size to restore it.",
                         CLIO::Control::Error )
                  << std::endl;
        return;
    }

    // Disk-only snapshots: load files into the RAM fields before restoring.
    loadToRam( solver, s );

    // Rebuild envelopes (if flagged) so the pulse/pump/potential layout
    // matches the snapshot — not just the wavefunction.
    if ( reset_flags & PHOENIX::SystemParameters::ResetEnvelopes ) {
        for ( const auto& [key, run] : s.envelopes )
            sys.rebuildEnvelope( key, run );
        // Re-evaluate all envelope matrices + reseed wavefunction/reservoir
        // from the (now restored) envelopes. Reconstructs device memory, so
        // the CUDA graph must be recaptured (parameters_are_dirty).
        solver.initializeMatricesFromSystem();
    }

    // Restore parameters (if flagged) from the snapshot.
    if ( reset_flags & PHOENIX::SystemParameters::ResetParams )
        sys.resetSimulationState( PHOENIX::SystemParameters::ResetParams );

    // Always restore the wavefunction/reservoir host data to the device.
    // Guard against empty data (e.g. disk load failed / grid mismatch) so a
    // broken snapshot can't wipe the live matrices.
    if ( !s.wf_plus.empty() )
        mat.wavefunction_plus.setFromHost( s.wf_plus );
    if ( sys.use_reservoir && !s.rv_plus.empty() )
        mat.reservoir_plus.setFromHost( s.rv_plus );
    if ( sys.use_twin_mode ) {
        if ( !s.wf_minus.empty() )
            mat.wavefunction_minus.setFromHost( s.wf_minus );
        if ( sys.use_reservoir && !s.rv_minus.empty() )
            mat.reservoir_minus.setFromHost( s.rv_minus );
    }
    sys.p.t = s.time;
    std::cout << CLIO::prettyPrint( "Restored snapshot: " + s.label, CLIO::Control::Info ) << std::endl;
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

    if ( !do_matrices && !do_params && !do_envelopes ) return; // nothing selected

    // 1. Parameters and envelope DEFINITIONS first: a rebuild must use the
    //    restored values, not the ones the user has been editing at runtime.
    if ( do_params || do_envelopes )
        sys.resetSimulationState( reset_flags & ( PHOENIX::SystemParameters::ResetParams | PHOENIX::SystemParameters::ResetEnvelopes ) );

    // 2. Envelope MATRICES rebuilt from those definitions. Also refreshes the
    //    initial-state / initial-reservoir host buffers, so a matrix restore that
    //    follows produces a genuinely fresh start under the current parameters.
    if ( do_envelopes )
        reinitializeEnvelopeMatrices( solver );

    // 3. Simulation STATE: scratch zeroed, wavefunction/reservoir restored.
    if ( do_matrices ) {
        auto zero = []( auto& m ) { m.zeroDevice(); };
        // Zero SCRATCH matrices and transient buffers first. After an inf/NaN
        // blow-up, stale values in the RK stage matrices, the error matrix, the
        // FFT working buffers and the RNG buffer re-infect the first step; wiping
        // them is the correct reason the old code zeroed "every device matrix".
        // Deliberately NOT the envelope fields: pump/pulse/potential/fft_mask are
        // INPUTS to the step, not state, and zeroing them (as the old code did)
        // deleted the pump the run needs. zeroDevice() covers halo padding and is
        // a no-op on matrices never constructed (feature flag off).
        zero( mat.k_wavefunction_plus );
        zero( mat.rk_error );
        if ( sys.use_reservoir )
            zero( mat.k_reservoir_plus );
        if ( mat.use_fft ) {
            mat.fft_plus.zeroDevice();
            mat.fft_display_plus.zeroDevice();
        }
        if ( sys.use_stochastic )
            mat.random_number.zeroDevice();
        if ( sys.use_twin_mode ) {
            zero( mat.k_wavefunction_minus );
            if ( sys.use_reservoir )
                zero( mat.k_reservoir_minus );
            if ( mat.use_fft ) {
                mat.fft_minus.zeroDevice();
                mat.fft_display_minus.zeroDevice();
            }
        }

        // Restore the wavefunction/reservoir into BOTH the current and the buffer
        // matrices. The buffer copy matters: the next swapBuffers() would
        // otherwise bring stale propagated data back as the active wavefunction.
        mat.wavefunction_plus.setFromHost( mat.initial_state_plus );
        mat.buffer_wavefunction_plus.setFromHost( mat.initial_state_plus );
        if ( sys.use_reservoir ) {
            mat.reservoir_plus.setFromHost( mat.initial_reservoir_plus );
            mat.buffer_reservoir_plus.setFromHost( mat.initial_reservoir_plus );
        }
        if ( sys.use_twin_mode ) {
            mat.wavefunction_minus.setFromHost( mat.initial_state_minus );
            mat.buffer_wavefunction_minus.setFromHost( mat.initial_state_minus );
            if ( sys.use_reservoir ) {
                mat.reservoir_minus.setFromHost( mat.initial_reservoir_minus );
                mat.buffer_reservoir_minus.setFromHost( mat.initial_reservoir_minus );
            }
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
    std::cout << CLIO::prettyPrint( "Reset to Initial (" + parts + ")!", CLIO::Control::Info ) << std::endl;
}

void SnapshotManager::loadToRam( Solver& solver, Snapshot& s ) {
    if ( s.storage != SnapshotStorage::Disk && s.storage != SnapshotStorage::Both )
        return; // already has RAM data
    if ( !s.wf_plus.empty() )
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
    loadIfExists( s.path_wf_plus, s.wf_plus );
    loadIfExists( s.path_wf_minus, s.wf_minus );
    loadIfExists( s.path_rv_plus, s.rv_plus );
    loadIfExists( s.path_rv_minus, s.rv_minus );
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
