/**
 * @file snapshot_manager.cpp
 * @brief Snapshot capture, disk persistence and the full-state restore path.
 */

#ifdef SFML_RENDER

#include "gui/windows/snapshot_manager.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <future>
#include <iomanip>
#include <mutex>
#include <sstream>
#include "solver/solver.hpp"
#include "misc/commandline_io.hpp"
#include "misc/matrix_io.hpp"
#include "misc/print.hpp"
#include "system/filehandler.hpp"
#include "system/parameter_registry.hpp"
#include "system/definition/active_system.hpp"
#include "system/phoenix_project.hpp"
#include "system/zone_edit.hpp"
#include "system/envelope_runstring.hpp"
#include <nlohmann/json.hpp>

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Serialises the captured parameters into the snapshot's flat JSON object.
 * The object holds the general keys whose descriptors expose a KernelParameters
 * field (keyed by CLI key) plus the declared non-derived system parameters,
 * keyed by declaration name — the form older snapshots already used. Derived
 * values are recomputed from the base values, so they are not stored.
 * @param[in] params [const SystemParameters::KernelParameters&] Kernel parameters captured with the snapshot.
 * @param[in] system_values [const std::map<std::string, ParamValue>&] Declared system parameter values keyed by declaration name.
 * @return [std::string] Compact JSON object text.
 */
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

/**
 * @brief Restores kernel parameters and system values from a snapshot's JSON.
 * Only keys the active system declares are adopted, so a snapshot taken under
 * another system loads without inventing parameters.
 * @param[in,out] params [SystemParameters::KernelParameters&] Kernel parameters updated from keys present in the JSON.
 * @param[in,out] system_values [std::map<std::string, ParamValue>&] System values updated for declared, non-derived names present in the JSON.
 * @param[in] json [const std::string&] JSON object text; empty, unparsable or non-object input changes nothing.
 */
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
    for ( const System::ParameterDecl& d : System::activeDocument().params ) {
        if ( d.derived_formula ) continue;
        const auto it = j.find( d.name );
        if ( it == j.end() ) continue;
        if ( it->is_number() ) system_values[d.name] = ParamValue{ it->get<Type::real>() };
        else if ( it->is_boolean() ) system_values[d.name] = ParamValue{ it->get<bool>() };
        else if ( it->is_string() ) system_values[d.name] = ParamValue{ it->get<std::string>() };
    }
}

/**
 * @brief The declared, non-derived system parameters of the active system.
 * @param[in] sys [const SystemParameters&] System parameters to read the current values from.
 * @return [std::map<std::string, ParamValue>] Values keyed by declaration name; names the system has no value for are omitted.
 */
std::map<std::string, ParamValue> captureSystemValues( const SystemParameters& sys ) {
    std::map<std::string, ParamValue> out;
    for ( const System::ParameterDecl& d : System::activeDocument().params ) {
        if ( d.derived_formula || !sys.hasSystemValue( d.name ) ) continue;
        out[d.name] = sys.systemValue( d.name );
    }
    return out;
}

/**
 * @brief Adopts one matrix component of a live snapshot; an empty vector means absent.
 * @param[in,out] ph [PhoenixSnapshot&] Snapshot that receives the matrix.
 * @param[in] name [const std::string&] Matrix name.
 * @param[in] v [const Type::host_vector<Type::complex>&] Complex component data; an empty vector adds nothing.
 * @param[in] N_c [Type::uint32] Grid width in cells.
 * @param[in] N_r [Type::uint32] Grid height in cells.
 */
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

}

PhoenixSnapshot toPhoenixSnapshot( const SnapshotManager::Snapshot& s ) {
    PhoenixSnapshot ph;
    ph.label      = s.label;
    ph.time       = s.time;
    ph.N_c        = s.N_c;
    ph.N_r        = s.N_r;
    ph.envelopes  = s.envelopes;
    ph.params_json = kernelParamsToJson( s.params, s.system_values );
    for ( const auto& [name, v] : s.states ) addSnapshotMatrix( ph, name, v, s.N_c, s.N_r );
    ph.zones = Zones::formatZoneLines( s.zones );
    for ( const auto& [name, set] : s.levels ) ph.patches.push_back( PhoenixPatches{ name, set } );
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
    try {
        s.zones = Zones::parseZoneLines( ph.zones );
    } catch ( const std::exception& e ) {
        PHOENIX::print::warn( "Snapshot '" + ph.label + "': unreadable refinement zones, taken as none: " + e.what() );
    }
    for ( const auto& p : ph.patches ) s.levels[p.name] = p.set;
    return s;
}

namespace {

/**
 * @brief File stem for one snapshot component, derived from label and component.
 * @param[in] label [const std::string&] Snapshot label; characters other than letters and digits become underscores.
 * @param[in] component [const std::string&] State-component name appended to the stem.
 * @return [std::string] Stem of the form `snap_<label>_<component>`, without directory or extension.
 */
std::string snapshotStem( const std::string& label, const std::string& component ) {
    std::string stem;
    for ( char c : label ) stem += ( std::isalnum( (unsigned char)c ) ? c : '_' );
    return "snap_" + stem + "_" + component;
}

/**
 * @brief Writes one complex matrix through the shared matrix writer.
 * The txt header carries the grid extents, spacing and time exactly like the
 * solver's own matrix output, and the values are written at full round-trip
 * precision, so loadMatrixFromFile and probeMatrixFile read the file back.
 * @param[in] path [const std::string&] Destination file; failure is reported through print::error.
 * @param[in] data [const Type::host_vector<Type::complex>&] Matrix values.
 * @param[in] N_c [Type::uint32] Grid width in cells.
 * @param[in] N_r [Type::uint32] Grid height in cells.
 * @param[in] header [const FileHandler::Header&] Geometry and time written to the header line.
 */
void writeSnapshotFile( const std::string& path, const Type::host_vector<Type::complex>& data,
                        Type::uint32 N_c, Type::uint32 N_r, const FileHandler::Header& header ) {
    PHOENIX::Output::MatrixData m;
    m.complex = true;
    m.rows    = N_r;
    m.cols    = N_c;
    m.cdata.assign( data.begin(), data.end() );

    std::ostringstream geometry;
    geometry << std::setprecision( 17 ) << header;
    std::string error;
    if ( !PHOENIX::Output::writeMatrixFile( path, PHOENIX::Output::MatrixFormat::Txt, m, -1, geometry.str(), error ) )
        PHOENIX::print::error( "Unable to write snapshot file '" + path + "': " + error );
}

/**
 * @brief Deletes the snapshot's files, if it has any.
 * @param[in] s [const SnapshotManager::Snapshot&] Snapshot whose `state_paths` files are removed.
 */
void removeSnapshotFiles( const SnapshotManager::Snapshot& s ) {
    for ( const auto& [name, path] : s.state_paths )
        if ( !path.empty() ) std::filesystem::remove( path );
    for ( const auto& [name, path] : s.level_paths )
        if ( !path.empty() ) std::filesystem::remove( path );
}

/**
 * @brief Patch file of one component's level cores.
 * @param[in] dir [const std::string&] Snapshot directory.
 * @param[in] label [const std::string&] Snapshot label.
 * @param[in] component [const std::string&] State-component name.
 * @return [std::string] `<dir>/snap_<label>_<component>.patches.npz`.
 */
std::string snapshotLevelPath( const std::string& dir, const std::string& label, const std::string& component ) {
    return dir + "/" + snapshotStem( label, component ) + ".patches.npz";
}

}

std::map<std::string, std::string> SnapshotManager::saveAsync(
        const std::string& dir, const std::string& label,
        std::map<std::string, Type::host_vector<Type::complex>> data,
        std::map<std::string, Output::PatchSet> levels,
        Type::uint32 N_c, Type::uint32 N_r, const FileHandler::Header& header ) {
    std::map<std::string, std::string> paths;
    for ( const auto& [name, v] : data ) {
        if ( v.empty() ) continue;
        paths[name] = dir + "/" + snapshotStem( label, name ) + ".txt";
    }
    pending_writes_.erase( std::remove_if( pending_writes_.begin(), pending_writes_.end(),
                               []( std::future<void>& f ) {
                                   return f.wait_for( std::chrono::seconds( 0 ) ) == std::future_status::ready;
                               } ),
                           pending_writes_.end() );
    pending_writes_.push_back( std::async( std::launch::async, [=]() {
        for ( const auto& [name, v] : data ) {
            const auto it = paths.find( name );
            if ( it != paths.end() && !v.empty() ) writeSnapshotFile( it->second, v, N_c, N_r, header );
        }
        for ( const auto& [name, set] : levels ) {
            const std::string path = snapshotLevelPath( dir, label, name );
            std::string error;
            if ( !PHOENIX::Output::writeWholeFile( path, PHOENIX::Output::MatrixFormat::Npy, PHOENIX::Output::serializePatchesNpz( set ), error ) )
                PHOENIX::print::error( "Unable to write snapshot file '" + path + "': " + error );
        }
    } ) );
    return paths;
}

void SnapshotManager::finishWrites() {
    pending_writes_.clear();
}

SnapshotManager::Snapshot SnapshotManager::capture( Solver& solver, SnapshotStorage storage ) {
    auto& sys = solver.system;
    auto& mat = solver.matrix;

    Snapshot s;
    s.time    = sys.p.t;
    s.label   = "t = " + std::to_string( sys.p.t ) + " ps";
    s.storage = storage;
    s.N_c = sys.p.N_c;
    s.N_r = sys.p.N_r;

    for ( const MatrixContainer::StateComponent& c : mat.components() )
        s.states[c.name] = c.current->getHostVector();

    for ( const System::EnvelopeSlot& slot : sys.envelope_registry.slots() ) {
        if ( !slot.envelope || slot.envelope->size() == 0 ) continue;
        s.envelopes[slot.name] = EnvelopeText::clause( *slot.envelope, { slot.name } );
    }
    s.params = sys.kernel_parameters;
    s.system_values = captureSystemValues( sys );
    s.zones  = sys.zones;
    s.levels = solver.captureLevelCores();
    return s;
}

void SnapshotManager::add( Snapshot s, const SystemParameters& sys ) {
    int dup = 0;
    const std::string base = s.label;
    const auto exists = [&]( const std::string& lbl ) {
        for ( const auto& ex : snapshots )
            if ( ex.label == lbl ) return true;
        return false;
    };
    while ( exists( s.label ) ) s.label = base + " (" + std::to_string( ++dup ) + ")";

    if ( s.storage == SnapshotStorage::Disk || s.storage == SnapshotStorage::Both ) {
        std::filesystem::create_directories( sys.filehandler.outputPath + "snapshots" );
        const std::string dir = sys.filehandler.outputPath + "snapshots";
        s.state_paths = saveAsync( dir, s.label, s.states, s.levels,
                                   s.N_c, s.N_r,
                                   FileHandler::Header( sys.p.L_x, sys.p.L_y, sys.p.dx, sys.p.dy, s.time, 0, 0, 0 ) );
        for ( const auto& [name, set] : s.levels ) s.level_paths[name] = snapshotLevelPath( dir, s.label, name );
    }
    if ( s.storage == SnapshotStorage::Disk ) {
        s.states.clear();
        s.levels.clear();
    }

    snapshots.push_back( std::move( s ) );
    selected = (int)snapshots.size() - 1;

    if ( max_snapshots < 1 ) max_snapshots = 1;
    if ( (int)snapshots.size() > max_snapshots ) {
        finishWrites();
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

void SnapshotManager::take( Solver& solver ) {
    add( capture( solver, storage_mode ), solver.system );
}

void SnapshotManager::enqueue( Snapshot s ) {
    std::lock_guard<std::mutex> lk( incoming_mutex_ );
    incoming_.push_back( std::move( s ) );
}

void SnapshotManager::drainIncoming( const SystemParameters& sys ) {
    std::vector<Snapshot> batch;
    {
        std::lock_guard<std::mutex> lk( incoming_mutex_ );
        batch.swap( incoming_ );
    }
    for ( Snapshot& s : batch ) add( std::move( s ), sys );
}

std::size_t SnapshotManager::storedBytes() const {
    std::size_t total = 0;
    for ( const auto& s : snapshots ) {
        for ( const auto& [name, v] : s.states ) total += v.size() * sizeof( Type::complex );
        for ( const auto& [name, set] : s.levels ) total += set.bytes();
    }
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
    finishWrites();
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

    if ( s.N_c != 0 && ( s.N_c != sys.p.N_c || s.N_r != sys.p.N_r ) ) {
        PHOENIX::print::error( "Cannot restore snapshot '" + s.label + "': it was taken on a " +
                             std::to_string( s.N_c ) + "x" + std::to_string( s.N_r ) +
                             " grid, but the current run uses " + std::to_string( sys.p.N_c ) + "x" +
                             std::to_string( sys.p.N_r ) +
                             ". Relaunch with the original grid size to restore it." );
        return;
    }

    loadToRam( solver, s );

    try {
        solver.setZones( s.zones );
    } catch ( const std::exception& e ) {
        PHOENIX::print::error( "Cannot restore snapshot '" + s.label + "': its refinement zones cannot be set up: " + e.what() );
        return;
    }

    const bool do_params    = ( reset_flags & PHOENIX::SystemParameters::ResetParams ) != 0;
    const bool do_envelopes = ( reset_flags & PHOENIX::SystemParameters::ResetEnvelopes ) != 0;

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
        sys.timeline.resetReplay();
    }

    if ( do_envelopes ) {
        for ( const auto& [key, run] : s.envelopes )
            sys.rebuildEnvelope( key, run );
        for ( const System::EnvelopeSlot& slot : sys.envelope_registry.slots() ) {
            if ( !slot.envelope || slot.envelope->size() == 0 ) continue;
            solver.ensureMatrix( slot.name, std::max( 1, slot.envelope->groupSize() ) );
        }
        reinitializeEnvelopeMatrices( solver );
    }

    solver.refreshGuardsAndReconcile();

    for ( const MatrixContainer::StateComponent& c : mat.components() ) {
        const auto it = s.states.find( c.name );
        if ( it == s.states.end() || it->second.empty() ) continue;
        c.current->setFromHost( it->second );
        if ( c.buffer ) c.buffer->setFromHost( it->second );
    }
    if ( solver.zoneHierarchy() ) {
        try {
            if ( s.levels.empty() ) {
                PHOENIX::print::info( "Snapshot '" + s.label + "' holds no refinement-level cores; the levels are interpolated from its base state." );
                solver.reinterpolateLevels();
            } else
                solver.applyLevelCores( s.levels );
        } catch ( const std::exception& e ) {
            PHOENIX::print::error( "Cannot restore the refinement levels of snapshot '" + s.label + "': " + e.what() );
            return;
        }
    }
    sys.p.t = s.time;
    PHOENIX::print::info( "Restored snapshot: " + s.label );
}

void SnapshotManager::restoreInitial( Solver& solver, int reset_flags ) {
    auto& sys = solver.system;
    auto& mat = solver.matrix;

    const bool do_matrices  = reset_flags & PHOENIX::SystemParameters::ResetMatrices;
    const bool do_params    = reset_flags & PHOENIX::SystemParameters::ResetParams;
    const bool do_envelopes = reset_flags & PHOENIX::SystemParameters::ResetEnvelopes;

    if ( !do_matrices && !do_params && !do_envelopes ) return;

    if ( do_matrices ) {
        try {
            solver.setZones( solver.initialZones() );
        } catch ( const std::exception& e ) {
            PHOENIX::print::error( "Cannot reset to the initial refinement zones: " + std::string( e.what() ) );
            return;
        }
    }

    if ( do_params || do_envelopes )
        sys.resetSimulationState( reset_flags & ( PHOENIX::SystemParameters::ResetParams | PHOENIX::SystemParameters::ResetEnvelopes ) );

    if ( do_envelopes )
        reinitializeEnvelopeMatrices( solver );

    solver.refreshGuardsAndReconcile();

    if ( do_matrices ) {
        for ( const MatrixContainer::StateComponent& c : mat.components() ) {
            if ( c.kstage ) c.kstage->zeroDevice();
            if ( c.fft ) c.fft->zeroDevice();
        }
        mat.rk_error.zeroDevice();
        for ( const MatrixContainer::RegenField& rf : mat.regenFields() ) {
            if ( rf.grid ) rf.grid->zeroDevice();
            if ( rf.full ) rf.full->zeroDevice();
        }

        for ( const MatrixContainer::StateComponent& c : mat.components() ) {
            if ( !c.initial ) continue;
            c.current->setFromHost( *c.initial );
            c.buffer->setFromHost( *c.initial );
        }
        try {
            solver.restoreInitialLevels();
        } catch ( const std::exception& e ) {
            PHOENIX::print::error( "Cannot reset the refinement levels: " + std::string( e.what() ) );
        }
    }

    sys.p.t = 0.0;
    solver.parameters_are_dirty.store( true );

    std::string parts;
    if ( do_matrices )  parts += "matrices";
    if ( do_params )    parts += ( parts.empty() ? "" : ", " ) + std::string( "params" );
    if ( do_envelopes ) parts += ( parts.empty() ? "" : ", " ) + std::string( "envelopes" );
    PHOENIX::print::info( "Reset to Initial (" + parts + ")!" );
}

void SnapshotManager::loadToRam( Solver& solver, Snapshot& s ) {
    if ( s.storage != SnapshotStorage::Disk && s.storage != SnapshotStorage::Both )
        return;
    if ( !s.states.empty() )
        return;

    for ( const auto& [name, path] : s.level_paths ) {
        std::vector<char> bytes;
        PHOENIX::Output::PatchSet set;
        std::string error;
        if ( PHOENIX::Output::readWholeFile( path, bytes, error ) && PHOENIX::Output::parsePatchesNpz( bytes, set, error ) )
            s.levels[name] = std::move( set );
        else
            PHOENIX::print::error( "Unable to read snapshot file '" + path + "': " + error );
    }

    auto& fh   = solver.system.filehandler;
    const auto N = (size_t)solver.system.p.N_c * solver.system.p.N_r;

    auto loadIfExists = [&]( const std::string& path, Type::host_vector<Type::complex>& out ) {
        if ( path.empty() || !std::filesystem::exists( path ) ) return;
        PHOENIX::Output::MatrixProbe probe;
        std::string                  error;
        if ( !PHOENIX::Output::probeMatrixFile( path, probe, error ) ||
             probe.cols != (size_t)solver.system.p.N_c || probe.rows != (size_t)solver.system.p.N_r )
            return;
        out.resize( N );
        fh.loadMatrixFromFile( path, out.data() );
    };
    for ( const auto& [name, path] : s.state_paths ) {
        Type::host_vector<Type::complex> v;
        loadIfExists( path, v );
        if ( !v.empty() ) s.states[name] = std::move( v );
    }
}

}

#endif
