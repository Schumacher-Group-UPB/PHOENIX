#ifdef SFML_RENDER

#include "source/gui/sfml/windows/snapshot_manager.hpp"

#include <iostream>
#include "solver/solver.hpp"
#include "misc/commandline_io.hpp"

namespace PHOENIX::Gui {

void SnapshotManager::handle( Solver& solver, bool take, bool restore_snap, bool restore_initial, bool delete_snap ) {
    auto& sys = solver.system;
    auto& mat = solver.matrix;

    if ( take ) {
        Snapshot s;
        s.time    = sys.p.t;
        s.label   = "t = " + std::to_string( sys.p.t ) + " ps";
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
        snapshots.push_back( std::move( s ) );
        selected = (int)snapshots.size() - 1;
        std::cout << CLIO::prettyPrint( "Snapshot taken!", CLIO::Control::Info ) << std::endl;
    }

    if ( delete_snap && hasSelection() ) {
        snapshots.erase( snapshots.begin() + selected );
        if ( selected >= (int)snapshots.size() )
            selected = (int)snapshots.size() - 1;
        std::cout << CLIO::prettyPrint( "Snapshot deleted.", CLIO::Control::Info ) << std::endl;
    }

    if ( restore_snap && selected >= 0 ) {
        const auto& s = snapshots[selected];
        mat.wavefunction_plus.setTo( s.wf_plus ).hostToDeviceSync();
        if ( sys.use_reservoir && !s.rv_plus.empty() )
            mat.reservoir_plus.setTo( s.rv_plus ).hostToDeviceSync();
        if ( sys.use_twin_mode ) {
            if ( !s.wf_minus.empty() )
                mat.wavefunction_minus.setTo( s.wf_minus ).hostToDeviceSync();
            if ( sys.use_reservoir && !s.rv_minus.empty() )
                mat.reservoir_minus.setTo( s.rv_minus ).hostToDeviceSync();
        }
        sys.p.t = s.time;
        std::cout << CLIO::prettyPrint( "Restored snapshot: " + s.label, CLIO::Control::Info ) << std::endl;
    }

    if ( restore_initial ) {
        mat.wavefunction_plus.setTo( mat.initial_state_plus ).hostToDeviceSync();
        // RK/adaptive buffers must be restored too, else the next swapBuffers()
        // brings stale propagated data back as the active wavefunction.
        mat.buffer_wavefunction_plus.setTo( mat.initial_state_plus ).hostToDeviceSync();
        if ( sys.use_reservoir ) {
            mat.reservoir_plus.setTo( mat.initial_reservoir_plus ).hostToDeviceSync();
            mat.buffer_reservoir_plus.setTo( mat.initial_reservoir_plus ).hostToDeviceSync();
        }
        if ( sys.use_twin_mode ) {
            mat.wavefunction_minus.setTo( mat.initial_state_minus ).hostToDeviceSync();
            mat.buffer_wavefunction_minus.setTo( mat.initial_state_minus ).hostToDeviceSync();
            if ( sys.use_reservoir ) {
                mat.reservoir_minus.setTo( mat.initial_reservoir_minus ).hostToDeviceSync();
                mat.buffer_reservoir_minus.setTo( mat.initial_reservoir_minus ).hostToDeviceSync();
            }
        }
        sys.p.t = 0.0;
        std::cout << CLIO::prettyPrint( "Reset to Initial!", CLIO::Control::Info ) << std::endl;
    }
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
