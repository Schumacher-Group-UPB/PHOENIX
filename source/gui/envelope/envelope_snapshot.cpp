/**
 * @file envelope_snapshot.cpp
 * @brief Host-side data access of the envelope editor: matrix files an envelope names and a target matrix's host data.
 * Kept apart from envelope_model.cpp so the component conversion links without a file handler or a device.
 */

#ifdef SFML_RENDER

#include "gui/envelope/envelope_model.hpp"

#include <algorithm>
#include <exception>

#include "system/filehandler.hpp"

namespace PHOENIX::Gui {

bool loadEnvelopeFiles( Envelope& env, FileHandler& filehandler, const Envelope::Dimensions& dim, std::string& error ) {
    const auto named = []( const std::vector<std::string>& paths ) {
        return std::any_of( paths.begin(), paths.end(), []( const std::string& s ) { return !s.empty(); } );
    };
    if ( !named( env.load_path ) && !named( env.load_path_temporal ) ) return true;
    try {
        env.prepareCache( filehandler, dim );
    } catch ( const std::exception& e ) {
        error = e.what();
        return false;
    }
    return true;
}

void loadMatrixSnapshot( EnvelopeEditorPanel& p, const EnvelopeDescriptor& desc ) {
    p.matrix_snapshot.clear();
    p.matrix_snapshot_is_real = false;
    if ( desc.host_target ) {
        p.matrix_snapshot.assign( desc.host_target->begin(), desc.host_target->end() );
    } else if ( desc.cmplx_target ) {
        const auto& hv = desc.cmplx_target->getHostVector();
        p.matrix_snapshot.assign( hv.begin(), hv.end() );
    } else if ( desc.real_target ) {
        const auto& hv = desc.real_target->getHostVector();
        p.matrix_snapshot.resize( hv.size() );
        for ( size_t i = 0; i < hv.size(); ++i )
            p.matrix_snapshot[i] = Type::complex{ hv[i], 0 };
        p.matrix_snapshot_is_real = true;
    }
}

}

#endif
