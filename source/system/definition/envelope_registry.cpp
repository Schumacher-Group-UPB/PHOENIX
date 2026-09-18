// C1 subplan 08 — EnvelopeRegistry construction and target resolution.
//
// Host-only and backend-neutral. See include/system/definition/
// envelope_registry.hpp for the model.

#include "system/definition/envelope_registry.hpp"

namespace PHOENIX::System {

namespace {

bool isMinusName( const std::string& name ) {
    return name.size() >= 6 && name.compare( name.size() - 6, 6, "_minus" ) == 0;
}

Envelope::Polarization derivedPolarization( const std::string& matrix ) {
    return isMinusName( matrix ) ? Envelope::Polarization::Minus : Envelope::Polarization::Plus;
}

} // namespace

Envelope::Polarization EnvelopeRegistry::polarizationFromString( const std::string& s ) {
    if ( s == "plus" )  return Envelope::Polarization::Plus;
    if ( s == "minus" ) return Envelope::Polarization::Minus;
    return Envelope::Polarization::Both; // "both" and empty
}

void EnvelopeRegistry::build( const SystemDocument& doc, const Lookup& lookup, const Parse& parse ) {
    slots_.clear();
    index_.clear();
    owned_.clear();
    slots_.reserve( doc.envelopes.size() );

    for ( const EnvelopeSlotDecl& d : doc.envelopes ) {
        EnvelopeSlot s;
        s.name = d.name;
        s.target_matrix = d.target_matrix;
        s.polarization = d.polarization.empty() ? Envelope::Polarization::Both
                                                : polarizationFromString( d.polarization );
        s.is_complex = d.is_complex;
        s.spatial = d.spatial;
        s.temporal = d.temporal;
        s.amplitude = d.amplitude;
        s.group = d.group;
        s.line = d.line;

        Envelope* e = lookup ? lookup( d.name ) : nullptr;
        if ( !e && parse ) {
            owned_.push_back( std::make_unique<Envelope>( parse( s ) ) );
            e = owned_.back().get();
        }
        s.envelope = e;

        index_[s.name] = (int)slots_.size();
        slots_.push_back( std::move( s ) );
    }
}

Envelope* EnvelopeRegistry::envelope( const std::string& name ) const {
    const EnvelopeSlot* s = slot( name );
    return s ? s->envelope : nullptr;
}

std::vector<int> EnvelopeRegistry::temporalSlots() const {
    std::vector<int> out;
    for ( std::size_t i = 0; i < slots_.size(); ++i )
        if ( slots_[i].amplitude ) out.push_back( (int)i );
    return out;
}

std::vector<EnvelopeTarget> EnvelopeRegistry::targets( const SystemDocument& doc, const EnvelopeSlot& s ) const {
    std::vector<EnvelopeTarget> out;

    // Base set: the named matrix plus every matrix sharing its `group` tag.
    std::vector<std::string> names;
    const MatrixDecl* base = doc.matrix( s.target_matrix );
    if ( base && base->group ) {
        for ( const MatrixDecl& m : doc.matrices )
            if ( m.group && *m.group == *base->group ) names.push_back( m.name );
    }
    if ( names.empty() ) names.push_back( s.target_matrix );

    for ( const std::string& n : names ) {
        const Envelope::Polarization pol = derivedPolarization( n );
        if ( s.polarization != Envelope::Polarization::Both && s.polarization != pol )
            continue;
        out.push_back( EnvelopeTarget{ n, pol } );
    }
    return out;
}

} // namespace PHOENIX::System
