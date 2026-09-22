// C1 subplan 19 — EnvelopeRegistry construction and target resolution.
//
// Host-only and backend-neutral. See include/system/definition/
// envelope_registry.hpp for the model.

#include "system/definition/envelope_registry.hpp"

namespace PHOENIX::System {

namespace {

bool isComplexType( DSL::VectorType t ) {
    return t == DSL::VectorType::Complex32 || t == DSL::VectorType::Complex64;
}

} // namespace

void EnvelopeRegistry::build( const SystemDocument& doc ) {
    slots_.clear();
    index_.clear();
    owned_.clear();

    const std::vector<int> envs = doc.envelopeMatrices();
    slots_.reserve( envs.size() );
    owned_.reserve( envs.size() );

    for ( const int mi : envs ) {
        const MatrixDecl& d = doc.matrices[(std::size_t)mi];

        EnvelopeSlot s;
        s.name = d.name;
        s.matrix = d.name;
        s.temporal = true; // every `& envelope` matrix gets an auto amp pair
        s.line = d.line;
        s.is_complex = false;
        for ( DSL::VectorType t : d.types )
            if ( isComplexType( t ) ) { s.is_complex = true; break; }

        owned_.push_back( std::make_unique<Envelope>() );
        s.envelope = owned_.back().get();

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
        if ( slots_[i].temporal ) out.push_back( (int)i );
    return out;
}

std::vector<EnvelopeTarget> EnvelopeRegistry::targets( const EnvelopeSlot& s ) const {
    return { EnvelopeTarget{ s.matrix, Envelope::Polarization::Both } };
}

} // namespace PHOENIX::System
