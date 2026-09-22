#pragma once

// C1 subplan 19 — the declared envelope-slot registry.
//
// An envelope is declared with `& envelope` on an input/auxiliary matrix
// (D-C1-48). There is no separate `-- Envelopes --` section and no
// target/polarization/group model: one slot per `& envelope` matrix, named after
// the matrix. This module resolves each declaration against an owned `Envelope`
// (populated by `--envelope <slot> ...`) and answers the two questions the
// solver needs:
//
//   * which slots contribute a per-step temporal amplitude vector
//     (`temporalSlots()`), and
//   * which concrete matrix a slot writes (`targets()`).
//
// Host-only and backend-neutral. The `Envelope` objects are owned here; no
// device memory is touched.

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "system/definition/system_document.hpp"
#include "system/envelope.hpp"

namespace PHOENIX::System {

// One declared envelope slot, resolved.
struct EnvelopeSlot {
    std::string name;   // = the `& envelope` matrix name
    std::string matrix; // the matrix the slot writes (same as `name`)
    bool is_complex = true;
    bool temporal = false;
    int line = 0;

    Envelope* envelope = nullptr; // owned by the registry
};

// A concrete matrix a slot writes. Kept for the upload/output/GUI call sites;
// under subplan 19 a slot has exactly one target (its own matrix), at
// `Polarization::Both`.
struct EnvelopeTarget {
    std::string matrix;
    Envelope::Polarization polarization = Envelope::Polarization::Both;
};

class EnvelopeRegistry {
   public:
    EnvelopeRegistry() = default;
    EnvelopeRegistry( const EnvelopeRegistry& ) = delete;
    EnvelopeRegistry& operator=( const EnvelopeRegistry& ) = delete;
    EnvelopeRegistry( EnvelopeRegistry&& ) = default;
    EnvelopeRegistry& operator=( EnvelopeRegistry&& ) = default;

    // Build the ordered slot list from `doc`: one slot per `& envelope` matrix,
    // with an owned empty Envelope that `parseEnvelopeSlots()` fills.
    void build( const SystemDocument& doc );

    const std::vector<EnvelopeSlot>& slots() const { return slots_; }
    bool empty() const { return slots_.empty(); }
    std::size_t size() const { return slots_.size(); }

    int find( const std::string& name ) const {
        const auto it = index_.find( name );
        return it == index_.end() ? -1 : it->second;
    }
    const EnvelopeSlot* slot( const std::string& name ) const {
        const int i = find( name );
        return i < 0 ? nullptr : &slots_[(std::size_t)i];
    }
    const EnvelopeSlot& slot( std::size_t index ) const { return slots_[index]; }

    // Mutable Envelope of a slot (used by `rebuildEnvelope` and the GUI). Null
    // when the slot is unknown.
    Envelope* envelope( const std::string& name ) const;

    // Indices of the slots that contribute a per-step amplitude vector. Every
    // `& envelope` matrix gets an auto-synthesized `<slot>_amp` pair (D-C1-49),
    // so every slot is a temporal slot; a slot whose envelope has no temporal
    // components simply yields an empty amplitude vector.
    std::vector<int> temporalSlots() const;

    // The single concrete matrix `s` writes.
    std::vector<EnvelopeTarget> targets( const EnvelopeSlot& s ) const;
    std::vector<EnvelopeTarget> targets( const SystemDocument&, const EnvelopeSlot& s ) const {
        return targets( s );
    }

   private:
    std::vector<EnvelopeSlot> slots_;
    std::unordered_map<std::string, int> index_;
    std::vector<std::unique_ptr<Envelope>> owned_;
};

} // namespace PHOENIX::System
