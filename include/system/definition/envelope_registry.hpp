#pragma once

// C1 subplan 08 — the declared envelope-slot registry.
//
// The `-- Envelopes --` section declares arbitrary slots (name, target matrix,
// polarization, spatial/temporal, amplitude). This module resolves each
// declaration against an `Envelope` (the built-in fixed members for the
// built-in slot names, an owned `Envelope` for anything else) and answers the
// two questions the solver needs:
//
//   * which slots contribute a per-step temporal amplitude vector
//     (`temporalSlots()`), and
//   * which concrete matrices a slot writes, and with which per-component
//     polarization filter (`targets()`).
//
// A slot's target set is its named matrix plus every matrix sharing that
// matrix's `group` tag (D-C1-36 / owner-reported gap 2026-09-18). This is what
// lets one `pulse` slot address gptetm's `pulse_plus` + `pulse_minus` twin set
// with the matching Plus/Minus polarization, while a `plus`-only slot fills
// just the plus side.
//
// Host-only and backend-neutral. The `Envelope` objects are borrowed (the
// built-ins live in `SystemParameters`) or owned here (arbitrary slots); no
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
    std::string name;
    std::string target_matrix;
    Envelope::Polarization polarization = Envelope::Polarization::Both;
    bool is_complex = true;
    bool spatial = true;
    bool temporal = false;
    bool amplitude = false;
    std::optional<int> group;
    int line = 0;

    Envelope* envelope = nullptr; // borrowed or owned by the registry
};

// A concrete matrix a slot writes, with the polarization to evaluate it at.
struct EnvelopeTarget {
    std::string matrix;
    Envelope::Polarization polarization = Envelope::Polarization::Plus;
};

class EnvelopeRegistry {
   public:
    // Built-in slot name -> existing Envelope (nullptr when not a built-in).
    using Lookup = std::function<Envelope*( const std::string& name )>;
    // Parse an arbitrary slot from the command line. Called only when `lookup`
    // returns nullptr.
    using Parse = std::function<Envelope( const EnvelopeSlot& slot )>;

    EnvelopeRegistry() = default;
    EnvelopeRegistry( const EnvelopeRegistry& ) = delete;
    EnvelopeRegistry& operator=( const EnvelopeRegistry& ) = delete;
    EnvelopeRegistry( EnvelopeRegistry&& ) = default;
    EnvelopeRegistry& operator=( EnvelopeRegistry&& ) = default;

    // Build the ordered slot list from `doc`. `lookup`/`parse` may be empty
    // (the slot then carries a null Envelope, which the caller skips).
    void build( const SystemDocument& doc, const Lookup& lookup, const Parse& parse );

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

    // Mutable Envelope of a slot (used by `rebuildEnvelope`). Null when the
    // slot is unknown or has no envelope.
    Envelope* envelope( const std::string& name ) const;

    // Indices of the slots that contribute a per-step amplitude vector.
    std::vector<int> temporalSlots() const;

    // The concrete matrices `s` writes, in declaration order, each with the
    // per-target polarization. The named matrix's `group` tag expands the set;
    // a slot with no matching group targets only its named matrix. The slot's
    // own `polarization` filters the set (`plus`/`minus` keep only that side).
    std::vector<EnvelopeTarget> targets( const SystemDocument& doc, const EnvelopeSlot& s ) const;

    static Envelope::Polarization polarizationFromString( const std::string& s );

   private:
    std::vector<EnvelopeSlot> slots_;
    std::unordered_map<std::string, int> index_;
    std::vector<std::unique_ptr<Envelope>> owned_;
};

} // namespace PHOENIX::System
