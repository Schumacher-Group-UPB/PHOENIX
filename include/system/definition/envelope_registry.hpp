#pragma once

/**
 * @file envelope_registry.hpp
 * @brief The declared envelope-slot registry.
 *
 * An envelope is declared with `& envelope` on an input/auxiliary matrix. There
 * is no separate `-- Envelopes --` section and no target/polarization/group
 * model: one slot per `& envelope` matrix, named after the matrix. This module
 * resolves each declaration against an owned `Envelope` (populated by
 * `--envelope <slot> ...`) and answers the two questions the solver needs:
 *
 *   - which slots contribute a per-step temporal amplitude vector
 *     (`temporalSlots()`), and
 *   - which concrete matrix a slot writes (`targets()`).
 *
 * Host-only and backend-neutral. The `Envelope` objects are owned here; no device
 * memory is touched.
 */

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "system/definition/system_document.hpp"
#include "system/envelope.hpp"

namespace PHOENIX::System {

/** @brief One declared envelope slot, resolved. */
struct EnvelopeSlot {
    std::string name;   ///< = the `& envelope` matrix name.
    std::string matrix; ///< The matrix the slot writes (same as `name`).
    bool is_complex = true; ///< Element family of the target matrix.
    bool temporal = false;  ///< True when the slot contributes a temporal profile.
    int line = 0;           ///< Source line of the declaration.

    Envelope* envelope = nullptr; ///< Owned by the registry.
};

/**
 * @brief A concrete matrix a slot writes.
 *
 * A slot has exactly one target (its own matrix), at `Polarization::Both`; kept
 * as a list for the upload/output/GUI call sites.
 */
struct EnvelopeTarget {
    std::string matrix; ///< Target matrix name.
    Envelope::Polarization polarization = Envelope::Polarization::Both; ///< Polarization written.
};

/**
 * @brief The ordered set of `& envelope` slots declared by a document, each
 *        bound to an owned `Envelope`.
 *
 * Move-only: the owned `Envelope` objects are addressed by the returned
 * `EnvelopeSlot::envelope` pointers, so copying would invalidate them.
 */
class EnvelopeRegistry {
   public:
    /** @brief Default constructor. */
    EnvelopeRegistry() = default;
    /** @brief Move-only: slots address the owned envelopes by pointer. */
    EnvelopeRegistry( const EnvelopeRegistry& ) = delete;
    EnvelopeRegistry& operator=( const EnvelopeRegistry& ) = delete;
    /** @brief Move constructor. */
    EnvelopeRegistry( EnvelopeRegistry&& ) = default;
    /** @brief Move assignment. */
    EnvelopeRegistry& operator=( EnvelopeRegistry&& ) = default;

    /**
     * @brief Build the ordered slot list from `doc`.
     *
     * One slot per `& envelope` matrix, with an owned empty Envelope that
     * `parseEnvelopeSlots()` fills.
     */
    void build( const SystemDocument& doc );

    /** @brief The ordered slots. */
    const std::vector<EnvelopeSlot>& slots() const { return slots_; }
    /** @brief True when no slots were built. */
    bool empty() const { return slots_.empty(); }
    /** @brief Number of slots. */
    std::size_t size() const { return slots_.size(); }

    /** @brief Index of the slot named `name`, or -1. */
    int find( const std::string& name ) const {
        const auto it = index_.find( name );
        return it == index_.end() ? -1 : it->second;
    }
    /** @brief The slot named `name`, or nullptr. */
    const EnvelopeSlot* slot( const std::string& name ) const {
        const int i = find( name );
        return i < 0 ? nullptr : &slots_[(std::size_t)i];
    }
    /** @brief The slot at `index`. */
    const EnvelopeSlot& slot( std::size_t index ) const { return slots_[index]; }

    /**
     * @brief Mutable Envelope of a slot (used by `rebuildEnvelope` and the GUI). Null
     * when the slot is unknown.
     */
    Envelope* envelope( const std::string& name ) const;

    /**
     * @brief Indices of the slots that contribute a per-step amplitude vector.
     *
     * Every `& envelope` matrix gets an auto-synthesized `<slot>_amp` pair, so
     * every slot is a temporal slot; a slot whose envelope has no temporal
     * components simply yields an empty amplitude vector.
     */
    std::vector<int> temporalSlots() const;

    /** @brief The single concrete matrix `s` writes. */
    std::vector<EnvelopeTarget> targets( const EnvelopeSlot& s ) const;
    /** @brief Overload kept for callers that also hold the document. */
    std::vector<EnvelopeTarget> targets( const SystemDocument&, const EnvelopeSlot& s ) const {
        return targets( s );
    }

   private:
    std::vector<EnvelopeSlot> slots_;   ///< The ordered slots.
    std::unordered_map<std::string, int> index_; ///< name -> slots_ index.
    std::vector<std::unique_ptr<Envelope>> owned_; ///< Owned envelopes the slots point into.
};

} // namespace PHOENIX::System
