#pragma once

/**
 * @file envelope_registry.hpp
 * @brief The declared envelope-slot registry.
 *
 * One slot per `& envelope` matrix, named after the matrix. Host-only: the `Envelope`
 * objects are owned here and no device memory is touched.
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

/**
 * @brief One declared envelope slot, resolved.
 */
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
 * @note A slot has exactly one target; it stays a list for the upload, output and GUI
 * call sites.
 */
struct EnvelopeTarget {
    std::string matrix; ///< Target matrix name.
};

/**
 * @brief The ordered set of `& envelope` slots declared by a document, each bound to an
 * owned `Envelope`.
 * @note Move-only: `EnvelopeSlot::envelope` points into the owned objects, so a copy would
 * dangle.
 */
class EnvelopeRegistry {
   public:
    /**
     * @brief Default constructor.
     */
    EnvelopeRegistry() = default;
    /**
     * @brief Move-only: slots address the owned envelopes by pointer.
     */
    EnvelopeRegistry( const EnvelopeRegistry& ) = delete;
    /**
     * @brief Move-only: slots address the owned envelopes by pointer.
     * @return [EnvelopeRegistry&] TODO
     */
    EnvelopeRegistry& operator=( const EnvelopeRegistry& ) = delete;
    /**
     * @brief Move constructor.
     */
    EnvelopeRegistry( EnvelopeRegistry&& ) = default;
    /**
     * @brief Move assignment.
     * @return [EnvelopeRegistry&] TODO
     */
    EnvelopeRegistry& operator=( EnvelopeRegistry&& ) = default;

    /**
     * @brief Build the ordered slot list from @p doc, with an owned empty Envelope each
     * that `parseEnvelopeSlots()` fills.
     * Every `& envelope` matrix gets an auto-synthesised `<slot>_amp` pair, so the
     * slot is unconditionally temporal regardless of its declared types.
     * @param[in] doc [const SystemDocument&] TODO
     */
    void build( const SystemDocument& doc );

    /**
     * @brief The ordered slots.
     * @return [const std::vector<EnvelopeSlot>&] TODO
     */
    const std::vector<EnvelopeSlot>& slots() const { return slots_; }
    /**
     * @brief True when no slots were built.
     * @return [bool] TODO
     */
    bool empty() const { return slots_.empty(); }
    /**
     * @brief Number of slots.
     * @return [std::size_t] TODO
     */
    std::size_t size() const { return slots_.size(); }

    /**
     * @brief Index of the slot named `name`, or -1.
     * @param[in] name [const std::string&] TODO
     * @return [int] TODO
     */
    int find( const std::string& name ) const {
        const auto it = index_.find( name );
        return it == index_.end() ? -1 : it->second;
    }
    /**
     * @brief The slot named `name`, or nullptr.
     * @param[in] name [const std::string&] TODO
     * @return [const EnvelopeSlot*] TODO
     */
    const EnvelopeSlot* slot( const std::string& name ) const {
        const int i = find( name );
        return i < 0 ? nullptr : &slots_[(std::size_t)i];
    }
    /**
     * @brief The slot at `index`.
     * @param[in] index [std::size_t] TODO
     * @return [const EnvelopeSlot&] TODO
     */
    const EnvelopeSlot& slot( std::size_t index ) const { return slots_[index]; }

    /**
     * @brief Mutable Envelope of a slot (used by `rebuildEnvelope` and the GUI). Null
     * when the slot is unknown.
     * @param[in] name [const std::string&] TODO
     * @return [Envelope*] TODO
     */
    Envelope* envelope( const std::string& name ) const;

    /**
     * @brief Indices of the slots that contribute a per-step amplitude vector.
     * @return [std::vector<int>] TODO
     * @note Every slot is temporal, since each gets an auto-synthesized `<slot>_amp` pair;
     * a slot with no temporal components simply yields an empty vector.
     */
    std::vector<int> temporalSlots() const;

    /**
     * @brief The single concrete matrix @p s writes.
     * @param[in] s [const EnvelopeSlot&] TODO
     * @return [std::vector<EnvelopeTarget>] TODO
     */
    std::vector<EnvelopeTarget> targets( const EnvelopeSlot& s ) const;
    /**
     * @brief Overload kept for callers that also hold the document.
     * @param[in] s [const EnvelopeSlot&] TODO
     * @return [std::vector<EnvelopeTarget>] TODO
     */
    std::vector<EnvelopeTarget> targets( const SystemDocument&, const EnvelopeSlot& s ) const {
        return targets( s );
    }

   private:
    std::vector<EnvelopeSlot> slots_;   ///< The ordered slots.
    std::unordered_map<std::string, int> index_; ///< name -> slots_ index.
    std::vector<std::unique_ptr<Envelope>> owned_; ///< Owned envelopes the slots point into.
};

}

