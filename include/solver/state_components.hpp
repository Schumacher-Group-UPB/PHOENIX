#pragma once

/**
 * @file state_components.hpp
 * @brief Component-selection primitives for the solver state.
 *
 * A declared `state` matrix is one component of the solver state. Selecting one
 * for a step verb or a solver operation is `(component index, BufferRole)`.
 *
 * The index is into the ordered declared-state list resolved once at startup
 * (`MatrixRegistry::stateComponents()` / `MatrixContainer::components()`);
 * nothing here is looked up per step, and no virtual dispatch is involved.
 * Host-only and backend-neutral — safe for the host compiler in a Vulkan-only
 * build.
 */

namespace PHOENIX {

/**
 * @brief Which side of a component's current<->buffer pair a reference selects.
 *
 * `Current` is the current buffer, `Buffer` the step buffer.
 */
enum class BufferRole { Current, Buffer };

/** A reference to one declared state component and one of its two buffers. */
struct ComponentRef {
    int index = -1; ///< into the ordered state component list
    BufferRole role = BufferRole::Current; ///< which of the component's two buffers is selected

    /** @brief Default-construct an unbound reference. */
    ComponentRef() = default;

    /**
     * @brief Construct a reference to component @p i's @p r buffer.
     * @param i  index into the ordered state component list.
     * @param r  which of the component's two buffers to select.
     */
    ComponentRef( int i, BufferRole r ) : index( i ), role( r ) {}
};

} // namespace PHOENIX
