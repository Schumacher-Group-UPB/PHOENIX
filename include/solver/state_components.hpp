#pragma once

/**
 * @file state_components.hpp
 * @brief Component-selection primitives for the solver state.
 *
 * A declared `state` matrix is one component of the solver state; selecting one is a
 * `(component index, BufferRole)` pair, resolved once at startup and never looked up per
 * step. Host-only and backend-neutral.
 */

namespace PHOENIX {

/**
 * @brief Which side of a component's current<->buffer pair a reference selects.
 *
 * `Current` is the current buffer, `Buffer` the step buffer.
 */
enum class BufferRole { Current, Buffer };

/**
 * @brief A reference to one declared state component and one of its two buffers.
 */
struct ComponentRef {
    int index = -1; ///< into the ordered state component list
    BufferRole role = BufferRole::Current; ///< which of the component's two buffers is selected

    /**
     * @brief Default-construct an unbound reference.
     */
    ComponentRef() = default;

    /**
     * @brief Construct a reference to component @p i's @p r buffer.
     * @param[in] i [int] Index into the ordered state component list.
     * @param[in] r [BufferRole] Which of the component's two buffers to select.
     */
    ComponentRef( int i, BufferRole r ) : index( i ), role( r ) {}
};

}
