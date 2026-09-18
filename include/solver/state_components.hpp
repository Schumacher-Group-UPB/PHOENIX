#pragma once

// C1 subplan 10 — component-selection primitives (D-C1-26).
//
// A declared `state` matrix is one component of the solver state. Selecting one
// for a step verb or a solver operation is `(component index, BufferRole)`,
// replacing the fixed `KInput{Wavefunction,BufferWavefunction,Reservoir,
// BufferReservoir}` enumeration.
//
// The index is into the ordered declared-state list resolved once at startup
// (`MatrixRegistry::stateComponents()` / `MatrixContainer::components()`);
// nothing here is looked up per step, and no virtual dispatch is involved.
// Host-only and backend-neutral — safe for the host compiler in a Vulkan-only
// build.

namespace PHOENIX {

// Which side of a component's current<->buffer pair a reference selects.
enum class BufferRole { Current, Buffer };

// A reference to one declared state component and one of its two buffers.
struct ComponentRef {
    int index = -1; // into the ordered state component list
    BufferRole role = BufferRole::Current;

    ComponentRef() = default;
    ComponentRef( int i, BufferRole r ) : index( i ), role( r ) {}
};

} // namespace PHOENIX
