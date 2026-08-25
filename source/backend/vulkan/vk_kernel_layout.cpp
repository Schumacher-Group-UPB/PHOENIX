// Kernel layout parsing (include/backend/vulkan/vk_kernel_layout.hpp).
// Pure JSON -> layout: no Vulkan types, so it is unit-testable without a device.

#include "backend/vulkan/vk_kernel_layout.hpp"

#include <algorithm>
#include <stdexcept>

#include <nlohmann/json.hpp>
#include <cstddef>

namespace PHOENIX::VK {

namespace {

using nlohmann::json;

[[noreturn]] void fail( const std::string& what ) {
    throw std::runtime_error( "parseKernelLayout: " + what );
}

// One entry-point parameter, or one field of a flattened struct parameter.
// `base` is the enclosing struct's descriptor index (0 at the top level), since
// field indices in the reflection are RELATIVE to their struct.
void collect( const json& param, const std::string& prefix, std::uint32_t base, KernelLayout& out ) {
    const auto name_it = param.find( "name" );
    const std::string name =
        prefix + ( name_it != param.end() && name_it->is_string() ? name_it->get<std::string>() : std::string( "?" ) );

    const auto binding_it = param.find( "binding" );
    if ( binding_it == param.end() || !binding_it->is_object() )
        return; // system values (SV_DispatchThreadID) carry no binding — not an error

    const std::string kind = binding_it->value( "kind", std::string{} );

    if ( kind == "uniform" ) {
        // A non-resource uniform: a physical-storage-buffer address in the
        // push-constant block (the Ptr<Ptr<T>> halo parameter).
        KernelPushConstant pc;
        pc.name = name;
        pc.offset = binding_it->value( "offset", 0u );
        pc.size = binding_it->value( "size", 0u );
        if ( pc.size == 0 ) fail( "uniform parameter '" + name + "' has zero size" );
        out.push_constant_size = std::max( out.push_constant_size, pc.offset + pc.size );
        out.push_constants.push_back( std::move( pc ) );
        return;
    }

    if ( kind != "descriptorTableSlot" )
        fail( "parameter '" + name + "' uses unsupported binding kind '" + kind +
              "' — the Vulkan launch path only knows storage-buffer descriptors and "
              "push-constant device addresses" );

    const std::uint32_t index = base + binding_it->value( "index", 0u );

    // A struct parameter (the `Arguments` block) is not itself a descriptor: it
    // is flattened into one binding per member, each member's index relative to
    // the struct's own index.
    const auto type_it = param.find( "type" );
    if ( type_it != param.end() && type_it->value( "kind", std::string{} ) == "struct" ) {
        const auto fields = type_it->find( "fields" );
        if ( fields == type_it->end() || !fields->is_array() )
            fail( "struct parameter '" + name + "' has no fields" );
        for ( const json& field : *fields )
            collect( field, name + ".", index, out );
        return;
    }

    out.bindings.push_back( KernelBinding{ name, /*set*/ 0u, index } );
}

} // namespace

KernelLayout parseKernelLayout( const std::string& reflection_json ) {
    json root;
    try {
        root = json::parse( reflection_json );
    } catch ( const std::exception& e ) {
        fail( std::string( "reflection JSON is not parseable: " ) + e.what() );
    }

    const auto entry_points = root.find( "entryPoints" );
    if ( entry_points == root.end() || !entry_points->is_array() || entry_points->empty() )
        fail( "reflection JSON contains no entry points" );
    // The DSL emits exactly one compute entry point per kernel.
    const json& entry = ( *entry_points )[0];

    KernelLayout layout;
    const auto params = entry.find( "parameters" );
    if ( params != entry.end() && params->is_array() )
        for ( const json& p : *params )
            collect( p, {}, 0u, layout );

    std::sort( layout.bindings.begin(), layout.bindings.end(),
               []( const KernelBinding& a, const KernelBinding& b ) {
                   return a.set != b.set ? a.set < b.set : a.binding < b.binding;
               } );

    // Two parameters on one binding would mean the reflection mapping above is
    // wrong; binding the second over the first would then silently feed a kernel
    // the wrong buffer, so refuse instead.
    for ( std::size_t i = 1; i < layout.bindings.size(); ++i )
        if ( layout.bindings[i].set == layout.bindings[i - 1].set &&
             layout.bindings[i].binding == layout.bindings[i - 1].binding )
            fail( "parameters '" + layout.bindings[i - 1].name + "' and '" + layout.bindings[i].name +
                  "' both claim set " + std::to_string( layout.bindings[i].set ) + " binding " +
                  std::to_string( layout.bindings[i].binding ) );

    return layout;
}

} // namespace PHOENIX::VK
