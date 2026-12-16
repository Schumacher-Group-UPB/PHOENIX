/**
 * @file vk_kernel_layout.cpp
 * @brief Turns slangc reflection JSON into a kernel's Vulkan binding layout.
 *
 * Pure JSON to layout, with no Vulkan types, so it is unit-testable without a device.
 */

#include "backend/vulkan/vk_kernel_layout.hpp"

#include <algorithm>
#include <stdexcept>

#include <nlohmann/json.hpp>
#include <cstddef>

namespace PHOENIX::VK {

namespace {

using nlohmann::json;

/**
 * @brief Throws a parse error prefixed with the function name.
 * @param[in] what [const std::string&] Parse failure description.
 * @throws std::runtime_error always.
 */
[[noreturn]] void fail( const std::string& what ) {
    throw std::runtime_error( "parseKernelLayout: " + what );
}

/**
 * @brief Appends the binding (or push constant) described by one parameter.
 * Reflection field indices are relative to their struct, so `base` accumulates the
 * enclosing index while a struct parameter is flattened into one binding per member.
 * Parameters without a binding are system values and are skipped, not rejected.
 * @param[in] param [const json&] Reflection JSON object of one entry-point parameter.
 * @param[in] prefix [const std::string&] Name prefix accumulated while flattening nested structs.
 * @param[in] base [std::uint32_t] Binding index accumulated from the enclosing structs.
 * @param[in,out] out [KernelLayout&] Layout the binding or push constant is appended to.
 */
void collect( const json& param, const std::string& prefix, std::uint32_t base, KernelLayout& out ) {
    const auto name_it = param.find( "name" );
    const std::string name =
        prefix + ( name_it != param.end() && name_it->is_string() ? name_it->get<std::string>() : std::string( "?" ) );

    const auto binding_it = param.find( "binding" );
    if ( binding_it == param.end() || !binding_it->is_object() )
        return;

    const std::string kind = binding_it->value( "kind", std::string{} );

    if ( kind == "uniform" ) {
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

    const auto type_it = param.find( "type" );
    if ( type_it != param.end() && type_it->value( "kind", std::string{} ) == "struct" ) {
        const auto fields = type_it->find( "fields" );
        if ( fields == type_it->end() || !fields->is_array() )
            fail( "struct parameter '" + name + "' has no fields" );
        for ( const json& field : *fields )
            collect( field, name + ".", index, out );
        return;
    }

    out.bindings.push_back( KernelBinding{ name, 0u, index } );
}

}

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

    for ( std::size_t i = 1; i < layout.bindings.size(); ++i )
        if ( layout.bindings[i].set == layout.bindings[i - 1].set &&
             layout.bindings[i].binding == layout.bindings[i - 1].binding )
            fail( "parameters '" + layout.bindings[i - 1].name + "' and '" + layout.bindings[i].name +
                  "' both claim set " + std::to_string( layout.bindings[i].set ) + " binding " +
                  std::to_string( layout.bindings[i].binding ) );

    return layout;
}

}
