/**
 * @file parameter_editor.cpp
 * @brief The apply path of registry edits made in the Properties window.
 */

#ifdef SFML_RENDER

#include "gui/core/parameter_editor.hpp"

#include <cstring>
#include <variant>

#include "solver/solver.hpp"

#include "gui/core/gui_context.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/notifications.hpp"
#include "gui/core/parameter_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/envelope/envelope_registry.hpp"

namespace PHOENIX::Gui {

std::string ParameterEditor::keyOf( const ParameterDescriptor& d ) {
    if ( d.cli_key ) return std::string( d.cli_key );
    return d.display_name ? std::string( d.display_name ) : std::string();
}

void ParameterEditor::captureDefaults( SystemParameters& sys ) {
    saved_defaults_.capture( sys );
}

const ParamValue* ParameterEditor::staged( const ParameterDescriptor& d ) const {
    if ( live ) return nullptr;
    const auto it = pending_.find( keyOf( d ) );
    return it == pending_.end() ? nullptr : &it->second;
}

void ParameterEditor::propose( GuiContext& ctx, const ParameterDescriptor& d, const ParamValue& v, bool coalesce ) {
    if ( ctx.paramEditContext() == ParamEditContext::Setup || live ) {
        commit( ctx, d, v, coalesce );
        return;
    }
    pending_[keyOf( d )] = v;
}

void ParameterEditor::cancel( GuiContext& ctx, const ParameterDescriptor& d, const ParamValue& v ) {
    if ( ctx.paramEditContext() == ParamEditContext::Setup ) {
        if ( d.set ) d.set( ctx.system(), v );
        return;
    }
    if ( live ) {
        if ( !d.get || !( d.get( ctx.system() ) == v ) ) commit( ctx, d, v, true );
        ctx.timeline_recorder.cancelGesture( keyOf( d ) );
        return;
    }
    if ( d.get && d.get( ctx.system() ) == v ) pending_.erase( keyOf( d ) );
    else                                       pending_[keyOf( d )] = v;
}

void ParameterEditor::commit( GuiContext& ctx, const ParameterDescriptor& d, const ParamValue& v, bool coalesce ) {
    auto&                  sys      = ctx.system();
    const ParamEditContext edit_ctx = ctx.paramEditContext();

    if ( edit_ctx == ParamEditContext::Setup ) {
        if ( d.set ) d.set( sys, v );
        return;
    }
    if ( d.requires_restart ) {
        ctx.notifications.push( NotificationLevel::Warning, "Needs a restart",
                                std::string( d.display_name ? d.display_name : keyOf( d ) ) +
                                    " applies at the next launch. Stop the run to change it." );
        return;
    }

    ScopedSolverPause pause( ctx.solver_ctl );

    if ( d.cli_key && std::strcmp( d.cli_key, "--rngEngine" ) == 0 ) {
        const std::string chosen = std::get<std::string>( v );
        if ( ctx.hasSolver() ) ctx.solver().setRngEngine( chosen );
        else if ( d.set )      d.set( sys, v );
        ctx.solver_ctl.markParametersDirty();
        ctx.timeline_recorder.record( EventCategory::Parameter, d.cli_key, chosen, sys.iteration, sys.p.t );
        return;
    }
    const bool noise_was_active = sys.evaluateStochastic();
    if ( d.set ) d.set( sys, v );
    ctx.solver_ctl.markParametersDirtyDebounced();
    if ( d.cli_key && std::strcmp( d.cli_key, "--seed" ) == 0 && ctx.hasSolver() )
        ctx.solver().reseedRandomNumberGenerator( sys.random_seed );
    if ( noise_was_active && !sys.evaluateStochastic() && ctx.hasSolver() ) ctx.solver().clearRandomNumberBuffer();
    if ( ctx.hasSolver() && ctx.solver().refreshGuardsAndReconcile() ) {
        ctx.matrices.build( ctx.solver() );
        ctx.envelopes.build( ctx.solver() );
    }
    if ( coalesce )
        ctx.timeline_recorder.beginOrContinueGesture( EventCategory::Parameter, d.cli_key, paramValueToString( v ),
                                                      sys.iteration, sys.p.t );
    else
        ctx.timeline_recorder.record( EventCategory::Parameter, d.cli_key, paramValueToString( v ), sys.iteration,
                                      sys.p.t );
}

void ParameterEditor::applyStaged( GuiContext& ctx ) {
    if ( pending_.empty() ) return;
    for ( const auto& d : ParameterRegistry::all() ) {
        const auto it = pending_.find( keyOf( d ) );
        if ( it != pending_.end() && d.set ) commit( ctx, d, it->second );
    }
    pending_.clear();
}

bool ParameterEditor::canRevert( SystemParameters& sys, const ParameterDescriptor& d ) const {
    if ( pending_.count( keyOf( d ) ) ) return true;
    return d.set && saved_defaults_.differs( sys, d );
}

bool ParameterEditor::revert( GuiContext& ctx, const ParameterDescriptor& d ) {
    if ( pending_.erase( keyOf( d ) ) ) return true;
    const ParamValue* saved = saved_defaults_.find( d );
    if ( !saved || !d.set || !canRevert( ctx.system(), d ) ) return false;
    commit( ctx, d, *saved );
    return true;
}

void ParameterEditor::revertToDefaults( GuiContext& ctx ) {
    auto& sys = ctx.system();
    if ( saved_defaults_.empty() ) captureDefaults( sys );
    ScopedSolverPause pause( ctx.solver_ctl );
    for ( const auto& d : ParameterRegistry::all() ) {
        if ( !d.runtime_updatable || d.requires_restart || !d.set ) continue;
        if ( const ParamValue* saved = saved_defaults_.find( d ) ) d.set( sys, *saved );
    }
    ctx.solver_ctl.markParametersDirty();
    pending_.clear();
    if ( ctx.hasSolver() && ctx.solver().refreshGuardsAndReconcile() ) {
        ctx.matrices.build( ctx.solver() );
        ctx.envelopes.build( ctx.solver() );
    }
}

}

#endif
