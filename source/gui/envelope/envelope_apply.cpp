#ifdef SFML_RENDER

#include <algorithm>
#include <vector>
#include "solver/solver.hpp"
#include "gui/core/colormap_store.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/envelope/envelope_editor_window.hpp"
#include "gui/envelope/envelope_model.hpp"
#include "gui/envelope/envelope_registry.hpp"
#include "gui/render/value_transform.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "misc/print.hpp"

namespace PHOENIX::Gui {

void EnvelopeEditorManager::rebuildPreview( GuiContext& ctx, EnvelopeEditorPanel& p ) {
    if ( !p.preview_dirty ) return;
    p.preview_dirty = false;

    const int W = p.preview.width, H = p.preview.height;
    if ( W == 0 || H == 0 ) return;
    if ( !ctx.envelopes.validIndex( p.selected_target ) ) return;

    const auto& desc = ctx.envelopes[p.selected_target];

    auto& sys = ctx.system();
    Envelope::Dimensions dim{
        (Type::uint32)sys.p.N_c, (Type::uint32)sys.p.N_r,
        sys.p.L_x, sys.p.L_y, sys.p.dx, sys.p.dy
    };

    const int N = W * H;

    const bool    is_phase = isPhase( p.preview_mode );
    ColorPalette& cp       = ctx.colormaps.resolve( p.colormap_idx, is_phase );

    for ( auto& comp : p.components )
        if ( comp.is_noise_layer )
            resolveNoiseSeed( comp.noise );

    bool any_noise = false;
    for ( const auto& comp : p.components )
        if ( comp.is_noise_layer ) { any_noise = true; break; }

    Envelope tmp = buildEnvelopeFromPanel( p );

    // Preview evaluation. Static: sum of the raw spatial parts of every temporal
    // group (each weighted 1.0). Time: weight each group by its temporal envelope
    // at a preview time — the superposition the simulation actually drives
    // (solver_initialization writes one matrix per group; solver_cache multiplies
    // group g by Re/Im(temporal_envelope[g])).
    const bool      time_mode  = p.preview_time_mode;
    const Type::real preview_t = (Type::real)( p.preview_follow_sim ? sys.p.t : p.preview_time );
    const int       ng         = std::max( 1, tmp.groupSize() );
    if ( time_mode ) {
        // updateTemporal() writes temporal_envelope[g] directly — size it first.
        tmp.temporal_envelope.assign( ng, Type::complex{ 1.0, 0.0 } );
        tmp.updateTemporal( preview_t );
    }
    const auto groupWeight = [&]( int g ) {
        if ( !time_mode ) return Type::complex{ 1.0, 0.0 };
        return ( g < (int)tmp.temporal_envelope.size() ) ? tmp.temporal_envelope[g] : Type::complex{ 1.0, 0.0 };
    };
    // calculate() clears tmp.cache at the end of every call, so re-fill it
    // before each per-group pass (a fresh group must never read a cleared cache).
    // resize() default-constructs the null entries; assign() would need a
    // copy-assignable value and unique_ptr is move-only.
    const auto refillCache = [&]() { tmp.cache.resize( tmp.amp.size() ); };

    // Noise layers only — applied after calculate() because calculate() zeroes
    // the buffer unconditionally. Regular layers cannot carry noise.
    auto applyAllNoise = [&]( auto* buf_ptr ) {
        Gui::applyAllNoise( p.components, buf_ptr, (size_t)W, (size_t)H, sys.p.dx, sys.p.dy );
    };

    auto colorize = [&]( auto&& displayVal ) {
        const auto [vmin, vmax] = computeValueRange(
            (size_t)N, [&]( size_t i ) { return displayVal( (int)i ); },
            { is_phase, p.use_manual_range, p.manual_min, p.manual_max, p.log_scale } );
        // Guard degenerate ranges (e.g. manual_min == manual_max) so the
        // normalization below never divides by zero.
        const double range = vmax - vmin;
        const double scale = ( range > 0.0 && std::isfinite( range ) ) ? 1.0 / range : 0.0;
        for ( int i = 0; i < N; i++ ) {
            const double t = ( displayVal( i ) - vmin ) * scale;
            const double tc = std::max( 0.0, std::min( 1.0, t ) );
            auto& col = cp.getColor( tc );
            p.preview.pix[i].color = sf::Color( col.r, col.g, col.b );
        }
    };

    const bool have_components = ( !p.components.empty() && tmp.amp.size() > 0 );

    if ( desc.is_complex ) {
        std::vector<Type::complex> buf( N, Type::complex{ 0.0, 0.0 } );

        if ( have_components ) {
            std::vector<Type::complex> slot( N );
            for ( int g = 0; g < ng; g++ ) {
                refillCache();
                tmp.calculate( slot.data(), g, desc.polarization, dim, 0.0, true, preview_t );
                const Type::complex w = groupWeight( g );
                for ( int i = 0; i < N; i++ ) buf[i] += slot[i] * w;
            }
        } else if ( p.components.empty() && !p.matrix_snapshot.empty()
                  && (int)p.matrix_snapshot.size() == N && !any_noise )
            buf = p.matrix_snapshot;

        applyAllNoise( buf.data() );

        colorize( [&]( int i ) {
            return displayValue( complexComponent( buf[i], p.preview_mode ), p.log_scale, is_phase );
        } );
    } else {
        std::vector<Type::real> buf( N, Type::real{ 0.0 } );

        if ( have_components ) {
            std::vector<Type::complex> slot( N );
            for ( int g = 0; g < ng; g++ ) {
                refillCache();
                tmp.calculate( slot.data(), g, desc.polarization, dim, 0.0, true, preview_t );
                // Real targets use Re(temporal_envelope[g]), mirroring
                // solver_cache's pump/potential caching.
                const Type::real w = Math::real( groupWeight( g ) );
                for ( int i = 0; i < N; i++ ) buf[i] += Math::real( slot[i] ) * w;
            }
        } else if ( p.components.empty() && !p.matrix_snapshot.empty()
                  && (int)p.matrix_snapshot.size() == N && !any_noise ) {
            for ( int i = 0; i < N; i++ ) buf[i] = Math::real( p.matrix_snapshot[i] );
        }

        applyAllNoise( buf.data() );

        colorize( [&]( int i ) {
            return displayValue( (double)buf[i], p.log_scale, /*is_phase=*/false );
        } );
    }

    p.preview.upload();
}

void EnvelopeEditorManager::applyToMatrix( GuiContext& ctx, EnvelopeEditorPanel& p, bool push_revision ) {
    // Pause the solver while writing host matrices and uploading to GPU so that
    // syncDisplayMatrices() (device→host) cannot race with hostToDeviceSync() (host→device).
    ScopedSolverPause pause( ctx.solver_ctl );

    if ( !ctx.envelopes.validIndex( p.selected_target ) )
        return;

    // Build the proposed envelope first: its group count decides how many matrix
    // slots the target needs.
    Envelope tmp = buildEnvelopeFromPanel( p );

    // Remember the mode before the write-back so a cached<->device switch (which
    // re-emits the physics kernel) is visible in the log.
    const Envelope::ComputeMode mode_before =
        ctx.envelopes.validIndex( p.selected_target ) && ctx.envelopes[p.selected_target].source_env
            ? ctx.envelopes[p.selected_target].source_env->resolvedComputeMode()
            : Envelope::ComputeMode::Cached;

    // Allocate any missing storage on demand — a slot never populated at startup,
    // or a temporal-group count that grew since launch. A no-op when the target
    // already has enough slots. Done under the ScopedSolverPause taken above.
    if ( Solver* solver = ctx.solverOrNull() ) {
        const std::string slot_name = ctx.envelopes[p.selected_target].label;
        const int need = std::max( 1, tmp.groupSize() );
        if ( solver->ensureMatrix( slot_name, need ) ) {
            // The GUI registries captured the old (or absent) targets; rebuild
            // so the apply below sees the freshly allocated storage.
            ctx.matrices.build( *solver );
            ctx.envelopes.build( *solver );
            if ( !ctx.envelopes.validIndex( p.selected_target ) )
                return;
        }
    }

    auto& desc = ctx.envelopes[p.selected_target];

    if ( !desc.available ) {
        p.last_apply_status = "Error: matrix not allocated";
        return;
    }

    // No targets at all: the registry was rebuilt from parameters only, which is
    // what happens after a run is stopped. Falling through would land in the
    // host-size check below and report a misleading "buffer smaller than the grid".
    if ( !desc.host_target && !desc.real_target && !desc.cmplx_target ) {
        p.last_apply_status = "Error: no live run to apply to";
        return;
    }

    auto& sys = ctx.system();

    if ( push_revision ) {
        EnvelopeEditorPanel::Revision rev;
        rev.label      = "Rev " + std::to_string( p.revisions.size() + 1 )
                       + "  (" + desc.label + ", t=" + formatScientific( sys.p.t ) + ")";
        rev.components = p.components; // temporal is embedded per-component
        p.revisions.push_back( std::move( rev ) );
    }

    Envelope::Dimensions dim{
        (Type::uint32)sys.p.N_c, (Type::uint32)sys.p.N_r,
        sys.p.L_x, sys.p.L_y, sys.p.dx, sys.p.dy
    };

    const size_t W = (size_t)sys.p.N_c, H = (size_t)sys.p.N_r;
    const size_t N_apply = W * H;

    // Determine how many temporal-group matrix slots the target has allocated.
    // Startup allocates exactly groupSize() slots; if the GUI creates more distinct
    // temporal groups than available slots, collapse to a single AllGroups group to
    // prevent the GPU kernel from reading out-of-bounds and producing NaN/inf.
    const size_t host_size = desc.host_target ? desc.host_target->size()
                            : desc.real_target ? desc.real_target->getHostData().size()
                            : desc.cmplx_target ? desc.cmplx_target->getHostData().size()
                                               : 0;
    if ( host_size < N_apply ) {
        p.last_apply_status = "Error: target matrix host buffer smaller than the grid";
        return;
    }
    int num_slots = 1;
    if ( N_apply > 0 ) num_slots = std::max( 1, (int)( host_size / N_apply ) );
    const int ng_proposed = tmp.groupSize();
    // use_per_group: write each temporal group to its own matrix slot (mirrors solver init).
    // Falls back to false when there are more distinct temporal groups than allocated slots.
    const bool use_per_group = ( ng_proposed > 0 ) && ( ng_proposed <= num_slots );

    // Noise layers only — applied after calculate() because calculate() zeroes
    // the buffer unconditionally. Regular layers cannot carry noise.
    auto applyAllNoise = [&]( auto* ptr ) {
        Gui::applyAllNoise( p.components, ptr, W, H, sys.p.dx, sys.p.dy );
    };

    // A device-computed slot is inlined by the physics kernel, so its matrix is
    // never read by the solver. Writing it here would be a second, redundant
    // evaluation on every live-apply; the matrix panel's opt-in Envelope card is
    // the explicit path to recompute it for visualization.
    const bool device_slot = ( tmp.resolvedComputeMode() == Envelope::ComputeMode::Device );

    if ( desc.host_target ) {
        // Initial-state target: write into host_vector, then seed wavefunction from it.
        if ( tmp.amp.size() > 0 )
            tmp.calculate( desc.host_target->data(), Envelope::AllGroups, desc.polarization, dim );
        applyAllNoise( desc.host_target->data() );
        if ( desc.cmplx_target )
            desc.cmplx_target->setTo( *desc.host_target ).hostToDeviceSync();
    } else if ( desc.real_target ) {
        // Write each temporal group to its own slot (or AllGroups to slot 0 when collapsing).
        const int ng_write = use_per_group ? ng_proposed : 1;
        for ( int g = 0; g < ng_write && !device_slot; g++ ) {
            auto* ptr = desc.real_target->getHostPtr( g );
            if ( !ptr ) { p.last_apply_status = "Error: matrix slot " + std::to_string( g ) + " is null"; return; }
            if ( tmp.amp.size() > 0 )
                tmp.calculate( ptr, use_per_group ? g : Envelope::AllGroups, desc.polarization, dim );
            applyAllNoise( ptr );
            desc.real_target->hostToDeviceSync( g );
        }
    } else if ( desc.cmplx_target ) {
        const int ng_write = use_per_group ? ng_proposed : 1;
        for ( int g = 0; g < ng_write && !device_slot; g++ ) {
            auto* ptr = desc.cmplx_target->getHostPtr( g );
            if ( !ptr ) { p.last_apply_status = "Error: matrix slot " + std::to_string( g ) + " is null"; return; }
            if ( tmp.amp.size() > 0 )
                tmp.calculate( ptr, use_per_group ? g : Envelope::AllGroups, desc.polarization, dim );
            applyAllNoise( ptr );
            desc.cmplx_target->hostToDeviceSync( g );
        }
    }

    // Update the SystemParameters envelope so temporal updates and file output reflect new state.
    // Rebuild rather than copy-assign (Envelope has non-copyable unique_ptr cache member).
    // Noise-layer components are GUI-only; they are not written back to source_env.
    if ( desc.source_env ) {
        *desc.source_env = Envelope{}; // clears all fields

        // When there are more distinct buffers than available matrix slots, all components
        // must share a single group (using the first component's first temporal settings) so that
        // groupSize() == 1 <= num_slots and the kernel loop stays in bounds.
        TemporalComponentEdit fb{};
        for ( const auto& comp : p.components )
            if ( !comp.is_noise_layer && comp.enabled ) {
                if ( !comp.temporals.empty() ) fb = comp.temporals.front();
                break;
            }

        for ( const auto& comp : p.components ) {
            if ( comp.is_noise_layer || !comp.enabled ) continue;
            if ( use_per_group )
                // Keep each component's temporal list; finalizeLayers() computes the buffers.
                appendComponentToEnvelope( *desc.source_env, comp, comp.temporals );
            else
                appendComponentToEnvelope( *desc.source_env, comp, std::vector<TemporalComponentEdit>{ fb } );
        }
        // Recompute the minimal buffer set on the written-back envelope.
        desc.source_env->finalizeLayers( std::string(), /*log=*/false );
        // Carry the slot-level compute strategy back so the emitter re-emits the
        // kernel (device-inline vs cached) on the next step.
        desc.source_env->compute_mode = static_cast<Envelope::ComputeMode>(
            std::max( 0, std::min( 2, p.compute_mode_idx ) ) );
        // Motion dominates the compute type: `cached` on a moving envelope is an
        // incompatible combination, resolved to device here (validateInputs is
        // the CLI/runstring/import choke point; a live GUI edit does not go
        // through it). Show the resolved mode so it is not re-warned per apply.
        desc.source_env->normalizeComputeMode( desc.label, /*warn=*/true );
        p.compute_mode_idx = static_cast<int>( desc.source_env->compute_mode );
        if ( desc.source_env->resolvedComputeMode() != mode_before ) {
            const bool dev = desc.source_env->resolvedComputeMode() == Envelope::ComputeMode::Device;
            PHOENIX::print::info( "Envelope '" + desc.label + "': compute mode -> "
                                  + ( dev ? std::string( "device (inline)" ) : std::string( "cached matrix" ) ) );
        }
        // temporal_envelope must have exactly groupSize() entries; updateTemporal() accesses [g] directly.
        // groupSize() is now guaranteed <= num_slots, preventing out-of-bounds GPU kernel reads.
        const int ng = desc.source_env->groupSize();
        desc.source_env->temporal_envelope.assign( ng > 0 ? ng : 1, Type::complex{ 1.0, 0.0 } );
    }

    // Adding (or clearing) an envelope can flip a presence guard — pump / pulse
    // / potential / reservoir — so re-evaluate the guard map and materialize
    // whatever it now activates (this is how the reservoir state `n` gets
    // allocated when a pump arrives mid-run). Rebuilding the GUI registries
    // afterwards is required because device storage may have moved.
    if ( Solver* solver = ctx.solverOrNull() ) {
        if ( solver->refreshGuardsAndReconcile() ) {
            ctx.matrices.build( *solver );
            ctx.envelopes.build( *solver );
        }
    }
    ctx.solver_ctl.markParametersDirty();

    p.last_apply_status = "Applied at t=" + formatScientific( sys.p.t ) + " ps";
}

bool EnvelopeEditorManager::recomputeEnvelopeToMatrix( GuiContext& ctx, const std::string& matrix_name,
                                                       Type::real t, std::string& status ) {
    int idx = -1;
    for ( int i = 0; i < ctx.envelopes.count(); i++ )
        if ( ctx.envelopes[i].label == matrix_name ) { idx = i; break; }
    if ( idx < 0 ) { status = "not an envelope slot"; return false; }
    auto& desc = ctx.envelopes[idx];
    if ( !desc.source_env || desc.source_env->size() == 0 ) { status = "envelope is empty"; return false; }
    if ( !desc.real_target && !desc.cmplx_target ) { status = "no device matrix to fill"; return false; }

    ScopedSolverPause pause( ctx.solver_ctl );
    auto& sys = ctx.system();
    Envelope::Dimensions dim{
        (Type::uint32)sys.p.N_c, (Type::uint32)sys.p.N_r,
        sys.p.L_x, sys.p.L_y, sys.p.dx, sys.p.dy
    };
    const int ng = std::max( 1, desc.source_env->groupSize() );
    bool wrote = false;
    if ( desc.real_target ) {
        const int slots = std::max( 1, (int)desc.real_target->matrixCount() );
        for ( int g = 0; g < ng && g < slots; g++ ) {
            auto* ptr = desc.real_target->getHostPtr( g );
            if ( !ptr ) continue;
            desc.source_env->calculate( sys.filehandler, ptr, g, desc.polarization, dim, 0.0, true, t );
            desc.real_target->hostToDeviceSync( g );
            wrote = true;
        }
    } else if ( desc.cmplx_target ) {
        const int slots = std::max( 1, (int)desc.cmplx_target->matrixCount() );
        for ( int g = 0; g < ng && g < slots; g++ ) {
            auto* ptr = desc.cmplx_target->getHostPtr( g );
            if ( !ptr ) continue;
            desc.source_env->calculate( sys.filehandler, ptr, g, desc.polarization, dim, 0.0, true, t );
            desc.cmplx_target->hostToDeviceSync( g );
            wrote = true;
        }
    }
    status = wrote ? ( "recomputed at t=" + formatScientific( (double)t ) + " ps" ) : "no writable matrix slot";
    return wrote;
}

bool EnvelopeEditorManager::buildPanelMatrixData( GuiContext& ctx, EnvelopeEditorPanel& p,
                                                  PHOENIX::Output::MatrixData& out ) {    out = {};
    auto& sys = ctx.system();
    const int N_c = (int)sys.p.N_c, N_r = (int)sys.p.N_r;
    const int N = N_c * N_r;
    if ( N_c <= 0 || N_r <= 0 ) { p.last_apply_status = "Error: grid is empty"; return false; }

    Envelope::Dimensions dim{
        (Type::uint32)sys.p.N_c, (Type::uint32)sys.p.N_r,
        sys.p.L_x, sys.p.L_y, sys.p.dx, sys.p.dy
    };
    const Envelope::Polarization pol =
        ctx.envelopes.validIndex( p.selected_target ) ? ctx.envelopes[p.selected_target].polarization
                                                      : Envelope::Polarization::Both;
    const bool is_complex =
        !ctx.envelopes.validIndex( p.selected_target ) || ctx.envelopes[p.selected_target].is_complex;

    for ( auto& comp : p.components )
        if ( comp.is_noise_layer ) resolveNoiseSeed( comp.noise );

    Envelope tmp = buildEnvelopeFromPanel( p );

    const bool      time_mode  = p.preview_time_mode;
    const Type::real preview_t = (Type::real)( p.preview_follow_sim ? sys.p.t : p.preview_time );
    const int       ng         = std::max( 1, tmp.groupSize() );
    if ( time_mode ) {
        tmp.temporal_envelope.assign( ng, Type::complex{ 1.0, 0.0 } );
        tmp.updateTemporal( preview_t );
    }
    const auto groupWeight = [&]( int g ) {
        if ( !time_mode ) return Type::complex{ 1.0, 0.0 };
        return ( g < (int)tmp.temporal_envelope.size() ) ? tmp.temporal_envelope[g] : Type::complex{ 1.0, 0.0 };
    };
    const auto refillCache = [&]() { tmp.cache.resize( tmp.amp.size() ); };
    auto applyAllNoiseBuf = [&]( auto* ptr ) {
        Gui::applyAllNoise( p.components, ptr, (size_t)N_c, (size_t)N_r, sys.p.dx, sys.p.dy );
    };

    const bool have_components = ( !p.components.empty() && tmp.amp.size() > 0 );

    if ( is_complex ) {
        std::vector<Type::complex> buf( N, Type::complex{ 0.0, 0.0 } );
        if ( have_components ) {
            std::vector<Type::complex> slot( N );
            for ( int g = 0; g < ng; g++ ) {
                refillCache();
                tmp.calculate( slot.data(), g, pol, dim, 0.0, true, preview_t );
                const Type::complex w = groupWeight( g );
                for ( int i = 0; i < N; i++ ) buf[i] += slot[i] * w;
            }
        }
        applyAllNoiseBuf( buf.data() );
        out.complex = true;
        out.cols    = (std::size_t)N_c;
        out.rows    = (std::size_t)N_r;
        out.cdata   = std::move( buf );
    } else {
        std::vector<Type::real> buf( N, Type::real{ 0.0 } );
        if ( have_components ) {
            std::vector<Type::complex> slot( N );
            for ( int g = 0; g < ng; g++ ) {
                refillCache();
                tmp.calculate( slot.data(), g, pol, dim, 0.0, true, preview_t );
                const Type::real w = Math::real( groupWeight( g ) );
                for ( int i = 0; i < N; i++ ) buf[i] += Math::real( slot[i] ) * w;
            }
        }
        applyAllNoiseBuf( buf.data() );
        out.complex = false;
        out.cols    = (std::size_t)N_c;
        out.rows    = (std::size_t)N_r;
        out.rdata   = std::move( buf );
    }
    return true;
}

bool EnvelopeEditorManager::savePanelMatrix( GuiContext& ctx, EnvelopeEditorPanel& p,
                                             const std::string& path ) {
    PHOENIX::Output::MatrixData m;
    if ( !buildPanelMatrixData( ctx, p, m ) ) return false;

    const PHOENIX::Output::MatrixFormat fmt = PHOENIX::Output::formatFromPath( path );
    std::string err;
    if ( !PHOENIX::Output::writeMatrixFile( path, fmt, m, -1, {}, err ) ) {
        p.last_apply_status = "Error: " + err;
        return false;
    }
    ctx.saved_mode_reference = path;
    p.last_apply_status      = "Saved reference: " + path;
    return true;
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
