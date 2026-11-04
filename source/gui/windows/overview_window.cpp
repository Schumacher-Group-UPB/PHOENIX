#ifdef SFML_RENDER

#include "gui/windows/overview_window.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>
#include "imgui.h"
#include "implot.h"
#include "core/types.hpp"
#include "solver/solver.hpp"
#include "system/envelope.hpp"
#include "system/definition/envelope_registry.hpp"
#include "analysis/analysis_engine.hpp"
#include "analysis/matrix_stats.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/panels/panel_manager.hpp"
#include "gui/windows/window_registry.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/plot_controls.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Sample-count presets behind every "Window" control in the Overview.
 *
 * `samples == 0` means "All": the full retained ring buffer (whose capacity is
 * the Capacity bubble / MatrixStatsEntry::kMaxHist).
 */
struct WindowPreset {
    const char* label;
    int         samples;
};

constexpr WindowPreset kWindowPresets[] = {
    { "All", 0 },      { "8192", 8192 }, { "4096", 4096 }, { "2048", 2048 },
    { "1024", 1024 },  { "512", 512 },   { "256", 256 },   { "128", 128 },
};
constexpr int kWindowPresetCount = IM_ARRAYSIZE( kWindowPresets );

/** @brief Resolve a preset index to a concrete sample count for @p cap capacity. */
int windowSamples( int sel, int cap ) {
    const int c = std::max( 10, cap );
    const int i = std::clamp( sel, 0, kWindowPresetCount - 1 );
    return kWindowPresets[i].samples > 0 ? std::min( kWindowPresets[i].samples, c ) : c;
}

/** @brief One-line "Window" combo; returns true when the selection changed. */
bool windowCombo( const char* id, int& sel, int cap ) {
    bool changed = false;
    ImGui::SetNextItemWidth( 110.f );
    if ( ImGui::BeginCombo( id, kWindowPresets[std::clamp( sel, 0, kWindowPresetCount - 1 )].label ) ) {
        for ( int i = 0; i < kWindowPresetCount; ++i ) {
            const bool on = ( i == sel );
            if ( ImGui::Selectable( kWindowPresets[i].label, on ) ) {
                sel     = i;
                changed = true;
            }
            if ( on ) ImGui::SetItemDefaultFocus();
        }
        ImGui::EndCombo();
    }
    (void)cap;
    return changed;
}

/**
 * @brief Widen a value range so a (near-)constant series is drawn as a flat line
 * through the MIDDLE of the card instead of being pinned to an edge.
 *
 * This is what used to make the envelope cards look empty: every envelope sat at
 * exactly 1.0, the range collapsed to ~1e-30 and ImPlot drew the curve on the
 * frame.
 */
void padValueRange( double& lo, double& hi ) {
    const double mag      = std::max( std::abs( lo ), std::abs( hi ) );
    const double min_span = std::max( 1e-6, 0.20 * mag ); // at least ±10 % of the magnitude
    const double span     = hi - lo;
    if ( !( span > 1e-12 * std::max( 1.0, mag ) ) ) {
        const double c = 0.5 * ( lo + hi );
        lo = c - 0.5 * min_span;
        hi = c + 0.5 * min_span;
        return;
    }
    if ( span < min_span ) {
        const double c = 0.5 * ( lo + hi );
        lo = c - 0.5 * min_span;
        hi = c + 0.5 * min_span;
        return;
    }
    const double pad = 0.06 * span;
    lo -= pad;
    hi += pad;
}

/** @brief Case-insensitive substring match for the tab filter boxes. */
bool labelMatches( const char* filter, const std::string& label ) {
    if ( !filter || !*filter ) return true;
    std::string f( filter ), l( label );
    const auto  lower = []( std::string& s ) {
        for ( char& c : s ) c = (char)std::tolower( (unsigned char)c );
    };
    lower( f );
    lower( l );
    return l.find( f ) != std::string::npos;
}

/**
 * @brief Right-align @p text on the current line (or start a new line if there is
 * no room), optionally coloured. Used for the per-card readouts.
 */
void rightAligned( const std::string& text, const ImVec4* col = nullptr ) {
    const float w = ImGui::CalcTextSize( text.c_str() ).x;
    const float x = ImGui::GetWindowContentRegionMax().x - w;
    if ( x > ImGui::GetCursorPosX() + 8.f ) ImGui::SameLine( x );
    else                                    ImGui::SameLine();
    if ( col ) ImGui::PushStyleColor( ImGuiCol_Text, *col );
    ImGui::TextUnformatted( text.c_str() );
    if ( col ) ImGui::PopStyleColor();
}

/** @brief Thin coloured accent bar in front of a card title. */
void cardAccent( const ImVec4& col ) {
    const ImVec2 p0 = ImGui::GetCursorScreenPos();
    const float  h  = ImGui::GetTextLineHeight();
    ImGui::GetWindowDrawList()->AddRectFilled(
        ImVec2( p0.x, p0.y + 2.f ), ImVec2( p0.x + 3.f, p0.y + h - 2.f ),
        ImGui::GetColorU32( col ), 1.5f );
    ImGui::Dummy( ImVec2( 3.f, 0.f ) );
    ImGui::SameLine( 0.f, 7.f );
}

/**
 * @brief Index of a CompBits flag inside standardComponents().
 *
 * CompBits are BIT FLAGS (CompAbs == 1, CompRe == 4, ...), while the component
 * table is a dense array in that bit order — `table[CompIm]` would silently read
 * past the end. Always go through this mapping.
 */
int compIndex( unsigned bit ) {
    switch ( bit ) {
        case CompAbs:  return 0;
        case CompAbs2: return 1;
        case CompRe:   return 2;
        case CompIm:   return 3;
        case CompArg:  return 4;
        case CompZ:    return 5;
        default:       return 0;
    }
}

} // namespace

void EnvelopeHistorySet::build( SystemParameters& sys ) {
    histories.clear();

    // One history per declared temporal envelope slot. The label is the slot
    // name; the amplitude vector is read back from the system's envelope
    // registry in sample().
    const auto& reg = sys.envelope_registry;
    for ( int i : reg.temporalSlots() ) {
        EnvelopeHistory h;
        h.label = reg.slot( (std::size_t)i ).name;
        histories.push_back( std::move( h ) );
    }
}

void EnvelopeHistorySet::sample( SystemParameters& sys, SolverControl& ctl ) {
    const float t = (float)sys.p.t;

    // temporal_envelope is rewritten by the solver thread every iteration
    // (updateTemporal). Resizing only happens under ScopedSolverPause (apply/
    // startup), so guarding the read with the display mutex prevents torn reads.
    // Non-blocking: a solver publishing a frame must not freeze the GUI, and a
    // skipped sample is harmless (the next frame records the next point).
    std::unique_lock<std::mutex> lock;
    if ( !ctl.lockDisplay( lock ) ) return;

    const size_t cap = (size_t)std::max( 10, max_hist );

    auto record = [&]( EnvelopeHistory& h, const Envelope& env ) {
        if ( env.temporal_envelope.empty() ) return;
        float val_abs = 0.0f, val_re = 0.0f, val_im = 0.0f;
        PHOENIX::Analysis::envelopeSums( env.temporal_envelope.data(),
                                         env.temporal_envelope.size(),
                                         &val_abs, &val_re, &val_im );
        h.times.push_back( t );
        h.values.push_back( val_abs );
        h.values_re.push_back( val_re );
        h.values_im.push_back( val_im );
        trimFront( h.times,     cap );
        trimFront( h.values,    cap );
        trimFront( h.values_re, cap );
        trimFront( h.values_im, cap );
    };

    for ( auto& h : histories ) {
        Envelope* env = sys.envelope_registry.envelope( h.label );
        if ( env ) record( h, *env );
    }
}

void EnvelopeHistorySet::trimTo( int cap ) {
    const size_t c = (size_t)std::max( 10, cap );
    for ( auto& h : histories ) {
        trimFront( h.times,     c );
        trimFront( h.values,    c );
        trimFront( h.values_re, c );
        trimFront( h.values_im, c );
    }
}

void MatrixStatsSeries::rebuild( GuiContext& ctx ) {
    entries.clear();
    auto* eng = ctx.analysisEngine();

    // Register a device-reducible stats channel per registry row, but only for
    // the matrices the Overview actually displays while it is open; matrices the
    // solver cannot reduce on device keep engine_idx = -1 and fall back to the
    // display mirror in sample(). registered_ stays false while the window is
    // closed, so the first open re-registers (sample()).
    registered_ = ( eng && ctx.windows.overview.open );
    if ( registered_ ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        auto              lk = ctx.solver_ctl.displayLock();
        for ( int i = 0; i < ctx.matrices.count(); i++ ) {
            MatrixStatsEntry e;
            e.label = ctx.matrices[i].label;
            if ( eng->canStats( ctx.matrices[i].name ) ) {
                PHOENIX::Analysis::MatrixStatsSpec spec;
                spec.matrix = ctx.matrices[i].name;
                spec.tag    = e.label;
                spec.every  = 1;
                e.engine_idx = eng->addStats( spec );
            }
            entries.push_back( std::move( e ) );
        }
        return;
    }

    for ( int i = 0; i < ctx.matrices.count(); i++ ) {
        MatrixStatsEntry e;
        e.label = ctx.matrices[i].label;
        entries.push_back( std::move( e ) );
    }
}

void MatrixStatsSeries::sample( GuiContext& ctx ) {
    if ( entries.empty() ) return;
    // Only the Overview shows these stats: skip the mirror copies/scan entirely
    // while it is closed (E1 subplan 05).
    if ( !ctx.windows.overview.open ) return;
    // First frame after opening (or after a launch with it closed): register the
    // device stats channels for the displayed matrices now.
    if ( !registered_ && ctx.analysisEngine() ) rebuild( ctx );

    std::unique_lock<std::mutex> lock;
    if ( !ctx.solver_ctl.lockDisplay( lock ) ) return; // solver is publishing; retry next frame
    auto* eng  = ctx.analysisEngine();
    const float t = (float)ctx.system().p.t;
    const bool mirror_scan = ( ++counter_ % kSampleEvery == 0 );

    const int n = std::min( (int)entries.size(), ctx.matrices.count() );
    for ( int i = 0; i < n; i++ ) {
        auto& e = entries[i];

        // Preferred source: the shared store, sampled on the `stats` channel.
        if ( eng && e.engine_idx >= 0 ) {
            if ( const PHOENIX::Analysis::MatrixStatsSeries* s = eng->statsAt( e.engine_idx ) ) {
                if ( !s->times.empty() ) {
                    // Skip the copy when the store has not appended since last frame.
                    const std::uint64_t v = eng->statsVersion( e.engine_idx );
                    if ( v == e.engine_version ) continue;
                    e.engine_version = v;
                    e.times = s->times; e.max_abs = s->max_abs; e.max_abs2 = s->max_abs2;
                    e.min_re = s->min_re; e.max_re = s->max_re; e.min_im = s->min_im;
                    e.max_im = s->max_im; e.mean_abs = s->mean_abs;
                    const auto trim = []( std::deque<float>& q ) {
                        while ( q.size() > MatrixStatsEntry::kMaxHist ) q.pop_front();
                    };
                    trim( e.times ); trim( e.max_abs ); trim( e.max_abs2 ); trim( e.min_re );
                    trim( e.max_re ); trim( e.min_im ); trim( e.max_im ); trim( e.mean_abs );
                    continue;
                }
            }
        }

        // Fallback: strided scan of the display mirror (bounded cadence).
        if ( !mirror_scan ) continue;
        const auto& desc = ctx.matrices[i];
        if ( !desc.available ) continue;

        PHOENIX::Analysis::MatrixStatsFrame f;
        if ( desc.complex_mat ) {
            const auto& hd = desc.complex_mat->getDisplayData();
            if ( !PHOENIX::Analysis::scanMatrixStats( hd.data(), nullptr, hd.size(), f ) ) continue;
        } else if ( desc.real_mat ) {
            const auto& hd = desc.real_mat->getDisplayData();
            if ( !PHOENIX::Analysis::scanMatrixStats( nullptr, hd.data(), hd.size(), f ) ) continue;
        } else { continue; }

        e.times.push_back( t );
        e.max_abs.push_back( (float)f.max_abs );
        e.max_abs2.push_back( (float)f.max_abs2 );
        e.min_re.push_back( (float)f.min_re );
        e.max_re.push_back( (float)f.max_re );
        e.min_im.push_back( (float)f.min_im );
        e.max_im.push_back( (float)f.max_im );
        e.mean_abs.push_back( (float)f.mean_abs );

        const auto trim = []( std::deque<float>& q ) {
            while ( q.size() > MatrixStatsEntry::kMaxHist ) q.pop_front();
        };
        trim( e.times );    trim( e.max_abs );   trim( e.max_abs2 );
        trim( e.min_re );   trim( e.max_re );    trim( e.min_im );
        trim( e.max_im );   trim( e.mean_abs );
    }
}

void OverviewWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    // Large enough for a stack of cards; still FirstUseEver, so a saved layout
    // wins and the user's own size is remembered by imgui.ini.
    ImGui::SetNextWindowSize( ImVec2( 900, 700 ), ImGuiCond_FirstUseEver );
    beginWindow( ctx, "Overview##ovw", &open );

    tabBar( ctx, "##ovw_tabs", tabs( ctx ) );

    endWindow();
}

std::vector<TabPage> OverviewWindow::tabs( GuiContext& ctx ) {
    (void)ctx;
    // Labels keep their "##id" suffixes so the ImGui tab item IDs are unchanged.
    return {
        { "Envelopes##ovw_env", [this]( GuiContext& c ) { renderEnvelopes( c ); } },
        { "Panels##ovw_pan",    [this]( GuiContext& c ) { renderPanels( c ); } },
        { "Matrices##ovw_mat",  [this]( GuiContext& c ) { renderMatrices( c ); } },
    };
}

void OverviewWindow::renderEnvelopes( GuiContext& ctx ) {
    auto& histories = ctx.env_histories.histories;
    if ( histories.empty() ) {
        ImGui::TextDisabled( "No time-dependent envelopes detected." );
        return;
    }

    int& cap = ctx.env_histories.max_hist;
    const int win = windowSamples( env_window_sel_, cap );
    for ( auto& h : histories ) h.hist_window = win;

    // --- pinned toolbar: one row of groups, nothing floats over the data -----
    beginToolbarGroup( "Window" );
    (void)windowCombo( "##ovw_env_win", env_window_sel_, cap );
    attachTooltip( "Samples shown per envelope. All = the full retained buffer." );
    endToolbarGroup();

    toolbarSeparator( "Components" );
    beginToolbarGroup( "Components" );
    {
        const auto comps = standardComponents();
        // Base segments on the first three canonical components; translate to
        // the CompBits the rest of the GUI uses (|z|, Re, Im).
        unsigned local = 0;
        if ( env_mask_ & CompAbs ) local |= 1u << 0;
        if ( env_mask_ & CompRe )  local |= 1u << 1;
        if ( env_mask_ & CompIm )  local |= 1u << 2;
        const SegmentItem items[] = {
            { "|z|", comps[compIndex( CompAbs )].col, "Absolute value" },
            { "Re",  comps[compIndex( CompRe )].col,  "Real part" },
            { "Im",  comps[compIndex( CompIm )].col,  "Imaginary part" },
        };
        if ( segmentedMulti( "##ovw_env_comps", items, 3, local, 0x7u ) )
            env_mask_ = ( ( local & 1u ) ? CompAbs : 0u )
                      | ( ( local & 2u ) ? CompRe : 0u )
                      | ( ( local & 4u ) ? CompIm : 0u );
    }
    endToolbarGroup();

    toolbarSeparator( "Scale" );
    beginToolbarGroup( "Scale" );
    (void)toggleChip( "Normalize##ovw_env_norm", env_normalize_, Theme::accent() );
    attachTooltip( "Divide each envelope by its own maximum |z|." );
    ImGui::SameLine();
    (void)toggleChip( "Shared Y##ovw_env_shared", env_shared_y_, Theme::accent() );
    attachTooltip( "Use one value range for every card, so curve heights are comparable." );
    ImGui::SameLine();
    (void)autoscaleButtons( "##ovw_env_auto", env_follow_ );
    endToolbarGroup();

    toolbarSeparator( "Filter" );
    beginToolbarGroup( "Filter" );
    ImGui::SetNextItemWidth( 150.f );
    ImGui::InputTextWithHint( "##ovw_env_filter", "Search envelopes...", env_filter_, sizeof( env_filter_ ) );
    endToolbarGroup();

    // Capacity stays a one-click bubble: it is a buffer-sizing control, not a
    // per-frame view option.
    toolbarBubbleBarBegin( ToolbarExpandMode::InlineOriginal );
    if ( !card_cap_ ) {
        if ( toolbarBubble( ICON_DATABASE, "Capacity##bb_ovw_cap" ) ) card_cap_ = true;
    } else {
        toolbarCard( ICON_DATABASE, "Capacity" );
        const int old_cap = cap;
        ImGui::PushID( "env_cap" );
        const bool cap_changed = bufferCapRow( cap );
        ImGui::PopID();

        size_t bytes = 0, samples_used = 0;
        for ( const auto& h : histories ) {
            bytes += ( h.times.size() + h.values.size() + h.values_re.size() + h.values_im.size() )
                     * sizeof( float );
            if ( samples_used == 0 && !h.values.empty() ) samples_used = h.values.size();
        }
        ImGui::TextDisabled( "%s", bufferMemoryText( samples_used, bytes, std::max( 10, cap ) ).c_str() );

        // Shrink under the display lock — a paused solver otherwise keeps the
        // oversized deques until the next sample() push.
        if ( cap_changed && cap < old_cap ) {
            auto lock = ctx.solver_ctl.displayLock();
            ctx.env_histories.trimTo( cap );
        }
        if ( toolbarCardEnd() ) card_cap_ = false;
    }
    toolbarBubbleBarEnd();

    // --- scrolling list of cards --------------------------------------------
    const float list_max  = std::max( 60.f, ImGui::GetContentRegionAvail().y - 8.f );
    float       list_pane = ( list_h_ > 0.f ) ? list_h_ : list_max;
    if ( draggableSplitterV( "##ovw_env_split", list_pane, 60.f, list_max, /*pane_below=*/true ) )
        list_h_ = list_pane;
    ImGui::BeginChild( "##ovw_env_list", ImVec2( 0.f, list_pane ), ImGuiChildFlags_None );

    // Canonical component colours (|z|, Re, Im) so the legend text and the
    // envelope curves can never drift from the shared component table.
    const auto comps   = standardComponents();
    const bool show_abs = ( env_mask_ & CompAbs ) != 0;
    const bool show_re  = ( env_mask_ & CompRe ) != 0;
    const bool show_im  = ( env_mask_ & CompIm ) != 0;

    if ( !show_abs && !show_re && !show_im ) {
        ImGui::TextDisabled( "No components selected." );
        ImGui::EndChild();
        return;
    }

    // Build the visible cards first: the shared-Y option needs every card's
    // range before anything is drawn.
    struct EnvCard {
        const EnvelopeHistory* h = nullptr;
        std::vector<float>     t, abs_v, re_v, im_v;
        double lo = 0.0, hi = 1.0;
        float  last_abs = 0.f, mean_abs = 0.f;
        int    total = 0;
    };
    std::vector<EnvCard> cards;
    cards.reserve( histories.size() );

    for ( const auto& h : histories ) {
        if ( h.values.empty() ) continue;
        if ( !labelMatches( env_filter_, h.label ) ) continue;

        EnvCard c;
        c.h     = &h;
        c.total = (int)h.values.size();
        const int n_win = std::min( win, c.total );
        const int off   = c.total - n_win;
        c.abs_v.assign( h.values.begin()    + off, h.values.end()    );
        c.re_v.assign(  h.values_re.begin() + off, h.values_re.end() );
        c.im_v.assign(  h.values_im.begin() + off, h.values_im.end() );
        c.t.assign(     h.times.begin()     + off, h.times.end()     );

        // Normalize scales by the card's own |z| maximum (never 0).
        if ( env_normalize_ ) {
            const float m = std::max( 1e-30f, *std::max_element( c.abs_v.begin(), c.abs_v.end() ) );
            for ( float& v : c.abs_v ) v /= m;
            for ( float& v : c.re_v )  v /= m;
            for ( float& v : c.im_v )  v /= m;
        }

        double lo = 1e30, hi = -1e30;
        const auto acc = [&]( const std::vector<float>& v ) {
            for ( float x : v ) { lo = std::min( lo, (double)x ); hi = std::max( hi, (double)x ); }
        };
        if ( show_abs ) acc( c.abs_v );
        if ( show_re )  acc( c.re_v );
        if ( show_im )  acc( c.im_v );
        if ( lo > hi ) { lo = 0.0; hi = 1.0; }
        padValueRange( lo, hi );
        c.lo = lo;
        c.hi = hi;

        c.last_abs = c.abs_v.empty() ? 0.f : c.abs_v.back();
        double sum = 0.0;
        for ( float x : c.abs_v ) sum += (double)x;
        c.mean_abs = c.abs_v.empty() ? 0.f : (float)( sum / (double)c.abs_v.size() );
        cards.push_back( std::move( c ) );
    }

    if ( cards.empty() ) {
        ImGui::TextDisabled( env_filter_[0] ? "No envelope matches the filter." : "No envelope samples yet." );
        ImGui::EndChild();
        return;
    }

    double shared_lo = 1e30, shared_hi = -1e30;
    if ( env_shared_y_ ) {
        for ( const auto& c : cards ) {
            shared_lo = std::min( shared_lo, c.lo );
            shared_hi = std::max( shared_hi, c.hi );
        }
    }

    const ImVec4 dim_col = Theme::textDim();

    for ( std::size_t ci = 0; ci < cards.size(); ++ci ) {
        const EnvCard& c = cards[ci];
        const std::string card_id = "##env_card_" + c.h->label;
        const bool        vis     = sectionCardBegin( card_id.c_str(), 12.f, 8.f );
        if ( vis ) {
            cardAccent( comps[compIndex( CompAbs )].col );
            ImGui::TextUnformatted( c.h->label.c_str() );

            char meta[160];
            snprintf( meta, sizeof( meta ), "%d/%d samples   mean=%.3e", (int)c.abs_v.size(),
                      c.total, (double)c.mean_abs );
            rightAligned( meta, &dim_col );

            const std::string plot_id = "##env_plot_" + c.h->label;
            const float plot_h = 130.f;
            if ( ImPlot::BeginPlot( plot_id.c_str(), ImVec2( -1, plot_h ),
                                    ImPlotFlags_NoTitle | ImPlotFlags_NoLegend |
                                    ImPlotFlags_NoMouseText | ImPlotFlags_NoBoxSelect | ImPlotFlags_NoMenus ) ) {
                ImPlot::SetupAxes( "t (ps)", env_normalize_ ? "|z| / max" : "|z|",
                                   ImPlotAxisFlags_None, ImPlotAxisFlags_None );
                const double t_lo = c.t.empty() ? 0.0 : (double)c.t.front();
                const double t_hi = c.t.empty() ? 1.0 : (double)c.t.back();
                if ( env_follow_.x ) ImPlot::SetupAxisLimits( ImAxis_X1, t_lo, t_hi, ImPlotCond_Always );
                if ( env_follow_.y ) {
                    const double lo = env_shared_y_ ? shared_lo : c.lo;
                    const double hi = env_shared_y_ ? shared_hi : c.hi;
                    ImPlot::SetupAxisLimits( ImAxis_Y1, lo, hi, ImPlotCond_Always );
                }

                const int n = (int)c.t.size();
                if ( show_abs ) {
                    ImPlotSpec s; s.LineColor = comps[compIndex( CompAbs )].col; s.LineWeight = 1.6f;
                    ImPlot::PlotLine( ( "|z|##" + c.h->label ).c_str(), c.t.data(), c.abs_v.data(), n, s );
                }
                if ( show_re ) {
                    ImPlotSpec s; s.LineColor = comps[compIndex( CompRe )].col; s.LineWeight = 1.2f;
                    ImPlot::PlotLine( ( "Re##" + c.h->label ).c_str(), c.t.data(), c.re_v.data(), n, s );
                }
                if ( show_im ) {
                    ImPlotSpec s; s.LineColor = comps[compIndex( CompIm )].col; s.LineWeight = 1.2f;
                    ImPlot::PlotLine( ( "Im##" + c.h->label ).c_str(), c.t.data(), c.im_v.data(), n, s );
                }

                const double t_now = (double)ctx.system().p.t;
                if ( t_now >= t_lo && t_now <= t_hi ) {
                    ImPlotSpec s; s.LineColor = ImVec4( 1.f, 1.f, 0.35f, 0.75f ); s.LineWeight = 1.f;
                    ImPlot::PlotInfLines( ( "##now_" + c.h->label ).c_str(), &t_now, 1, s );
                }
                breakFollowOnInteraction( env_follow_ );
                ImPlot::EndPlot();
            }
        }
        sectionCardEnd();
    }

    ImGui::EndChild();
}

void OverviewWindow::renderPanels( GuiContext& ctx ) {
    // --- pinned toolbar ------------------------------------------------------
    beginToolbarGroup( "Window" );
    (void)windowCombo( "##ovw_pan_win", panel_window_sel_, MatrixPanel::kMaxHist );
    attachTooltip( "History samples shown for every panel." );
    endToolbarGroup();

    toolbarSeparator( "Scale" );
    beginToolbarGroup( "Scale" );
    (void)autoscaleButtons( "##ovw_pan_auto", panel_follow_ );
    endToolbarGroup();

    const int win = windowSamples( panel_window_sel_, MatrixPanel::kMaxHist );

    const float list_max  = std::max( 60.f, ImGui::GetContentRegionAvail().y - 8.f );
    float       list_pane = ( list_h_ > 0.f ) ? list_h_ : list_max;
    if ( draggableSplitterV( "##ovw_pan_split", list_pane, 60.f, list_max, /*pane_below=*/true ) )
        list_h_ = list_pane;
    ImGui::BeginChild( "##ovw_pan_list", ImVec2( 0.f, list_pane ), ImGuiChildFlags_None );

    const auto comps = standardComponents(); // canonical series colours (|z|)
    const ImVec4 dim_col = Theme::textDim();

    int shown = 0;
    for ( auto& p : ctx.panels.panels ) {
        if ( p.hist_max.empty() ) continue;
        ++shown;

        const std::string label = stripImGuiId( p.title );
        const std::string card  = "##pan_card_" + p.title;
        const bool        vis   = sectionCardBegin( card.c_str(), 12.f, 8.f );
        if ( vis ) {
            const auto maxv = lastN( p.hist_max, (size_t)win );
            const auto minv = lastN( p.hist_min, (size_t)win );

            cardAccent( comps[compIndex( CompAbs )].col );
            ImGui::TextUnformatted( label.c_str() );

            char readout[128];
            if ( !maxv.empty() && minv.size() == maxv.size() )
                snprintf( readout, sizeof( readout ), "max=%.3e   min=%.3e", maxv.back(), minv.back() );
            else if ( !maxv.empty() )
                snprintf( readout, sizeof( readout ), "max=%.3e", maxv.back() );
            else
                readout[0] = '\0';
            rightAligned( readout, &dim_col );

            const std::string plt_id = "##plt_" + p.title;
            if ( ImPlot::BeginPlot( plt_id.c_str(), ImVec2( -1, 90 ),
                                    ImPlotFlags_NoTitle | ImPlotFlags_NoLegend |
                                    ImPlotFlags_NoMouseText | ImPlotFlags_NoBoxSelect | ImPlotFlags_NoMenus ) ) {
                ImPlot::SetupAxes( "sample", "value", ImPlotAxisFlags_None, ImPlotAxisFlags_None );
                if ( panel_follow_.y ) {
                    double lo = 1e30, hi = -1e30;
                    for ( float x : maxv ) { lo = std::min( lo, (double)x ); hi = std::max( hi, (double)x ); }
                    for ( float x : minv ) { lo = std::min( lo, (double)x ); hi = std::max( hi, (double)x ); }
                    if ( lo <= hi ) padValueRange( lo, hi );
                    else            { lo = 0.0; hi = 1.0; }
                    ImPlot::SetupAxisLimits( ImAxis_Y1, lo, hi, ImPlotCond_Always );
                }
                {
                    ImPlotSpec s; s.LineColor = comps[compIndex( CompAbs )].col; s.LineWeight = 1.4f;
                    ImPlot::PlotLine( ( "##plt_max_" + p.title ).c_str(), maxv.data(), (int)maxv.size(), 1.0, 0.0, s );
                }
                if ( minv.size() == maxv.size() && !minv.empty() ) {
                    ImPlotSpec s; s.LineColor = ImVec4( 0.6f, 0.6f, 0.9f, 1.f ); s.LineWeight = 1.f;
                    ImPlot::PlotLine( ( "##plt_min_" + p.title ).c_str(), minv.data(), (int)minv.size(), 1.0, 0.0, s );
                }
                breakFollowOnInteraction( panel_follow_ );
                ImPlot::EndPlot();
            }
        }
        sectionCardEnd();
    }
    if ( shown == 0 )
        ImGui::TextDisabled( "No open panels with history yet." );

    ImGui::EndChild();
}

void OverviewWindow::renderMatrices( GuiContext& ctx ) {
    if ( ctx.matrix_stats.entries.empty() ) {
        ImGui::TextDisabled( "No matrices available." );
        return;
    }

    // --- pinned toolbar ------------------------------------------------------
    beginToolbarGroup( "History" );
    (void)toggleChip( "Show histories##ovw_hist", show_matrix_history_, Theme::accent() );
    attachTooltip( "Draw a max-|z| history mini-plot under each matrix card" );
    if ( show_matrix_history_ ) {
        ImGui::SameLine();
        // inlineInt needs an int field, but the layout field stays float; edit a
        // copy and write it back, clamping to [16, kMaxHist].
        int window_samples = (int)matrix_hist_window_;
        if ( inlineInt( "Window", "##ovw_mwin", &window_samples, 16,
                        (int)MatrixStatsEntry::kMaxHist, 160.f, "window %d" ) )
            matrix_hist_window_ =
                (float)std::clamp( window_samples, 16, (int)MatrixStatsEntry::kMaxHist );
    }
    endToolbarGroup();

    toolbarSeparator( "Filter" );
    beginToolbarGroup( "Filter" );
    ImGui::SetNextItemWidth( 150.f );
    ImGui::InputTextWithHint( "##ovw_mat_filter", "Search matrices...", mat_filter_, sizeof( mat_filter_ ) );
    endToolbarGroup();

    const float list_max  = std::max( 60.f, ImGui::GetContentRegionAvail().y - 8.f );
    float       list_pane = ( list_h_ > 0.f ) ? list_h_ : list_max;
    if ( draggableSplitterV( "##ovw_mat_split", list_pane, 60.f, list_max, /*pane_below=*/true ) )
        list_h_ = list_pane;
    ImGui::BeginChild( "##ovw_mat_list", ImVec2( 0.f, list_pane ), ImGuiChildFlags_None );

    const int  shown_max = std::min( (int)ctx.matrix_stats.entries.size(), ctx.matrices.count() );
    const auto comps     = standardComponents();
    const ImVec4 dim_col = Theme::textDim();
    int        shown     = 0;

    for ( int i = 0; i < shown_max; i++ ) {
        const auto& e = ctx.matrix_stats.entries[i];
        if ( !labelMatches( mat_filter_, e.label ) ) continue;
        ++shown;

        const std::string card = "##mtx_card_" + e.label;
        const bool        vis  = sectionCardBegin( card.c_str(), 12.f, 8.f );
        if ( vis ) {
            cardAccent( comps[compIndex( CompAbs )].col );
            ImGui::PushID( e.label.c_str() );

            if ( e.max_abs.empty() ) {
                ImGui::TextUnformatted( e.label.c_str() );
                rightAligned( "n/a", &dim_col );
                ImGui::TextDisabled( "No samples yet." );
                ImGui::PopID();
                sectionCardEnd();
                continue;
            }

            ImGui::TextUnformatted( e.label.c_str() );
            {
                char head[96];
                snprintf( head, sizeof( head ), "|z|max=%.3e   mean=%.3e",
                          e.max_abs.back(), e.mean_abs.back() );
                rightAligned( head, &dim_col );
            }

            // 2x3 metric grid: readable at a glance, unlike the old single line.
            if ( ImGui::BeginTable( "##mtx_metrics", 3,
                                    ImGuiTableFlags_SizingStretchSame | ImGuiTableFlags_NoSavedSettings ) ) {
                const auto cell = []( const char* label, const char* value ) {
                    ImGui::TableNextColumn();
                    ImGui::TextDisabled( "%s", label );
                    ImGui::TextUnformatted( value );
                };
                char buf[4][48];
                snprintf( buf[0], sizeof( buf[0] ), "%.3e", e.max_abs.back() );
                snprintf( buf[1], sizeof( buf[1] ), "%.3e", e.max_abs2.back() );
                snprintf( buf[2], sizeof( buf[2] ), "%.3e", e.mean_abs.back() );
                cell( "|z| max", buf[0] );
                cell( "|z|^2 max", buf[1] );
                cell( "mean |z|", buf[2] );

                ImGui::TableNextRow();
                snprintf( buf[0], sizeof( buf[0] ), "%.3e .. %.3e", e.min_re.back(), e.max_re.back() );
                snprintf( buf[1], sizeof( buf[1] ), "%.3e .. %.3e", e.min_im.back(), e.max_im.back() );
                snprintf( buf[2], sizeof( buf[2] ), "%d", (int)e.max_abs.size() );
                cell( "Re range", buf[0] );
                cell( "Im range", buf[1] );
                cell( "samples", buf[2] );
                ImGui::EndTable();
            }

            if ( show_matrix_history_ ) {
                const int  n_win = std::min( (int)matrix_hist_window_, (int)e.max_abs.size() );
                const auto hv    = lastN( e.max_abs, (size_t)n_win );
                const auto hlo   = lastN( e.min_re, (size_t)n_win );
                if ( ImPlot::BeginPlot( "##mstat", ImVec2( -1, 70 ),
                                        ImPlotFlags_NoTitle | ImPlotFlags_NoLegend |
                                        ImPlotFlags_NoMouseText | ImPlotFlags_NoBoxSelect | ImPlotFlags_NoMenus ) ) {
                    ImPlot::SetupAxes( nullptr, nullptr, ImPlotAxisFlags_NoDecorations,
                                       ImPlotAxisFlags_NoDecorations | ImPlotAxisFlags_AutoFit );
                    ImPlotSpec s; s.LineColor = ImVec4( 0.3f, 0.9f, 0.7f, 1.f ); s.LineWeight = 1.3f;
                    ImPlot::PlotLine( "##mstat_hm", hv.data(), (int)hv.size(), 1.0, 0.0, s );
                    ImPlot::EndPlot();
                }
                (void)hlo;
            }

            ImGui::PopID();
        }
        sectionCardEnd();
    }

    if ( shown == 0 )
        ImGui::TextDisabled( "No matrix matches the filter." );

    ImGui::EndChild();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
