#include <algorithm>
#include <cstddef>
#include <string>
#include <type_traits>
#include <vector>

#include "core/types.hpp"
#include "solver/solver.hpp"
#include "system/definition/active_system.hpp"
#include "system/definition/envelope_registry.hpp"
#include "system/definition/matrix_registry.hpp"
#include "misc/print.hpp"

// `getFullMatrix(true)` gathers through the SHARED static full-grid
// staging buffer (DeviceMatrix::fullGridBuffer), so it must not be called
// concurrently for two matrices. Matrix output is deliberately single-threaded
// here, which is what makes the shared staging safe. If output is ever
// parallelized, each worker needs its own staging buffer (a toFullCopy()-style
// method) before doing so.

// Output is driven by the declared matrix registry. A slot is written under its
// resolved `output_name` (the declared `& file_name`, else the matrix name)
// when the `--output` token list selects it (`System::selectedForRuntimeOutput`
// / `selectedForInitialOutput`) — by name, on-disk alias, glob, `all`, or the
// `& output` flag, with `not <pattern>` exclusions. Every allocated group of a
// multi-group matrix is written (`KEY`, `KEY_1`, ...).

namespace {

// The first declared envelope slot that targets `matrix_name` (through its
// `group` expansion) with a non-empty Envelope, or nullptr. The initial dump
// uses it for the per-group oscillator header of an input envelope matrix.
const PHOENIX::Envelope* initialEnvelopeFor( const PHOENIX::SystemParameters& system,
                                             const std::string& matrix_name ) {
    const PHOENIX::System::SystemDocument& doc = PHOENIX::System::activeDocument();
    for ( const PHOENIX::System::EnvelopeSlot& s : system.envelope_registry.slots() ) {
        if ( !s.envelope || s.envelope->size() == 0 ) continue;
        for ( const PHOENIX::System::EnvelopeTarget& t : system.envelope_registry.targets( doc, s ) )
            if ( t.matrix == matrix_name ) return s.envelope;
    }
    return nullptr;
}

// An input matrix is dumped at startup when it actually has initial data: a
// non-empty targeting envelope, or a file/copy init layer. A matrix with only a
// `default` layer (a constant) is not dumped.
bool hasInitialSource( const PHOENIX::System::MatrixSlot& slot, const PHOENIX::Envelope* env ) {
    if ( env ) return true;
    for ( const PHOENIX::System::InitLayer& l : slot.init )
        if ( l.kind == PHOENIX::System::InitKind::File || l.kind == PHOENIX::System::InitKind::Copy )
            return true;
    return false;
}

// A guard-gated matrix (e.g. the reservoir) is skipped when its guard is off,
// even if it was allocated on demand. The evaluated guard map decides.
bool guardAllows( const PHOENIX::SystemParameters& system, const PHOENIX::System::MatrixSlot& slot ) {
    if ( !slot.only_when ) return true;
    const auto it = system.guard_defines.find( *slot.only_when );
    return it == system.guard_defines.end() ? true : it->second != 0;
}

// The FFT spectrum is written only while the FFT transform is scheduled
// (`--fft` given or SSFM): an allocated-but-unscheduled buffer is not a
// meaningful spectrum.
bool fftScheduled( const PHOENIX::SystemParameters& system ) {
    return system.fftScheduled();
}

} // namespace

void PHOENIX::Solver::outputMatrices( const Type::uint32 start_x, const Type::uint32 end_x, const Type::uint32 start_y, const Type::uint32 end_y, const Type::uint32 increment_x, const Type::uint32 increment_y, const std::string& suffix, const std::string& prefix, const std::vector<std::string>* keys, const OutputRule* rule ) {
    const std::vector<std::string>& selection = keys ? *keys : system.output_keys;
    // Per-output format/precision. Empty/-1 means "inherit the run-global
    // --output type/precision"; a bare selection block is the legacy fallback.
    const std::string item_format = ( rule && rule->format_set ) ? rule->format
                                  : ( system.output_plan.legacy_format_set ? system.output_plan.legacy_format : std::string() );
    const int         item_precision = ( rule && rule->precision_set ) ? rule->precision
                                     : ( system.output_plan.legacy_precision_set ? system.output_plan.legacy_precision : -1 );

    for ( const System::MatrixSlot& slot : matrix.registry().slots() ) {
        if ( !slot.active ) continue;
        if ( !guardAllows( system, slot ) ) continue;
        if ( !System::selectedForRuntimeOutput( slot, selection ) ) continue;

        const std::string base = prefix + slot.output_name + suffix;
        MatrixContainer::SlotHandle h = matrix.handleFor( slot.name );
        if ( !h.bound ) continue;

        // FFT scratch/mask: a full-grid buffer, not a subgrid DeviceMatrix, and
        // written with the FFT-space header. `count() == 0` means FFT is off and
        // the buffer was never allocated; an unscheduled filter is skipped.
        if ( h.tagged ) {
            if ( slot.fft_scratch && !fftScheduled( system ) ) continue;
            if ( h.tagged->count() == 0 ) continue;
            // On disk the spectrum is stored SHIFTED (DC centred), which is what
            // the FFT-space header describes and what every display shows. The
            // in-memory tagged buffer stays in native FFT order - applyFFTFilter
            // and the GUI blit depend on it.
            const auto shift = []( auto& buf, Type::uint32 nc, Type::uint32 nr ) {
                using Elem = typename std::decay_t<decltype( buf )>::value_type;
                Type::host_vector<Elem> out( buf.size() );
                for ( Type::uint32 r = 0; r < nr; ++r ) {
                    const Type::uint32 rs = ( r + nr / 2 ) % nr;
                    for ( Type::uint32 c = 0; c < nc; ++c ) {
                        const Type::uint32 cs = ( c + nc / 2 ) % nc;
                        out[(std::size_t)rs * nc + cs] = buf[(std::size_t)r * nc + c];
                    }
                }
                buf.swap( out );
            };
            const Type::uint32 inc_x = increment_x == 0 ? 1u : increment_x;
            const Type::uint32 inc_y = increment_y == 0 ? 1u : increment_y;
            const Type::uint32 cx0 = std::min( start_x, system.p.N_c );
            const Type::uint32 cx1 = std::min( end_x, system.p.N_c );
            const Type::uint32 cy0 = std::min( start_y, system.p.N_r );
            const Type::uint32 cy1 = std::min( end_y, system.p.N_r );
            const Type::uint32 out_w = ( cx1 > cx0 ) ? ( cx1 - cx0 + inc_x - 1 ) / inc_x : 0u;
            const Type::uint32 out_h = ( cy1 > cy0 ) ? ( cy1 - cy0 + inc_y - 1 ) / inc_y : 0u;
            if ( out_w == 0 || out_h == 0 ) continue;
            const PHOENIX::FileHandler::Header fft_header(
                -1.0 * out_w / system.p.N_c, -1.0 * out_h / system.p.N_r,
                2.0 / system.p.N_c, 2.0 / system.p.N_r, system.p.t );
            const auto gather = [&]( auto& full, auto& compact ) {
                using Elem = typename std::decay_t<decltype( compact )>::value_type;
                compact.resize( (std::size_t)out_w * out_h );
                for ( Type::uint32 r = 0; r < out_h; ++r )
                    for ( Type::uint32 c = 0; c < out_w; ++c )
                        compact[(std::size_t)r * out_w + c] =
                            static_cast<Elem>( full[(std::size_t)( cy0 + r * inc_y ) * system.p.N_c + ( cx0 + c * inc_x )] );
            };
            if ( h.tagged_complex ) {
                Type::host_vector<Type::complex> buffer( system.p.N_c * system.p.N_r );
                h.tagged->toHostComplex( buffer.data(), buffer.size() );
                shift( buffer, system.p.N_c, system.p.N_r );
                Type::host_vector<Type::complex> compact;
                gather( buffer, compact );
                filehandler.queueComplexMatrix( std::move( compact ), 0, out_w, 0, out_h, out_w, out_h, 1, fft_header, base, item_format, item_precision );
            } else {
                Type::host_vector<Type::real> buffer( system.p.N_c * system.p.N_r );
                h.tagged->toHostReal( buffer.data(), buffer.size() );
                shift( buffer, system.p.N_c, system.p.N_r );
                Type::host_vector<Type::real> compact;
                gather( buffer, compact );
                filehandler.queueRealMatrix( std::move( compact ), 0, out_w, 0, out_h, out_w, out_h, 1, fft_header, base, item_format, item_precision );
            }
            continue;
        }

        // Write every allocated group. Group 0 is the plain `<output_name>`;
        // group k>0 gets a `_k` suffix before the caller's suffix (`KEY`,
        // `KEY_1`, ...), matching the initial dump.
        //
        // The region is gathered ON DEVICE into a compact buffer and only those
        // elements are downloaded (DeviceMatrix::extractRegion), so a history
        // sub-window/subsample never pays for a full-grid host copy. The buffer
        // is already cropped, so it is queued as a full w x h matrix with
        // increment 1.
        const auto clamp = []( Type::uint32 s, Type::uint32 e, Type::uint32 n ) {
            return std::pair<Type::uint32, Type::uint32>{ s > n ? n : s, e > n ? n : e };
        };
        const auto [cx0, cx1] = clamp( start_x, end_x, system.p.N_c );
        const auto [cy0, cy1] = clamp( start_y, end_y, system.p.N_r );
        const Type::uint32 inc_x = increment_x == 0 ? 1u : increment_x;
        const Type::uint32 inc_y = increment_y == 0 ? 1u : increment_y;
        const Type::uint32 out_w = ( cx1 > cx0 ) ? ( cx1 - cx0 + inc_x - 1 ) / inc_x : 0u;
        const Type::uint32 out_h = ( cy1 > cy0 ) ? ( cy1 - cy0 + inc_y - 1 ) / inc_y : 0u;
        if ( out_w == 0 || out_h == 0 ) continue;
        const PHOENIX::FileHandler::Header header_information(
            out_w * system.p.dx * inc_x, out_h * system.p.dy * inc_y,
            system.p.dx * inc_x, system.p.dy * inc_y, system.p.t );

        if ( h.complex_mat ) {
            const Type::uint32 groups = h.complex_mat->matrixCount();
            for ( Type::uint32 g = 0; g < groups; ++g ) {
                const std::string name = g == 0 ? base : prefix + slot.output_name + "_" + std::to_string( g ) + suffix;
                Type::host_vector<Type::complex> buffer = h.complex_mat->extractRegion( cx0, cy0, out_w, out_h, inc_x, inc_y, g );
                if ( buffer.empty() ) continue;
                filehandler.queueComplexMatrix( std::move( buffer ), 0, out_w, 0, out_h, out_w, out_h, 1, header_information, name, item_format, item_precision );
            }
        } else if ( h.real_mat ) {
            const Type::uint32 groups = h.real_mat->matrixCount();
            for ( Type::uint32 g = 0; g < groups; ++g ) {
                const std::string name = g == 0 ? base : prefix + slot.output_name + "_" + std::to_string( g ) + suffix;
                Type::host_vector<Type::real> buffer = h.real_mat->extractRegion( cx0, cy0, out_w, out_h, inc_x, inc_y, g );
                if ( buffer.empty() ) continue;
                filehandler.queueRealMatrix( std::move( buffer ), 0, out_w, 0, out_h, out_w, out_h, 1, header_information, name, item_format, item_precision );
            }
        }
    }
}

void PHOENIX::Solver::outputIntervalMatrices() {
    if ( !system.output_plan.interval.configured ) return;
    const std::string prefix = filehandler.matricesOutputPrefix( "series" );
    const std::string suffix = "_" + std::to_string( system.p.t );
    outputMatrices( 0, system.p.N_c, 0, system.p.N_r, 1u, 1u, suffix, prefix, &system.intervalOutputKeys(), &system.output_plan.interval );
}

void PHOENIX::Solver::outputInitialMatrices() {
    PHOENIX::print::info( "--------------------------- Outputting Initial Matrices ---------------------------", PHOENIX::print::Style::Bold );
    auto header_information = PHOENIX::FileHandler::Header( system.p.L_x, system.p.L_y, system.p.dx, system.p.dy, system.p.t );
    const std::vector<std::string>& selection = system.initialOutputKeys();
    const std::string item_format = system.output_plan.initial.format_set ? system.output_plan.initial.format
                                  : ( system.output_plan.legacy_format_set ? system.output_plan.legacy_format : std::string() );
    const int item_precision = system.output_plan.initial.precision_set ? system.output_plan.initial.precision
                             : ( system.output_plan.legacy_precision_set ? system.output_plan.legacy_precision : -1 );

    std::size_t selected = 0;
    for ( const System::MatrixSlot& slot : matrix.registry().slots() ) {
        if ( !slot.active ) continue;
        if ( !guardAllows( system, slot ) ) continue;
        if ( !System::selectedForInitialOutput( slot, selection ) ) continue;
        ++selected;

        MatrixContainer::SlotHandle h = matrix.handleFor( slot.name );
        if ( !h.bound ) continue;

        const std::string key = slot.output_name;

        // State components: the initial-condition host vector is the source of
        // truth, written under the `initial_<output-name>` name.
        if ( h.state && h.initial_host ) {
            Type::host_vector<Type::complex> buffer = *h.initial_host;
            system.filehandler.outputMatrixToFile( buffer.data(), 0, system.p.N_c, 0, system.p.N_r, system.p.N_c, system.p.N_r, 1u, header_information, "initial_" + key, item_format, item_precision );
            continue;
        }

        // Input envelope matrices (pump/pulse/potential/fft_mask/...): written
        // once per group, with the envelope's oscillator header when it has one.
        if ( slot.role != System::MatrixRole::Input ) continue;
        const Envelope* env = initialEnvelopeFor( system, slot.name );
        if ( !hasInitialSource( slot, env ) ) continue;

        // FFT filter masks live in a full-grid tagged buffer. Stored shifted on
        // disk (DC centred), like the runtime FFT output.
        if ( h.tagged ) {
            if ( !fftScheduled( system ) ) continue;
            if ( h.tagged->count() == 0 ) continue;
            const auto shift = []( auto& buf, Type::uint32 nc, Type::uint32 nr ) {
                using Elem = typename std::decay_t<decltype( buf )>::value_type;
                Type::host_vector<Elem> out( buf.size() );
                for ( Type::uint32 r = 0; r < nr; ++r ) {
                    const Type::uint32 rs = ( r + nr / 2 ) % nr;
                    for ( Type::uint32 c = 0; c < nc; ++c ) {
                        const Type::uint32 cs = ( c + nc / 2 ) % nc;
                        out[(std::size_t)rs * nc + cs] = buf[(std::size_t)r * nc + c];
                    }
                }
                buf.swap( out );
            };
            auto fft_header = PHOENIX::FileHandler::Header( -1.0 * system.p.N_c / system.p.N_c, -1.0, 2.0 / system.p.N_c, 2.0 / system.p.N_r, system.p.t );
            if ( h.tagged_complex ) {
                Type::host_vector<Type::complex> buffer( system.p.N_c * system.p.N_r );
                h.tagged->toHostComplex( buffer.data(), buffer.size() );
                shift( buffer, system.p.N_c, system.p.N_r );
                system.filehandler.outputMatrixToFile( buffer.data(), 0, system.p.N_c, 0, system.p.N_r, system.p.N_c, system.p.N_r, 1u, fft_header, key, item_format, item_precision );
            } else {
                Type::host_vector<Type::real> buffer( system.p.N_c * system.p.N_r );
                h.tagged->toHostReal( buffer.data(), buffer.size() );
                shift( buffer, system.p.N_c, system.p.N_r );
                system.filehandler.outputMatrixToFile( buffer.data(), 0, system.p.N_c, 0, system.p.N_r, system.p.N_c, system.p.N_r, 1u, fft_header, key, item_format, item_precision );
            }
            continue;
        }

        const int groups = h.complex_mat ? (int)h.complex_mat->matrixCount()
                         : h.real_mat    ? (int)h.real_mat->matrixCount()
                                         : ( slot.group_count > 0 ? slot.group_count : 1 );
        for ( int g = 0; g < groups; g++ ) {
            FileHandler::Header group_header = header_information;
            if ( env && (std::size_t)g < env->t0.size() && (std::size_t)g < env->freq.size() && (std::size_t)g < env->sigma.size() )
                group_header = PHOENIX::FileHandler::Header( system.p.L_x, system.p.L_y, system.p.dx, system.p.dy, system.p.t, env->t0[(std::size_t)g], env->freq[(std::size_t)g], env->sigma[(std::size_t)g] );
            const std::string name = g > 0 ? key + "_" + std::to_string( g ) : key;

            if ( h.complex_mat ) {
                Type::host_vector<Type::complex> buffer = h.complex_mat->getFullMatrix( true, (Type::uint32)g );
                system.filehandler.outputMatrixToFile( buffer.data(), 0, system.p.N_c, 0, system.p.N_r, system.p.N_c, system.p.N_r, 1u, group_header, name, item_format, item_precision );
            } else if ( h.real_mat ) {
                Type::host_vector<Type::real> buffer = h.real_mat->getFullMatrix( true, (Type::uint32)g );
                system.filehandler.outputMatrixToFile( buffer.data(), 0, system.p.N_c, 0, system.p.N_r, system.p.N_c, system.p.N_r, 1u, group_header, name, item_format, item_precision );
            }
        }
    }

    if ( selected == 0 )
        PHOENIX::print::info( "No initial matrices selected for output (see --output / --output not initial)." );
    else
        PHOENIX::print::debug( "Initial matrix dump selected " + std::to_string( selected ) + " slot(s)." );
}
