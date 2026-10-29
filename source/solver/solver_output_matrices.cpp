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

void PHOENIX::Solver::outputMatrices( const Type::uint32 start_x, const Type::uint32 end_x, const Type::uint32 start_y, const Type::uint32 end_y, const Type::uint32 increment, const std::string& suffix, const std::string& prefix, const std::vector<std::string>* keys ) {
    auto header_information = PHOENIX::FileHandler::Header( system.p.L_x * ( end_x - start_x ) / system.p.N_c, system.p.L_y * ( end_y - start_y ) / system.p.N_r, system.p.dx, system.p.dy, system.p.t );
    auto fft_header_information = PHOENIX::FileHandler::Header( -1.0 * ( end_x - start_x ) / system.p.N_c, -1.0 * ( end_y - start_y ) / system.p.N_r, 2.0 / system.p.N_c, 2.0 / system.p.N_r, system.p.t );
    const std::vector<std::string>& selection = keys ? *keys : system.output_keys;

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
            if ( h.tagged_complex ) {
                Type::host_vector<Type::complex> buffer( system.p.N_c * system.p.N_r );
                h.tagged->toHostComplex( buffer.data(), buffer.size() );
                shift( buffer, system.p.N_c, system.p.N_r );
                filehandler.queueComplexMatrix( std::move( buffer ), start_x, end_x, start_y, end_y, system.p.N_c, system.p.N_r, increment, fft_header_information, base );
            } else {
                Type::host_vector<Type::real> buffer( system.p.N_c * system.p.N_r );
                h.tagged->toHostReal( buffer.data(), buffer.size() );
                shift( buffer, system.p.N_c, system.p.N_r );
                filehandler.queueRealMatrix( std::move( buffer ), start_x, end_x, start_y, end_y, system.p.N_c, system.p.N_r, increment, fft_header_information, base );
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
        const Type::uint32 inc = increment == 0 ? 1u : increment;
        const Type::uint32 out_w = ( cx1 > cx0 ) ? ( cx1 - cx0 + inc - 1 ) / inc : 0u;
        const Type::uint32 out_h = ( cy1 > cy0 ) ? ( cy1 - cy0 + inc - 1 ) / inc : 0u;
        if ( out_w == 0 || out_h == 0 ) continue;

        if ( h.complex_mat ) {
            const Type::uint32 groups = h.complex_mat->matrixCount();
            for ( Type::uint32 g = 0; g < groups; ++g ) {
                const std::string name = g == 0 ? base : prefix + slot.output_name + "_" + std::to_string( g ) + suffix;
                Type::host_vector<Type::complex> buffer = h.complex_mat->extractRegion( cx0, cy0, out_w, out_h, inc, inc, g );
                if ( buffer.empty() ) continue;
                filehandler.queueComplexMatrix( std::move( buffer ), 0, out_w, 0, out_h, out_w, out_h, 1, header_information, name );
            }
        } else if ( h.real_mat ) {
            const Type::uint32 groups = h.real_mat->matrixCount();
            for ( Type::uint32 g = 0; g < groups; ++g ) {
                const std::string name = g == 0 ? base : prefix + slot.output_name + "_" + std::to_string( g ) + suffix;
                Type::host_vector<Type::real> buffer = h.real_mat->extractRegion( cx0, cy0, out_w, out_h, inc, inc, g );
                if ( buffer.empty() ) continue;
                filehandler.queueRealMatrix( std::move( buffer ), 0, out_w, 0, out_h, out_w, out_h, 1, header_information, name );
            }
        }
    }
}

void PHOENIX::Solver::outputIntervalMatrices() {
    if ( !system.output_plan.interval.configured ) return;
    const std::string prefix = filehandler.matricesOutputPrefix( "series" );
    const std::string suffix = "_" + std::to_string( system.p.t );
    outputMatrices( 0, system.p.N_c, 0, system.p.N_r, 1u, suffix, prefix, &system.intervalOutputKeys() );
}

void PHOENIX::Solver::outputInitialMatrices() {
    PHOENIX::print::info( "--------------------------- Outputting Initial Matrices ---------------------------", PHOENIX::print::Style::Bold );
    auto header_information = PHOENIX::FileHandler::Header( system.p.L_x, system.p.L_y, system.p.dx, system.p.dy, system.p.t );
    const std::vector<std::string>& selection = system.initialOutputKeys();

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
            system.filehandler.outputMatrixToFile( buffer.data(), system.p.N_c, system.p.N_r, header_information, "initial_" + key );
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
                system.filehandler.outputMatrixToFile( buffer.data(), system.p.N_c, system.p.N_r, fft_header, key );
            } else {
                Type::host_vector<Type::real> buffer( system.p.N_c * system.p.N_r );
                h.tagged->toHostReal( buffer.data(), buffer.size() );
                shift( buffer, system.p.N_c, system.p.N_r );
                system.filehandler.outputMatrixToFile( buffer.data(), system.p.N_c, system.p.N_r, fft_header, key );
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
                system.filehandler.outputMatrixToFile( buffer.data(), system.p.N_c, system.p.N_r, group_header, name );
            } else if ( h.real_mat ) {
                Type::host_vector<Type::real> buffer = h.real_mat->getFullMatrix( true, (Type::uint32)g );
                system.filehandler.outputMatrixToFile( buffer.data(), system.p.N_c, system.p.N_r, group_header, name );
            }
        }
    }

    if ( selected == 0 )
        PHOENIX::print::info( "No initial matrices selected for output (see --output / --output not initial)." );
    else
        PHOENIX::print::debug( "Initial matrix dump selected " + std::to_string( selected ) + " slot(s)." );
}
