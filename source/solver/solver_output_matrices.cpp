#include <cstddef>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "solver/solver.hpp"
#include "system/definition/active_system.hpp"
#include "system/definition/envelope_registry.hpp"
#include "system/definition/matrix_registry.hpp"
#include "misc/print.hpp"

// NOTE: `getFullMatrix(true)` gathers through the SHARED static full-grid
// staging buffer (DeviceMatrix::fullGridBuffer), so it must not be called
// concurrently for two matrices. Matrix output is deliberately single-threaded
// here, which is what makes the shared staging safe. If output is ever
// parallelized, each worker needs its own staging buffer (a toFullCopy()-style
// method) before doing so.

// C1 subplan 12 (extended by 18): output is driven by the declared matrix
// registry instead of the hard-coded `fileoutputkeys` list. A slot is written
// under its declared `output_name` (the matrix name unless the declaration
// overrides it) when the `--output` token list selects it
// (`System::selectedForRuntimeOutput` / `selectedForInitialOutput`) — by name,
// on-disk alias, glob, `all`, or the `& output` flag, with `not <pattern>`
// exclusions. Every allocated group of a multi-group matrix is written
// (`KEY`, `KEY_1`, ...). No GP matrix names remain in this file.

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
// `default` layer (a constant) is not dumped, matching the pre-C1 behaviour.
bool hasInitialSource( const PHOENIX::System::MatrixSlot& slot, const PHOENIX::Envelope* env ) {
    if ( env ) return true;
    for ( const PHOENIX::System::InitLayer& l : slot.init )
        if ( l.kind == PHOENIX::System::InitKind::File || l.kind == PHOENIX::System::InitKind::Copy )
            return true;
    return false;
}

std::string outputName( const PHOENIX::System::MatrixSlot& slot ) {
    return slot.output_name.empty() ? slot.name : slot.output_name;
}

// `-dense` allocates every declared matrix, so `slot.active` alone would output
// a guard-gated matrix (e.g. the reservoir) that the run does not actually use.
// The evaluated guard map keeps output matching the pre-C1 behaviour: a
// guard-off matrix is skipped even when allocation was forced.
bool guardAllows( const PHOENIX::SystemParameters& system, const PHOENIX::System::MatrixSlot& slot ) {
    if ( !slot.only_when ) return true;
    const auto it = system.guard_defines.find( *slot.only_when );
    return it == system.guard_defines.end() ? true : it->second != 0;
}

// The pre-C1 runtime output wrote the FFT scratch only while the FFT filter was
// scheduled (`fft_every < t_max`). Keep that: an allocated-but-unscheduled FFT
// buffer (e.g. `-dense`) is not a meaningful spectrum.
bool fftScheduled( const PHOENIX::SystemParameters& system ) {
    return system.fft_every < system.t_max;
}

} // namespace

void PHOENIX::Solver::outputMatrices( const Type::uint32 start_x, const Type::uint32 end_x, const Type::uint32 start_y, const Type::uint32 end_y, const Type::uint32 increment, const std::string& suffix, const std::string& prefix ) {
    auto header_information = PHOENIX::FileHandler::Header( system.p.L_x * ( end_x - start_x ) / system.p.N_c, system.p.L_y * ( end_y - start_y ) / system.p.N_r, system.p.dx, system.p.dy, system.p.t );
    auto fft_header_information = PHOENIX::FileHandler::Header( -1.0 * ( end_x - start_x ) / system.p.N_c, -1.0 * ( end_y - start_y ) / system.p.N_r, 2.0 / system.p.N_c, 2.0 / system.p.N_r, system.p.t );

    for ( const System::MatrixSlot& slot : matrix.registry().slots() ) {
        if ( !slot.active ) continue;
        if ( !guardAllows( system, slot ) ) continue;
        if ( !System::selectedForRuntimeOutput( slot, system.output_keys ) ) continue;

        const std::string base = prefix + outputName( slot ) + suffix;
        MatrixContainer::SlotHandle h = matrix.handleFor( slot.name );
        if ( !h.bound ) continue;

        // FFT scratch/mask: a full-grid buffer, not a subgrid DeviceMatrix, and
        // written with the FFT-space header. `count() == 0` means FFT is off and
        // the buffer was never allocated; an unscheduled filter is skipped.
        if ( h.tagged ) {
            if ( slot.fft_filter_by && !fftScheduled( system ) ) continue;
            if ( h.tagged->count() == 0 ) continue;
            if ( h.tagged_complex ) {
                Type::host_vector<Type::complex> buffer( system.p.N_c * system.p.N_r );
                h.tagged->toHost( buffer.data() );
                filehandler.queueComplexMatrix( buffer, start_x, end_x, start_y, end_y, system.p.N_c, system.p.N_r, increment, fft_header_information, base );
            } else {
                Type::host_vector<Type::real> buffer( system.p.N_c * system.p.N_r );
                h.tagged->toHost( buffer.data() );
                filehandler.queueRealMatrix( buffer, start_x, end_x, start_y, end_y, system.p.N_c, system.p.N_r, increment, fft_header_information, base );
            }
            continue;
        }

        // C1 subplan 18: write every allocated group. Group 0 is the plain
        // `<output_name>`; group k>0 gets a `_k` suffix before the caller's
        // suffix (`KEY`, `KEY_1`, ...), matching the initial dump.
        if ( h.complex_mat ) {
            const Type::uint32 groups = h.complex_mat->matrixCount();
            for ( Type::uint32 g = 0; g < groups; ++g ) {
                const std::string name = g == 0 ? base : prefix + outputName( slot ) + "_" + std::to_string( g ) + suffix;
                Type::host_vector<Type::complex> buffer = h.complex_mat->getFullMatrix( true, g );
                filehandler.queueComplexMatrix( buffer, start_x, end_x, start_y, end_y, system.p.N_c, system.p.N_r, increment, header_information, name );
            }
        } else if ( h.real_mat ) {
            const Type::uint32 groups = h.real_mat->matrixCount();
            for ( Type::uint32 g = 0; g < groups; ++g ) {
                const std::string name = g == 0 ? base : prefix + outputName( slot ) + "_" + std::to_string( g ) + suffix;
                Type::host_vector<Type::real> buffer = h.real_mat->getFullMatrix( true, g );
                filehandler.queueRealMatrix( buffer, start_x, end_x, start_y, end_y, system.p.N_c, system.p.N_r, increment, header_information, name );
            }
        }
    }
}

void PHOENIX::Solver::outputInitialMatrices() {
    PHOENIX::print::info( "--------------------------- Outputting Initial Matrices ---------------------------", PHOENIX::print::Style::Bold );
    auto header_information = PHOENIX::FileHandler::Header( system.p.L_x, system.p.L_y, system.p.dx, system.p.dy, system.p.t );

    for ( const System::MatrixSlot& slot : matrix.registry().slots() ) {
        if ( !slot.active ) continue;
        if ( !guardAllows( system, slot ) ) continue;
        if ( !System::selectedForInitialOutput( slot, system.output_keys ) ) continue;

        MatrixContainer::SlotHandle h = matrix.handleFor( slot.name );
        if ( !h.bound ) continue;

        const std::string key = outputName( slot );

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

        // FFT filter masks live in a full-grid tagged buffer.
        if ( h.tagged ) {
            if ( !fftScheduled( system ) ) continue;
            if ( h.tagged->count() == 0 ) continue;
            if ( h.tagged_complex ) {
                Type::host_vector<Type::complex> buffer( system.p.N_c * system.p.N_r );
                h.tagged->toHost( buffer.data() );
                system.filehandler.outputMatrixToFile( buffer.data(), system.p.N_c, system.p.N_r, header_information, key );
            } else {
                Type::host_vector<Type::real> buffer( system.p.N_c * system.p.N_r );
                h.tagged->toHost( buffer.data() );
                system.filehandler.outputMatrixToFile( buffer.data(), system.p.N_c, system.p.N_r, header_information, key );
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
}
