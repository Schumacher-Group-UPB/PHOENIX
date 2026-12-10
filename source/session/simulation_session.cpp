/**
 * @file simulation_session.cpp
 * @brief The session's solver thread, its channel clocks and the analysis handoff.
 */

#include "session/simulation_session.hpp"

#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <variant>

#include "core/types.hpp"
#include "compute/device.hpp"
#include "misc/benchmark_export.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "misc/shortest_real.hpp"
#include "misc/kernel_cost.hpp"
#include "misc/timeit.hpp"
#include "solver/solver.hpp"
#include "solver/solver_factory.hpp"
#include "system/change_timeline.hpp"
#include "system/event_timeline.hpp"
#include "system/filehandler.hpp"
#include "system/phoenix_project.hpp"
#include "system/phoenix_resume.hpp"
#include "system/run_manifest.hpp"
#include "system/definition/active_system.hpp"
#include "system/run_summary.hpp"
#include "analysis/matrix_stats.hpp"
#include "system/system_parameters.hpp"
#include "system/zone_edit.hpp"

namespace PHOENIX {

namespace {

/**
 * @brief Builds a `SystemParameters` from a runstring's tokens.
 * A relaunch always goes through here rather than re-initialising an existing
 * instance, because SystemParameters::init() is only a partial reset. `argv[0]`
 * is a placeholder program name.
 * @param[in] tokens [const std::vector<std::string>&] Runstring tokens without the program name.
 * @return [std::unique_ptr<SystemParameters>] Owning parameter set parsed from `tokens`.
 */
std::unique_ptr<SystemParameters> makeSystem( const std::vector<std::string>& tokens ) {
    std::vector<std::string> args;
    args.reserve( tokens.size() + 1 );
    args.push_back( "phoenix" );
    for ( const auto& t : tokens ) args.push_back( t );

    std::vector<char*> argv;
    argv.reserve( args.size() );
    for ( auto& a : args ) argv.push_back( a.data() );

    return std::make_unique<SystemParameters>( (int)argv.size(), argv.data() );
}

/**
 * @brief Resolves an analysis matrix name to the solver's host data.
 * Name resolution goes through the matrix registry by declared or on-disk output
 * name, never by name shape, so it works for any declared matrix and any number
 * of state components. The engine calls this under the display mutex while the
 * solver thread holds it, which makes the device-to-host sync and the group
 * summation safe.
 */
class SolverMatrixSource final : public PHOENIX::Analysis::MatrixSource {
   public:
    /**
     * @brief Binds the source to a solver's matrix registry and device matrices.
     * @param[in,out] solver [PHOENIX::Solver&] Solver whose matrices are read; must outlive the source.
     */
    explicit SolverMatrixSource( PHOENIX::Solver& solver ) : solver_( solver ) {}

    /**
     * @brief Fills `out` from the matrix's aggregated host mirror.
     * @param[in] name [const std::string&] Declared or on-disk output name of the matrix.
     * @param[in,out] out [PHOENIX::Analysis::MatrixSlice&] Receives the host pointers, element count and grid dimensions.
     * @return [bool] true when the name resolves to a non-empty matrix; false otherwise.
     */
    bool resolve( const std::string& name, PHOENIX::Analysis::MatrixSlice& out ) const override {
        MatrixContainer::SlotHandle h = solver_.matrix.handleForOutput( name );
        if ( !h.bound ) return false;
        if ( h.complex_mat ) return fill( *h.complex_mat, out );
        if ( h.real_mat ) return fill( *h.real_mat, out );
        return false;
    }

    /**
     * @brief Physical grid extent along x.
     * @return [double] Extent along x in the system's length unit (`L_x`).
     */
    double physLenX() const override { return (double)solver_.system.p.L_x; }
    /**
     * @brief Physical grid extent along y.
     * @return [double] Extent along y in the system's length unit (`L_y`).
     */
    double physLenY() const override { return (double)solver_.system.p.L_y; }
    /**
     * @brief Whether the x boundary is periodic.
     * @return [bool] `periodic_boundary_x` of the running system.
     */
    bool periodicX() const override { return solver_.system.p.periodic_boundary_x; }
    /**
     * @brief Whether the y boundary is periodic.
     * @return [bool] `periodic_boundary_y` of the running system.
     */
    bool periodicY() const override { return solver_.system.p.periodic_boundary_y; }

    /**
     * @brief Device-side min/max and mean of one matrix.
     * Uses the reduce maps, so the stats channel never needs a full host mirror.
     * @param[in] name [const std::string&] Declared or on-disk output name of the matrix.
     * @param[in,out] out [PHOENIX::Analysis::MatrixStatsFrame&] Receives max |.|^2, max |.|, real and imaginary min/max and mean |.|.
     * @return [bool] true when `out` was filled; false when the name is unknown or the matrix is empty.
     */
    bool stats( const std::string& name, PHOENIX::Analysis::MatrixStatsFrame& out ) const override {
        if ( auto* c = pickComplex( name ) ) return fillStats( *c, out );
        if ( auto* r = pickReal( name ) ) return fillStats( *r, out );
        return false;
    }

    /**
     * @brief True when `name` resolves to a matrix that can be reduced.
     * @param[in] name [const std::string&] Declared or on-disk output name of the matrix.
     * @return [bool] true when the name resolves to a complex or real matrix.
     */
    bool supportsStats( const std::string& name ) const override {
        return pickComplex( name ) != nullptr || pickReal( name ) != nullptr;
    }

    /**
     * @brief Reads one element for a point track, without downloading the matrix.
     * @param[in] name [const std::string&] Declared or on-disk output name of the matrix.
     * @param[in] col [int] Column index (x); negative values are rejected.
     * @param[in] row [int] Row index (y); negative values are rejected.
     * @param[in,out] is_complex [bool&] Set to whether the matrix is complex.
     * @param[in,out] out [PHOENIX::Analysis::ScalarComponents&] Receives the abs, re, im and arg components of the element.
     * @return [bool] true on success; false for a negative index, unknown name or failed extraction.
     */
    bool samplePoint( const std::string& name, int col, int row,
                      bool& is_complex, PHOENIX::Analysis::ScalarComponents& out ) const override {
        if ( col < 0 || row < 0 ) return false;
        if ( auto* c = pickComplex( name ) ) {
            Type::complex v;
            if ( !c->extractPoint( (Type::uint32)col, (Type::uint32)row, v ) ) return false;
            is_complex = true;
            out = PHOENIX::Analysis::decomposeComplex( v );
            return true;
        }
        if ( auto* r = pickReal( name ) ) {
            Type::real v;
            if ( !r->extractPoint( (Type::uint32)col, (Type::uint32)row, v ) ) return false;
            is_complex = false;
            out = PHOENIX::Analysis::decomposeReal( (float)v );
            return true;
        }
        return false;
    }

    /**
     * @brief Reads one line for a cut track, as one gather plus a compact download.
     * @param[in] name [const std::string&] Declared or on-disk output name of the matrix.
     * @param[in] axis [int] Line orientation passed to the matrix's line extractor.
     * @param[in] index [int] Index of the line along the other axis; negative values are rejected.
     * @param[in,out] is_complex [bool&] Set to whether the matrix is complex.
     * @param[in,out] abs_f [std::vector<float>&] Receives the per-element magnitude, resized to the line length.
     * @param[in,out] re_f [std::vector<float>&] Receives the per-element real part, resized to the line length.
     * @param[in,out] im_f [std::vector<float>&] Receives the per-element imaginary part, resized to the line length.
     * @param[in,out] arg_f [std::vector<float>&] Receives the per-element phase, resized to the line length.
     * @return [bool] true on success; false for a negative index, unknown name or empty line.
     */
    bool sampleCut( const std::string& name, int axis, int index, int,
                    bool& is_complex, std::vector<float>& abs_f, std::vector<float>& re_f,
                    std::vector<float>& im_f, std::vector<float>& arg_f ) const override {
        if ( index < 0 ) return false;
        Type::host_vector<Type::complex> cv;
        Type::host_vector<Type::real>    rv;
        if ( auto* c = pickComplex( name ) ) {
            cv = c->extractLine( axis, (Type::uint32)index );
            is_complex = true;
        } else if ( auto* r = pickReal( name ) ) {
            rv = r->extractLine( axis, (Type::uint32)index );
            is_complex = false;
        } else {
            return false;
        }
        const size_t n = is_complex ? cv.size() : rv.size();
        if ( n == 0 ) return false;
        abs_f.resize( n ); re_f.resize( n ); im_f.resize( n ); arg_f.resize( n );
        for ( size_t i = 0; i < n; ++i ) {
            const PHOENIX::Analysis::ScalarComponents comp =
                is_complex ? PHOENIX::Analysis::decomposeComplex( cv[i] )
                           : PHOENIX::Analysis::decomposeReal( (float)rv[i] );
            abs_f[i] = comp.abs; re_f[i] = comp.re; im_f[i] = comp.im; arg_f[i] = comp.arg;
        }
        return true;
    }

    /**
     * @brief Reads many points of one matrix in a single gather and readback.
     * @param[in] name [const std::string&] Declared or on-disk output name of the matrix.
     * @param[in] coords [const std::vector<std::pair<int, int>>&] Points as (column, row) pairs; any negative coordinate rejects the whole batch.
     * @param[in,out] is_complex [bool&] Set to whether the matrix is complex on success.
     * @param[in,out] out [std::vector<PHOENIX::Analysis::ScalarComponents>&] Receives one component set per coordinate, in input order.
     * @return [bool] true on success; false for a negative coordinate, unknown name or failed readback.
     */
    bool samplePointsBatch( const std::string& name,
                            const std::vector<std::pair<int, int>>& coords,
                            bool& is_complex,
                            std::vector<PHOENIX::Analysis::ScalarComponents>& out ) const override {
        for ( const auto& coord : coords )
            if ( coord.first < 0 || coord.second < 0 ) return false;
        std::vector<std::pair<Type::uint32, Type::uint32>> pts;
        pts.reserve( coords.size() );
        for ( const auto& coord : coords ) pts.emplace_back( (Type::uint32)coord.first, (Type::uint32)coord.second );

        if ( auto* c = pickComplex( name ) ) {
            std::vector<Type::complex> vals;
            if ( !c->extractPoints( pts, vals ) ) return false;
            out.resize( vals.size() );
            for ( size_t i = 0; i < vals.size(); ++i ) out[i] = PHOENIX::Analysis::decomposeComplex( vals[i] );
            is_complex = true;
            return true;
        }
        if ( auto* r = pickReal( name ) ) {
            std::vector<Type::real> vals;
            if ( !r->extractPoints( pts, vals ) ) return false;
            out.resize( vals.size() );
            for ( size_t i = 0; i < vals.size(); ++i ) out[i] = PHOENIX::Analysis::decomposeReal( (float)vals[i] );
            is_complex = false;
            return true;
        }
        return false;
    }

    /**
     * @brief Reads many lines of one matrix in a single gather and readback.
     * @param[in] name [const std::string&] Declared or on-disk output name of the matrix.
     * @param[in] slices [const std::vector<std::pair<int, int>>&] Lines as (axis, index) pairs passed to the matrix's line extractor.
     * @param[in,out] is_complex [bool&] Set to whether the matrix is complex on success.
     * @param[in,out] out [std::vector<PHOENIX::Analysis::CutSamples>&] Receives one four-channel line per slice, in input order.
     * @return [bool] true on success; false for an unknown name or failed readback.
     */
    bool sampleCutsBatch( const std::string& name,
                          const std::vector<std::pair<int, int>>& slices,
                          bool& is_complex,
                          std::vector<PHOENIX::Analysis::CutSamples>& out ) const override {
        if ( auto* c = pickComplex( name ) ) {
            std::vector<Type::host_vector<Type::complex>> frames;
            if ( !c->extractLines( slices, frames ) ) return false;
            out.resize( frames.size() );
            for ( size_t i = 0; i < frames.size(); ++i ) packCut( frames[i], out[i] );
            is_complex = true;
            return true;
        }
        if ( auto* r = pickReal( name ) ) {
            std::vector<Type::host_vector<Type::real>> frames;
            if ( !r->extractLines( slices, frames ) ) return false;
            out.resize( frames.size() );
            for ( size_t i = 0; i < frames.size(); ++i ) packCut( frames[i], out[i] );
            is_complex = false;
            return true;
        }
        return false;
    }

   private:
    /**
     * @brief Decomposes one line frame into the four scalar channels.
     * @tparam U Element type of the frame (`Type::complex` or `Type::real`).
     * @param[in] frame [const Type::host_vector<U>&] Line of matrix elements.
     * @param[in,out] out [PHOENIX::Analysis::CutSamples&] Receives the abs, re, im and arg channels, resized to the frame length.
     */
    template <typename U>
    static void packCut( const Type::host_vector<U>& frame, PHOENIX::Analysis::CutSamples& out ) {
        out.abs.resize( frame.size() ); out.re.resize( frame.size() );
        out.im.resize( frame.size() );  out.arg.resize( frame.size() );
        for ( size_t i = 0; i < frame.size(); ++i ) {
            PHOENIX::Analysis::ScalarComponents comp;
            if constexpr ( std::is_same_v<U, Type::complex> )
                comp = PHOENIX::Analysis::decomposeComplex( frame[i] );
            else
                comp = PHOENIX::Analysis::decomposeReal( (float)frame[i] );
            out.abs[i] = comp.abs; out.re[i] = comp.re; out.im[i] = comp.im; out.arg[i] = comp.arg;
        }
    }

    /**
     * @brief Points the slice at the matrix's aggregated display mirror.
     * The host analysis path needs the mirror retained and current.
     * syncDisplayAggregate() downloads at most once per generation and keeps the
     * mirror; a multi-group envelope matrix is summed instead.
     * @tparam T Matrix element type (`Type::complex` or `Type::real`).
     * @param[in] dm [const PHOENIX::DeviceMatrix<T>&] Device matrix whose display aggregate is read.
     * @param[in,out] out [PHOENIX::Analysis::MatrixSlice&] Receives the host data pointer, element count and grid dimensions.
     * @return [bool] true when the matrix is non-empty and has display data; false otherwise.
     */
    template <typename T>
    bool fill( const PHOENIX::DeviceMatrix<T>& dm, PHOENIX::Analysis::MatrixSlice& out ) const {
        if ( dm.getTotalSize() == 0 ) return false;
        out.is_complex = std::is_same_v<T, Type::complex>;
        auto& nonconst = const_cast<PHOENIX::DeviceMatrix<T>&>( dm );
        nonconst.syncDisplayAggregate();
        const auto& v = nonconst.getDisplayData();
        if ( v.empty() ) return false;
        out.cdata = out.is_complex ? reinterpret_cast<const Type::complex*>( v.data() ) : nullptr;
        out.rdata = out.is_complex ? nullptr : reinterpret_cast<const Type::real*>( v.data() );
        out.n     = v.size();
        out.n_c   = (int)solver_.system.p.N_c;
        out.n_r   = (int)solver_.system.p.N_r;
        return true;
    }

    /**
     * @brief The complex storage of `raw`, or nullptr when it is real or unknown.
     * @param[in] raw [const std::string&] Declared or on-disk output name.
     * @return [PHOENIX::DeviceMatrix<Type::complex>*] Complex device matrix, or nullptr.
     */
    PHOENIX::DeviceMatrix<Type::complex>* pickComplex( const std::string& raw ) const {
        return solver_.matrix.handleForOutput( raw ).complex_mat;
    }

    /**
     * @brief The real storage of `raw`, or nullptr when it is complex or unknown.
     * @param[in] raw [const std::string&] Declared or on-disk output name.
     * @return [PHOENIX::DeviceMatrix<Type::real>*] Real device matrix, or nullptr.
     */
    PHOENIX::DeviceMatrix<Type::real>* pickReal( const std::string& raw ) const {
        return solver_.matrix.handleForOutput( raw ).real_mat;
    }

    /**
     * @brief Fills a stats frame from one matrix.
     * A backend without the fused stats family keeps the four separate
     * reductions and logs the fallback once, so a run is never silently slow.
     * @tparam T Matrix element type (`Type::complex` or `Type::real`).
     * @param[in,out] dm [PHOENIX::DeviceMatrix<T>&] Device matrix to reduce.
     * @param[in,out] out [PHOENIX::Analysis::MatrixStatsFrame&] Receives the reduction results and `valid`.
     * @return [bool] true when the matrix is non-empty; false otherwise.
     */
    template <typename T>
    static bool fillStats( PHOENIX::DeviceMatrix<T>& dm, PHOENIX::Analysis::MatrixStatsFrame& out ) {
        if ( dm.getTotalSize() == 0 ) return false;
        if ( dm.supportsStats() ) {
            const PHOENIX::Reduce::Stats s = dm.stats();
            out.max_abs2 = (double)s.abs2_max;
            out.max_abs  = std::sqrt( s.abs2_max > Type::real( 0 ) ? (double)s.abs2_max : 0.0 );
            out.min_re = (double)s.re_min; out.max_re = (double)s.re_max;
            out.min_im = (double)s.im_min; out.max_im = (double)s.im_max;
            const double cells = (double)dm.cellCount();
            out.mean_abs = cells > 0.0 ? (double)s.abs_sum / cells : 0.0;
            out.valid = true;
            return true;
        }
        static bool fallback_logged = false;
        if ( !fallback_logged ) {
            fallback_logged = true;
            PHOENIX::print::info( "Matrix stats: fused reduction unavailable on this backend; using the separate min/max/mean reductions" );
        }
        const auto [a_lo, a_hi] = dm.minmax( PHOENIX::KernelRuntime::ReduceMap::Abs2 );
        (void)a_lo;
        out.max_abs2 = (double)a_hi;
        out.max_abs  = std::sqrt( a_hi > Type::real( 0 ) ? (double)a_hi : 0.0 );
        const auto [r_lo, r_hi] = dm.minmax( PHOENIX::KernelRuntime::ReduceMap::Re );
        out.min_re = (double)r_lo; out.max_re = (double)r_hi;
        const auto [i_lo, i_hi] = dm.minmax( PHOENIX::KernelRuntime::ReduceMap::Im );
        out.min_im = (double)i_lo; out.max_im = (double)i_hi;
        out.mean_abs = (double)dm.meanAbs();
        out.valid = true;
        return true;
    }

    PHOENIX::Solver& solver_; ///< Solver whose matrices are read.
};

}

bool SimulationSession::output_auto_suffix_ = false; ///< Process-wide flag behind setOutputAutoSuffix(); read by initializeSolver().

void SimulationSession::setOutputAutoSuffix( bool enabled ) {
    output_auto_suffix_ = enabled;
}

bool SimulationSession::outputAutoSuffix() {
    return output_auto_suffix_;
}

SimulationSession::SimulationSession( SystemParameters& external ) : owned_system_( nullptr ), system_( external ) {
}

SimulationSession::SimulationSession( std::unique_ptr<SystemParameters> owned )
    : owned_system_( std::move( owned ) ), system_( *owned_system_ ) {
}

SimulationSession::SimulationSession( std::vector<std::string> tokens )
    : SimulationSession( makeSystem( tokens ) ) {
}

SimulationSession::~SimulationSession() {
    stop();
}

bool SimulationSession::initializeSolver() {
    try {
        if ( output_auto_suffix_ )
            system_.filehandler.useRunSubdirectory();

        Compute::Device::select( system_.backend, system_.cuda_device );
        Compute::Device::bindCurrentThread( system_.backend, system_.cuda_device );

        TimeIt::clear();
        KernelCostStore::clear();

        solver_ = SolverFactory::create( system_ );
        solver_->initialize();

        analysis_source_ = std::make_unique<SolverMatrixSource>( *solver_ );
        analysis_.configure( system_.analysis_point_tracks,
                             system_.analysis_cut_tracks,
                             system_.analysis_matrix_stats,
                             analysis_source_.get() );

        analysis_.setEnvelopeReferenceResolver( [this]( const std::string& slot, PHOENIX::Output::MatrixData& out ) {
            const Envelope* env = static_cast<const SystemParameters&>( system_ ).envelopeSlot( slot );
            if ( !env || env->size() == 0 ) return false;
            const Envelope::Dimensions dim{ system_.p.N_c, system_.p.N_r, system_.p.L_x, system_.p.L_y, system_.p.dx, system_.p.dy };
            out.complex = true;
            out.cols    = system_.p.N_c;
            out.rows    = system_.p.N_r;
            out.rdata.clear();
            out.cdata.assign( (std::size_t)system_.p.N_c * system_.p.N_r, Type::complex{} );
            const_cast<Envelope*>( env )->calculate( system_.filehandler, out.cdata.data(), Envelope::AllGroups, dim );
            return true;
        } );
        analysis_.setScalarLookup( [this]( const std::string& name ) -> double {
            const PHOENIX::ParamValue v = system_.resolveIdentifier( name );
            if ( const auto* r = std::get_if<Type::real>( &v ) ) return (double)*r;
            if ( const auto* i = std::get_if<int>( &v ) ) return (double)*i;
            if ( const auto* b = std::get_if<bool>( &v ) ) return *b ? 1.0 : 0.0;
            throw std::runtime_error( "observable: '" + name + "' is "
                                      + ( std::holds_alternative<Type::complex>( v ) ? "complex" : "a string" )
                                      + "; observable expressions read real scalars only" );
        } );
        analysis_.setFieldOutputDir( system_.filehandler.outputPath + "analysis" );
        std::string obs_err;
        analysis_.setTrackers( system_.analysis_observables, system_.analysis_topology_tracks,
                               system_.analysis_mode_tracks, obs_err );
        if ( !obs_err.empty() )
            PHOENIX::print::warn( "Analysis observable/tracker warning:\n" + obs_err );

        worker_.setHandler( [this]( PHOENIX::Analysis::AnalysisBatch& batch ) {
            analysis_.compute( batch );
            if ( !solver_ ) return;
            std::lock_guard<std::mutex> lk( thread_state_.display_mutex );
            analysis_.commit( batch, [this]( const std::string& name, double value ) {
                solver_->cache_map_scalar[name].push_back( (Type::real)value );
            } );
        } );
        worker_.start();
        PHOENIX::print::info( "Output/analysis worker started" );

        RunManifest::writeRunManifest( system_, solver_.get(), system_.filehandler.outputPath, false );
    } catch ( const std::exception& e ) {
        solver_.reset();
        error_  = e.what();
        state_  = State::Failed;
        return false;
    } catch ( ... ) {
        solver_.reset();
        error_  = "unknown (non-std::exception)";
        state_  = State::Failed;
        return false;
    }
    return true;
}

void SimulationSession::solverThreadFunc( int cuda_device ) {
    PHOENIX::Solver&            solver = *solver_;
    PHOENIX::SystemParameters&  system = system_;
    PHOENIX::SolverThreadState& st     = thread_state_;

    Compute::Device::select( system.backend, cuda_device );
    Compute::Device::bindCurrentThread( system.backend, cuda_device );

    double complete_duration = 0.0;

    struct ChannelClock {
        PHOENIX::Type::uint32 last_iter   = 0;
        double                last_active = 0.0; ///< active (non-paused) seconds at last service
    };
    PHOENIX::EventTimeline timeline; ///< Resolves every simulation-time event: cadence ticks, `at` lists, dt changes.
    timeline.reset( system.p.t );
    std::uint32_t pending = 0;       ///< Consumer bits of timeline events that fired and are not served yet.
    std::size_t   merged_warned = 0; ///< Merge count already reported to the log.
    bool          snapshot_warned = false; ///< The missing snapshot sink was already reported.
    std::array<ChannelClock, PHOENIX::kOutputChannelCount> clocks{};
    for ( auto& c : clocks )
        c.last_iter = system.iteration;

    double                                 active_wall = 0.0;
    std::chrono::steady_clock::time_point  pass_start  = std::chrono::steady_clock::now();

    const auto channel_due = [&]( PHOENIX::OutputChannel ch, double now_active ) {
        if ( pending & PHOENIX::channelConsumer( ch ) ) return true;
        const bool headless_gui_default = ch == PHOENIX::OutputChannel::Gui && system.disableRender &&
                                          !system.output_schedule.isOverridden( ch );
        const PHOENIX::Cadence& cad = headless_gui_default ? system.output_schedule.global
                                                           : system.output_schedule.effective( ch );
        if ( !cad.enabled ) return false;
        const std::size_t i = static_cast<std::size_t>( static_cast<int>( ch ) );
        switch ( cad.unit ) {
            case PHOENIX::CadenceUnit::Picoseconds:
                return false;
            case PHOENIX::CadenceUnit::Iterations:
                return static_cast<long long>( system.iteration ) >=
                       static_cast<long long>( clocks[i].last_iter ) +
                           static_cast<long long>( std::ceil( cad.value ) );
            case PHOENIX::CadenceUnit::Seconds:
                return now_active >= clocks[i].last_active + cad.value;
        }
        return false;
    };
    const auto advance_channel = [&]( PHOENIX::OutputChannel ch, double now_active ) {
        const std::size_t i = static_cast<std::size_t>( static_cast<int>( ch ) );
        pending &= ~PHOENIX::channelConsumer( ch );
        clocks[i].last_iter   = system.iteration;
        clocks[i].last_active = now_active;
    };

    const auto run_start    = std::chrono::steady_clock::now();
    auto       throttle_next = run_start; ///< deadline of the next iteration under max_sim_ps_per_second
    double     throttle_t    = system.p.t; ///< simulation time at the previous throttle call
    auto       steady_start = run_start; ///< steady-state wall origin
    double     steady_t_sim = 0.0;       ///< simulation time at that origin
    size_t     steady_iter0 = 0;         ///< iteration count at that origin
    bool       steady_started = false;

    const auto reportDivergence = [&] {
        const PHOENIX::Solver::Divergence& d = solver.divergence();
        divergence_message_ = "state became non-finite at t = " + PHOENIX::CLIO::to_str( d.t )
            + " ps (iteration " + std::to_string( d.iteration ) + ", last finite check at t = "
            + PHOENIX::CLIO::to_str( d.last_finite_t ) + " ps); the step dt = " + PHOENIX::CLIO::to_str( system.p.dt )
            + " is too large for this run. Reduce it with --time " + PHOENIX::shortestReal( system.t_max )
            + " step " + PHOENIX::shortestReal( solver.suggestedTimestep() );
        PHOENIX::print::error( divergence_message_, PHOENIX::print::Style::ColorText );
        diverged_.store( true, std::memory_order_release );
        st.stop.store( true );
    };

    try {
    PHOENIX::print::QuietScope quiet;
    while ( system.p.t < system.t_max && !st.stop.load() ) {
        {
            std::unique_lock<std::mutex> lk( st.pause_mutex );
            st.solver_actually_paused.store( true );
            st.pause_cv.wait( lk, [&] { return ( !st.paused.load() && !st.hold.load() ) || st.stop.load(); } );
            st.solver_actually_paused.store( false );
        }
        if ( st.stop.load() ) break;

        const auto body_t0 = std::chrono::steady_clock::now();
        pass_start = body_t0;
        bool interrupted_by_pause = false;
        {
            bool force_fixed_time_step = false;

            long long next_iter = -1;  bool have_iter = false;
            for ( int ci = 0; ci < PHOENIX::kOutputChannelCount; ++ci ) {
                const PHOENIX::Cadence& cad =
                    system.output_schedule.effective( static_cast<PHOENIX::OutputChannel>( ci ) );
                if ( !cad.enabled || cad.unit != PHOENIX::CadenceUnit::Iterations ) continue;
                const long long d = static_cast<long long>( clocks[(std::size_t)ci].last_iter ) +
                                    static_cast<long long>( std::ceil( cad.value ) );
                if ( !have_iter || d < next_iter ) { next_iter = d; have_iter = true; }
            }
            solver.setNextBoundaryIteration( have_iter ? next_iter : -1 );

            timeline.sync( system.output_schedule,
                           system.output_plan.at_times.empty() ? std::vector<PHOENIX::AtTime>{} : system.atDumpTimes(),
                           system.dt_schedule, system.t_max, system.p.dt, system.p.t );
            if ( timeline.mergedCount() != merged_warned ) {
                merged_warned = timeline.mergedCount();
                if ( merged_warned > 0 )
                    PHOENIX::print::warn( std::to_string( merged_warned ) + " exact event(s) closer than a hundredth of dt were merged into the preceding event." );
            }

            for ( ;; ) {
                pending |= timeline.advance( system.p.t );
                pending &= ~PHOENIX::kDtChangeConsumer;
                if ( system.p.t >= system.t_max || st.stop.load() ) break;
                if ( st.paused.load() ) break;
                const double now_active = active_wall +
                    std::chrono::duration<double>( std::chrono::steady_clock::now() - pass_start ).count();
                bool any_due = ( pending & PHOENIX::kDumpConsumer ) != 0;
                for ( int ci = 0; ci < PHOENIX::kOutputChannelCount && !any_due; ++ci )
                    if ( channel_due( static_cast<PHOENIX::OutputChannel>( ci ), now_active ) ) any_due = true;
                if ( any_due ) break;

                auto dt = system.p.dt;
                const double next_exact = timeline.nextExactTime();
                solver.setNextBoundaryTime( std::isfinite( next_exact ) ? next_exact : 0.0 );
                const double next_approximate = timeline.nextApproximateTime();
                solver.setNextApproximateTime( std::isfinite( next_approximate ) ? next_approximate : 0.0 );
                if ( std::isfinite( next_exact ) ) {
                    const double tol = PHOENIX::EventTimeline::landingTolerance( next_exact );
                    const double remaining = next_exact - system.p.t;
                    if ( remaining > tol && system.p.t + system.p.dt > next_exact + tol ) {
                        system.p.dt = remaining;
                        force_fixed_time_step = true;
                    }
                }
                auto result = solver.iterate( force_fixed_time_step );
                if ( force_fixed_time_step ) { force_fixed_time_step = false; system.p.dt = dt; }

                {
                    auto& tl = system.timeline;
                    while ( auto ev = tl.peek() ) {
                        if ( system.p.t < ev->sim_time + tl.time_offset ) break;
                        if ( !ev->applied && ev->category == PHOENIX::EventCategory::Parameter && ev->key == "--zone" ) {
                            try {
                                std::lock_guard<std::mutex> lk( st.display_mutex );
                                solver.setZones( PHOENIX::Zones::parseZoneLines( ev->value ) );
                                PHOENIX::print::info( "ChangeTimeline: --zone applied at t = " + std::to_string( system.p.t ) );
                            } catch ( const std::exception& ex ) {
                                PHOENIX::print::error( std::string( "ChangeTimeline: zone change rejected, the zones stay as they are: " ) + ex.what() );
                            }
                            tl.markCurrentApplied();
                        } else if ( !ev->applied ) {
                            PHOENIX::applyTimelineEvent( system, *ev );
                            tl.markCurrentApplied();
                            if ( system.disableRender ) {
                                solver.refreshGuardsAndReconcile();
                            } else {
                                solver.structural_reconcile_requested.store( true );
                            }
                            solver.parameters_are_dirty.store( true );
                        }
                        tl.advanceEvent();
                    }
                }

                if ( !result ) break;
                st.throttle( throttle_next, system.p.t - throttle_t );
                throttle_t = system.p.t;

                const double      hold_t    = st.hold_at_t.load();
                const std::size_t hold_iter = st.hold_at_iteration.load();
                if ( ( hold_t >= 0.0 && system.p.t >= hold_t ) ||
                     ( hold_iter > 0 && system.iteration >= hold_iter ) ) {
                    st.hold_at_t.store( -1.0 );
                    st.hold_at_iteration.store( 0 );
                    {
                        std::lock_guard<std::mutex> lk( st.display_mutex );
                        if ( !system.disableRender ) {
                            solver.syncDisplayMatrices();
                            if ( st.level_display_wanted.load( std::memory_order_relaxed ) ) solver.syncLevelDisplay( st.display_mirror_serial.load( std::memory_order_relaxed ) + 1 );
                            st.display_mirror_serial.fetch_add( 1, std::memory_order_release );
                        }
                        st.display_t.store( system.p.t );
                        st.display_iteration.store( system.iteration );
                    }
                    st.hold.store( true );
                    break;
                }
            }

            if ( st.paused.load() || st.hold.load() ) { interrupted_by_pause = true; }

            if ( !interrupted_by_pause ) {
                const double now_active = active_wall +
                    std::chrono::duration<double>( std::chrono::steady_clock::now() - pass_start ).count();
                bool serviced_any = false;
                PHOENIX::Analysis::AnalysisBatch worker_batch; ///< filled locked, submitted unlocked
                if ( pending & PHOENIX::kDumpConsumer ) {
                    solver.outputMatrices( 0, system.p.N_c, 0, system.p.N_r, 1u, 1u, "_at_" + std::to_string( system.p.t ), "",
                                           &system.atOutputKeys(), &system.output_plan.at_rule );
                    pending &= ~PHOENIX::kDumpConsumer;
                    serviced_any = true;
                }
                {
                    std::lock_guard<std::mutex> lk( st.display_mutex );
                    if ( channel_due( PHOENIX::OutputChannel::Gui, now_active ) ) {
                        if ( !system.disableRender ) {
                            solver.syncDisplayMatrices();
                            if ( st.level_display_wanted.load( std::memory_order_relaxed ) ) solver.syncLevelDisplay( st.display_mirror_serial.load( std::memory_order_relaxed ) + 1 );
                            st.display_mirror_serial.fetch_add( 1, std::memory_order_release );
                        }
                        advance_channel( PHOENIX::OutputChannel::Gui, now_active );
                        serviced_any = true;
                    }
                    if ( channel_due( PHOENIX::OutputChannel::Stats, now_active ) ) {
                        if ( system.scalarOutputSelected() )
                            solver.cacheValues();
                        analysis_.sampleStats( system.p.t );
                        if ( analysis_.hasOffThreadWork() ) {
                            worker_batch.t = system.p.t;
                            analysis_.collectDue( worker_batch );
                            if ( !worker_batch.empty() )
                                analysis_.resolveSnapshot( *analysis_source_, worker_batch );
                        }
                        advance_channel( PHOENIX::OutputChannel::Stats, now_active );
                        serviced_any = true;
                    }
                    if ( channel_due( PHOENIX::OutputChannel::Points, now_active ) ) {
                        analysis_.samplePoints( system.p.t );
                        advance_channel( PHOENIX::OutputChannel::Points, now_active );
                        serviced_any = true;
                    }
                    if ( channel_due( PHOENIX::OutputChannel::Cuts, now_active ) ) {
                        analysis_.sampleCuts( system.p.t );
                        advance_channel( PHOENIX::OutputChannel::Cuts, now_active );
                        serviced_any = true;
                    }
                    if ( channel_due( PHOENIX::OutputChannel::History, now_active ) ) {
                        solver.cacheMatrices();
                        advance_channel( PHOENIX::OutputChannel::History, now_active );
                        serviced_any = true;
                    }
                    if ( channel_due( PHOENIX::OutputChannel::Series, now_active ) ) {
                        solver.outputIntervalMatrices();
                        advance_channel( PHOENIX::OutputChannel::Series, now_active );
                        serviced_any = true;
                    }
                    if ( channel_due( PHOENIX::OutputChannel::Stability, now_active ) ) {
                        if ( system.p.t < system.t_max && !solver.checkStability() ) reportDivergence();
                        advance_channel( PHOENIX::OutputChannel::Stability, now_active );
                        serviced_any = true;
                    }
                    if ( channel_due( PHOENIX::OutputChannel::Snapshot, now_active ) ) {
                        if ( snapshot_sink_ ) snapshot_sink_( solver );
                        else if ( !snapshot_warned ) {
                            snapshot_warned = true;
                            PHOENIX::print::warn( "--process snapshot: snapshots are held by the GUI; this run has none, so the events are skipped." );
                        }
                        advance_channel( PHOENIX::OutputChannel::Snapshot, now_active );
                        serviced_any = true;
                    }
                }
                if ( !worker_batch.empty() )
                    worker_.submit( std::move( worker_batch ) );
                if ( serviced_any ) {
                    st.display_t.store( system.p.t );
                    st.display_iteration.store( system.iteration );
                }
            }
        }
        const auto body_t1 = std::chrono::steady_clock::now();
        const double body_s = std::chrono::duration<double>( body_t1 - body_t0 ).count();
        active_wall += body_s;
        PHOENIX::TimeIt::addTime( "Main-Loop", body_s );

        if ( !interrupted_by_pause ) {
            if ( !steady_started ) {
                const double prep_s = std::chrono::duration<double>( body_t1 - run_start ).count();
                PHOENIX::TimeIt::setPreparation( prep_s );
                PHOENIX::print::info( "Preparation (first output step, incl. JIT warm-up): "
                                      + PHOENIX::CLIO::to_str( prep_s ) + " s" );
                steady_start   = body_t1;
                steady_t_sim   = system.p.t;
                steady_iter0   = system.iteration;
                steady_started = true;
                PHOENIX::TimeIt::setWallStartSim( steady_t_sim );
                PHOENIX::TimeIt::setWallStartIter( steady_iter0 );
            }

            complete_duration = std::chrono::duration<double>( body_t1 - steady_start ).count();
            const size_t complete_iterations = system.iteration - steady_iter0;
            PHOENIX::TimeIt::setWallElapsed( complete_duration );
            st.display_elapsed.store( complete_duration );
            system.printCMD( complete_duration, complete_iterations, steady_t_sim );
        }
    }
    if ( !st.stop.load() ) {
        std::lock_guard<std::mutex> lk( st.display_mutex );
        if ( !solver.checkStability( true ) ) reportDivergence();
    }
    } catch ( const FatalError& ) {
        thread_failed_.store( true );
        st.stop.store( true );
    } catch ( const std::exception& e ) {
        PHOENIX::print::error( std::string( "Solver thread exception: " ) + e.what(), PHOENIX::print::Style::ColorText );
        thread_failed_.store( true );
        st.stop.store( true );
    } catch ( ... ) {
        PHOENIX::print::error( "Solver thread exception: unknown (non-std::exception)", PHOENIX::print::Style::ColorText );
        thread_failed_.store( true );
        st.stop.store( true );
    }

    thread_done_.store( true );
}

void SimulationSession::startThread() {
    if ( !solver_ ) return;
    thread_done_.store( false );
    thread_failed_.store( false );
    state_ = State::Running;
    PHOENIX::print::debug( "Simulation session starting on backend '" + system_.backend + "'" );
    PHOENIX::print::begincli();
    thread_ = std::thread( &SimulationSession::solverThreadFunc, this, system_.cuda_device );
}

void SimulationSession::join() {
    if ( thread_.joinable() ) thread_.join();
    if ( diverged_.load( std::memory_order_acquire ) ) {
        state_ = State::Failed;
        error_ = divergence_message_;
    } else if ( thread_failed_.load() )
        state_ = State::Failed;
    else if ( state_ == State::Running )
        state_ = State::Finished;
}

bool SimulationSession::threadFinished() const {
    return thread_done_.load();
}

void SimulationSession::halt() {
    thread_state_.stop.store( true );
    thread_state_.pause_cv.notify_all();
    join();
}

void SimulationSession::stop() {
    PHOENIX::print::trace( "SimulationSession::stop: halting and releasing the solver" );
    halt();

    worker_.stop();

    solver_.reset();

    PHOENIX::print::endcli();
}

bool SimulationSession::saveOnFinish() const {
    return save_on_finish_;
}

void SimulationSession::setSaveOnFinish( bool enabled ) {
    save_on_finish_ = enabled;
}

void SimulationSession::setProjectExport( std::string path, PhoenixProfile profile ) {
    project_export_path_    = std::move( path );
    project_export_profile_ = profile;
    save_on_finish_         = true;
}

void SimulationSession::setProjectExportExtras( std::function<void( PhoenixSaveData& )> extras ) {
    project_export_extras_ = std::move( extras );
}

void SimulationSession::setSnapshotSink( std::function<void( Solver& )> sink ) {
    snapshot_sink_ = std::move( sink );
}

void SimulationSession::finish() {
    if ( !solver_ ) return;
    PHOENIX::print::trace( "SimulationSession::finish begin" );

    worker_.drain();
    PHOENIX::print::info( "Output/analysis worker: " + std::to_string( worker_.completed() )
                          + " batch(es) processed, " + std::to_string( worker_.dropped() ) + " coalesced" );

    if ( system_.benchmark.enabled && system_.p.t >= system_.t_max ) {
        const std::string out_dir = system_.benchmark.path.empty()
                                        ? system_.filehandler.outputPath + "benchmarks/"
                                        : system_.benchmark.path;
        const auto run_id = PHOENIX::BenchmarkExport::exportRun( system_, out_dir );
        if ( !run_id.empty() )
            PHOENIX::print::info( "Benchmark exported: " + out_dir + "benchmark_" + run_id + ".json/.csv/_series.csv" );
        else
            PHOENIX::print::error( "Benchmark export failed" );

        if ( system_.benchmark.verbose ) {
            PHOENIX::BenchmarkExport::AggregateOptions opts;
            opts.filter = system_.benchmark.filter;
            opts.warmup = system_.benchmark.warmup;
            const auto meta    = PHOENIX::BenchmarkExport::collectMetadata( system_ );
            const auto kernels = PHOENIX::BenchmarkExport::aggregateKernels( opts );
            PHOENIX::print::plain( PHOENIX::BenchmarkExport::textSummary( meta, kernels ) );
        }
    }

    PHOENIX::RunSummary summary;
    if ( analysis_source_ ) {
        for ( const auto& decl : System::activeDocument().matrices ) {
            if ( !decl.output ) continue;
            PHOENIX::Analysis::MatrixSlice slice;
            if ( !analysis_source_->resolve( decl.name, slice ) || !slice.ok() ) continue;
            PHOENIX::RunSummaryMatrix row;
            row.label      = decl.name;
            row.is_complex = slice.is_complex;
            if ( PHOENIX::Analysis::scanMatrixStats( slice.cdata, slice.rdata, slice.n, row.stats ) )
                summary.matrices.push_back( std::move( row ) );
        }
    }

    system_.finishCMD();
    solver_->finalize();

    if ( system_.filehandler.hadWriteError() ) {
        state_ = State::Failed;
        error_ = "matrix output failed: " + system_.filehandler.firstWriteError();
    }

    syncAnalysisSpecs();
    if ( system_.analysis_requested && !system_.outputDisabled() ) {
        const size_t written = analysis_.finish( system_.filehandler.outputPath );
        if ( written > 0 )
            PHOENIX::print::info( "Analysis exported: " + std::to_string( written ) + " file(s) to "
                + system_.filehandler.outputPath + "analysis/" );
    }

    {
        std::vector<PHOENIX::RunSummaryMatrix> rows = std::move( summary.matrices );
        summary = PHOENIX::captureRunSummary( system_, state_ == State::Failed, error_ );
        summary.matrices = std::move( rows );
    }
    RunManifest::writeRunManifest( system_, solver_.get(), system_.filehandler.outputPath, true, &summary );

    system_.printSummary( PHOENIX::TimeIt::getTimes(), PHOENIX::TimeIt::getTimesTotal() );
    if ( !system_.outputDisabled() )
        PHOENIX::TimeIt::toFile( system_.filehandler.getFile( "times", "txt" ) );

    if ( save_on_finish_ ) {
        PHOENIX::PhoenixSaveData data;
        std::string              err;
        if ( PHOENIX::buildProjectSaveData( *this, project_export_profile_, data, err ) ) {
            if ( project_export_extras_ ) project_export_extras_( data );
            const std::string base = system_.filehandler.outputName.empty()
                                         ? std::string( "phoenix" )
                                         : system_.filehandler.outputName;
            const std::string path = project_export_path_.empty()
                                         ? system_.filehandler.workspacePath + base + ".phoenix"
                                         : project_export_path_;
            if ( PHOENIX::PhoenixProject::save( path, data, err ) )
                PHOENIX::print::info( "Project saved: " + path );
            else
                PHOENIX::print::error( "Project save failed: " + err );
        } else {
            PHOENIX::print::error( "Project save (state gather) failed: " + err );
        }
    }
    PHOENIX::print::trace( "SimulationSession::finish complete" );
}

void SimulationSession::syncAnalysisSpecs() {
    if ( !solver_ ) return;
    analysis_.exportSpecs( system_.analysis_point_tracks, system_.analysis_cut_tracks, system_.analysis_matrix_stats,
                           system_.analysis_topology_tracks, system_.analysis_mode_tracks );
    if ( !analysis_.empty() ) system_.analysis_requested = true;
}

}
