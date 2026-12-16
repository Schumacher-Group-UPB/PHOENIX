/**
 * @file analysis_test.cpp
 * @brief Pins the observable expression functions and field reduction, the analysis engine's point spectrum, peak tracker and writers that the GUI consumes, the shared matrix writer used for snapshots, and the delta-field normalisation.
 */

#include <cmath>
#include <complex>
#include <deque>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>

#include "analysis/analysis_engine.hpp"
#include "analysis/expression_reduce.hpp"
#include "analysis/grid_coords.hpp"
#include "analysis/kymograph.hpp"
#include "analysis/snapshot_compare.hpp"
#include "analysis/vocabulary.hpp"
#include "misc/matrix_io.hpp"
#include "system/definition/active_system.hpp"
#include "system/definition/system_document.hpp"

namespace PHOENIX::System {

/**
 * @brief Test stand-in for the system catalogue: an empty document, so no matrix name resolves.
 * @return [const SystemDocument&] The empty document.
 */
const SystemDocument& activeDocument() {
    static const SystemDocument doc;
    return doc;
}

}

using namespace PHOENIX;
using namespace PHOENIX::Analysis;

static int g_failures = 0;
static int g_checks   = 0;

#define CHECK( cond, msg )                                               \
    do {                                                                 \
        ++g_checks;                                                      \
        if ( !( cond ) ) {                                               \
            ++g_failures;                                                \
            std::printf( "FAIL [%s:%d] %s\n", __FILE__, __LINE__, msg ); \
        }                                                                \
    } while ( 0 )

namespace {

constexpr double kFreq = 0.8;  ///< tone frequency (1/ps)
constexpr double kDt   = 0.25; ///< sample spacing (ps)
constexpr int    kN    = 200;  ///< samples fed per point

/**
 * @brief Source whose every point reads cos(2*pi*f*t) at the time set by the test.
 */
class ToneSource : public MatrixSource {
   public:
    double t = 0.0; ///< current simulation time (ps)

    /**
     * @brief Never resolves a full matrix.
     * @return [bool] Always false.
     */
    bool resolve( const std::string&, MatrixSlice& ) const override { return false; }
    /**
     * @brief Returns the tone at the current time, as a complex value.
     * @param[out] is_complex [bool&] Set to true.
     * @param[out] out [ScalarComponents&] Receives |z|, Re, Im and arg of the tone.
     * @return [bool] Always true.
     */
    bool samplePoint( const std::string&, int, int, bool& is_complex, ScalarComponents& out ) const override {
        is_complex = true;
        out = decomposeComplex( Type::complex( std::cos( 2.0 * std::numbers::pi * kFreq * t ),
                                               std::sin( 2.0 * std::numbers::pi * kFreq * t ) ) );
        return true;
    }
    /**
     * @brief Horizontal physical extent.
     * @return [double] 1.
     */
    double physLenX() const override { return 1.0; }
    /**
     * @brief Vertical physical extent.
     * @return [double] 1.
     */
    double physLenY() const override { return 1.0; }
};

/**
 * @brief Source with two tones in one point and a line cut that peaks at a known position.
 */
class TwoToneSource : public ToneSource {
   public:
    /**
     * @brief Sum of two tones, so the tracker follows two peaks.
     * @param[out] is_complex [bool&] Set to true.
     * @param[out] out [ScalarComponents&] Receives the decomposed sample.
     * @return [bool] Always true.
     */
    bool samplePoint( const std::string&, int, int, bool& is_complex, ScalarComponents& out ) const override {
        is_complex = true;
        const double w1 = 2.0 * std::numbers::pi * 0.8, w2 = 2.0 * std::numbers::pi * 1.6;
        out = decomposeComplex( Type::complex( std::cos( w1 * t ) + 0.8 * std::cos( w2 * t ),
                                               std::sin( w1 * t ) + 0.8 * std::sin( w2 * t ) ) );
        return true;
    }
    /**
     * @brief An eight-cell cut whose maximum sits at cell 6.
     * @param[out] is_complex [bool&] Set to false.
     * @param[out] abs_f [std::vector<float>&] Receives the profile.
     * @param[out] re_f [std::vector<float>&] Receives the profile.
     * @param[out] im_f [std::vector<float>&] Receives zeros.
     * @param[out] arg_f [std::vector<float>&] Receives zeros.
     * @return [bool] Always true.
     */
    bool sampleCut( const std::string&, int, int, int, bool& is_complex, std::vector<float>& abs_f,
                    std::vector<float>& re_f, std::vector<float>& im_f, std::vector<float>& arg_f ) const override {
        is_complex = false;
        abs_f.assign( 8, 0.1f );
        abs_f[6] = 1.f;
        re_f = abs_f;
        im_f.assign( 8, 0.f );
        arg_f.assign( 8, 0.f );
        return true;
    }
    /**
     * @brief Physical extent along the columns.
     * @return [double] 8.
     */
    double physLenX() const override { return 8.0; }
    /**
     * @brief Physical extent along the rows.
     * @return [double] 8.
     */
    double physLenY() const override { return 8.0; }
};

/**
 * @brief Returns a scratch directory the file-backed cases write into.
 * @param[in] name [const char*] Sub-directory name.
 * @return [std::string] Path of the freshly emptied directory.
 */
std::string scratch( const char* name ) {
    const auto dir = std::filesystem::temp_directory_path() / "phoenix_analysis_test" / name;
    std::filesystem::remove_all( dir );
    std::filesystem::create_directories( dir );
    return dir.generic_string();
}

/**
 * @brief Reads a whole text file.
 * @param[in] path [const std::string&] File to read.
 * @return [std::string] Contents, or empty when the file cannot be opened.
 */
std::string slurp( const std::string& path ) {
    std::ifstream f( path, std::ios::binary );
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

/**
 * @brief First line of a text.
 * @param[in] s [const std::string&] Text.
 * @return [std::string] Text up to the first newline.
 */
std::string firstLine( const std::string& s ) {
    std::string line = s.substr( 0, s.find( '\n' ) );
    if ( !line.empty() && line.back() == '\r' ) line.pop_back();
    return line;
}

/**
 * @brief Feeds @p kN samples of the tone to every point of @p eng.
 * @param[in,out] eng [AnalysisEngine&] Engine to sample.
 * @param[in,out] src [ToneSource&] Source whose time is advanced.
 */
void feed( AnalysisEngine& eng, ToneSource& src ) {
    for ( int k = 0; k < kN; ++k ) {
        src.t = k * kDt;
        eng.samplePoints( src.t );
    }
}

/**
 * @brief A point spec that records the real part of the tone with the engine's spectrum enabled.
 * @return [PointTrackSpec] The spec.
 */
PointTrackSpec toneSpec() {
    PointTrackSpec s;
    s.matrix      = "psi";
    s.tag         = "tone";
    s.comp        = "re";
    s.hist_window = 128;
    return s;
}

/**
 * @brief The engine's spectrum and peaks are those of the tone, and the tracker follows the peak.
 */
void testSpectrumAndPeaks() {
    ToneSource src;
    AnalysisEngine eng;
    eng.configure( { toneSpec() }, {}, {}, &src );
    feed( eng, src );

    PointAnalysisView v;
    CHECK( eng.pointAnalysis( 0, v ), "point 0 exposes its analysis" );
    CHECK( !v.spectrum->empty(), "spectrum computed on sampling" );
    const auto peaks = detectPeaks( *v.spectrum, *v.cfg );
    CHECK( !peaks.empty(), "peak detected" );
    CHECK( !peaks.empty() && std::fabs( peaks[0].freq - (float)kFreq ) < 2.f * v.spectrum->df(),
           "strongest peak sits at the tone frequency" );
    CHECK( v.tracker->tracks.size() >= 1, "auto-tracking opened a track" );
    CHECK( !v.tracker->tracks.empty() &&
               std::fabs( v.tracker->tracks[0].last_freq - peaks[0].freq ) <= trackTolerance( *v.cfg, *v.spectrum ),
           "the tracker follows the detected peak" );
    CHECK( v.tracker->scatter.t.size() > 0, "scatter dump filled" );

    const CursorReadout cur = cursorReadout( *v.spectrum, (float)kFreq );
    CHECK( cur.valid && cur.mag > 0.f, "cursor readout at the tone" );
    const BandStats band = bandStats( *v.spectrum, (float)kFreq - 0.2f, (float)kFreq + 0.2f );
    CHECK( band.frac > 0.5, "most of the power lies in the band around the tone" );
}

/**
 * @brief Settings changed through the engine take effect at once and a GUI-created point equals a CLI one.
 */
void testSettingsAndParity() {
    ToneSource src;
    AnalysisEngine eng;
    PointTrackSpec cli = toneSpec();
    eng.configure( { cli }, {}, {}, &src );

    PointTrackSpec gui = toneSpec();
    gui.enable_fft = false;
    const int gui_idx = eng.addPoint( gui );
    feed( eng, src );

    PointAnalysisView v;
    CHECK( eng.pointAnalysis( gui_idx, v ) && v.spectrum->empty(), "a point with the spectrum disabled computes none" );

    SpectralConfig cfg = *v.cfg;
    eng.setPointSpectral( gui_idx, true, SER_RE, cfg );
    PointAnalysisView g, c;
    eng.pointAnalysis( gui_idx, g );
    eng.pointAnalysis( 0, c );
    CHECK( !g.spectrum->empty(), "enabling the spectrum recomputes it immediately" );
    CHECK( g.spectrum->freq == c.spectrum->freq && g.spectrum->bins == c.spectrum->bins,
           "GUI-enabled and CLI points have identical spectra" );
    CHECK( detectPeaks( *g.spectrum, *g.cfg ).size() == detectPeaks( *c.spectrum, *c.cfg ).size(),
           "GUI-enabled and CLI points detect the same peaks" );

    const std::uint64_t before = eng.pointVersion( gui_idx );
    cfg.fft_window = 64;
    eng.setPointSpectral( gui_idx, true, SER_RE, cfg );
    eng.pointAnalysis( gui_idx, g );
    CHECK( eng.pointVersion( gui_idx ) > before, "a settings change bumps the version" );
    CHECK( g.spectrum->win_n == 64, "the FFT window setting is honoured" );
    const std::uint64_t after = eng.pointVersion( gui_idx );
    eng.setPointSpectral( gui_idx, true, SER_RE, cfg );
    CHECK( eng.pointVersion( gui_idx ) == after, "pushing identical settings is a no-op" );

    cfg.apply_smoothing = true;
    cfg.window_fn_type  = WindowFnHann;
    eng.setPointSpectral( gui_idx, true, SER_Z, cfg );
    eng.pointAnalysis( gui_idx, g );
    CHECK( g.spectrum->is_complex && g.spectrum->mask_seen == SER_Z, "the component mask selects the transform" );

    eng.resetPointPeaks( gui_idx );
    eng.pointAnalysis( gui_idx, g );
    CHECK( g.tracker->tracks.empty() && g.tracker->scatter.t.empty(), "reset drops tracks and scatter" );
    const auto peaks = detectPeaks( *g.spectrum, *g.cfg );
    CHECK( !peaks.empty() && eng.addPointPeak( gui_idx, peaks[0] ), "a peak can be followed by hand" );
    eng.pointAnalysis( gui_idx, g );
    CHECK( g.tracker->follows( peaks[0].freq, trackTolerance( *g.cfg, *g.spectrum ) ), "the new track follows the peak" );
    CHECK( eng.removePointPeak( gui_idx, peaks[0].freq ), "the track can be removed again" );

    eng.clearPointHistory( gui_idx );
    eng.pointAnalysis( gui_idx, g );
    CHECK( g.series->times.empty() && g.spectrum->empty(), "clearing the history empties series and spectrum" );
}

/**
 * @brief Track summaries and the growth fit reproduce an exponential envelope.
 */
void testTrackSummary() {
    PointPeakTrack tr;
    tr.id = 1;
    for ( int k = 0; k < 20; ++k ) {
        const float t = 0.5f * (float)k;
        tr.t.push_back( t );
        tr.freq.push_back( 1.f + 0.01f * t );
        tr.amp.push_back( 0.1f * std::exp( 0.3f * t ) );
        tr.fwhm.push_back( 0.02f );
        tr.q.push_back( 50.f );
        tr.rel_power.push_back( 0.4f );
    }
    const TrackSummary sum = summarizeTrack( tr, 0.5f );
    CHECK( std::fabs( sum.chirp - 0.01f ) < 1e-4f, "chirp is the slope of the frequency" );
    CHECK( std::fabs( sum.growth - 0.3f ) < 1e-3f, "growth rate of the amplitude" );
    CHECK( std::fabs( sum.mean_fwhm - 0.02f ) < 1e-6f, "mean linewidth" );
    CHECK( !std::isnan( sum.onset ), "onset found" );

    const GrowthFit fit = growthFit( tr );
    CHECK( fit.valid && std::fabs( fit.a0 - 0.1f ) < 1e-6f, "growth fit starts at the first amplitude" );
    const std::vector<float> y = fit.curve( { 0.f, 1.f } );
    CHECK( y.size() == 2 && std::fabs( y[1] - 0.1f * std::exp( fit.gamma ) ) < 1e-5f, "growth curve evaluates a0*exp(gamma*dt)" );

    PointPeakTrack other = tr;
    for ( auto& f : other.freq ) f += 0.25f;
    std::vector<float> t, df;
    trackSpacing( tr, other, t, df );
    CHECK( t.size() == 20 && std::fabs( df[3] - 0.25f ) < 1e-6f, "spacing of two parallel tracks" );
}

/**
 * @brief Every point file has the documented header and a GUI export equals the CLI one.
 */
void testWriters() {
    ToneSource src;
    AnalysisEngine eng;
    PointTrackSpec cli = toneSpec();
    eng.configure( { cli }, {}, {}, &src );
    PointTrackSpec gui = toneSpec();
    gui.tag = "tone_gui";
    gui.enable_fft = false;
    const int gui_idx = eng.addPoint( gui );
    PointTrackSpec twin = toneSpec();
    twin.tag = "tone_twin";
    const int twin_idx = eng.addPoint( twin );
    feed( eng, src );
    PointAnalysisView c;
    eng.pointAnalysis( 0, c );
    eng.setPointSpectral( gui_idx, true, SER_RE, *c.cfg );

    const std::string dir = scratch( "writers" );
    struct Expect { PointFile kind; const char* suffix; const char* header; };
    const Expect expect[] = {
        { PointFile::Series,       "_series.csv",   "time_ps,abs,re,im,arg" },
        { PointFile::Spectrum,     "_spectrum.csv", "freq_1ps,mag,phase" },
        { PointFile::Peaks,        "_peaks.csv",    "track,t,freq_1ps,amplitude,fwhm_1ps,q,rel_power" },
        { PointFile::Scatter,      "_scatter.csv",  "t,freq_1ps,amplitude,fwhm_1ps,q,rel_power" },
        { PointFile::Tracks,       "_tracks.csv",   "track,samples,dropped,chirp_1ps2,growth_1ps,onset_ps,mean_fwhm_1ps,rel_power" },
        { PointFile::DriftSpectra, "_peakfft.csv",  "track,freq_1ps,mag" },
    };
    for ( const Expect& e : expect ) {
        const std::string path = eng.writePointFile( 0, e.kind, dir );
        CHECK( !path.empty(), e.suffix );
        if ( path.empty() ) continue;
        CHECK( path.find( e.suffix ) != std::string::npos, "file name carries the kind suffix" );
        CHECK( firstLine( slurp( path ) ) == e.header, e.header );
    }

    const std::string a = eng.writePointFile( 0, PointFile::Spectrum, scratch( "w_cli" ) );
    const std::string b = eng.writePointFile( gui_idx, PointFile::Spectrum, scratch( "w_gui" ) );
    CHECK( !a.empty() && slurp( a ) == slurp( b ), "GUI and CLI spectrum files are byte-identical" );
    const std::string pa = eng.writePointFile( 0, PointFile::Peaks, scratch( "w_cli2" ) );
    const std::string pb = eng.writePointFile( twin_idx, PointFile::Peaks, scratch( "w_gui2" ) );
    CHECK( !pa.empty() && slurp( pa ) == slurp( pb ), "a runtime-added point and a CLI point write byte-identical peak files" );

    const std::string out = scratch( "finish" );
    CHECK( eng.finish( out ) >= 6, "finish() writes the six point files of the CLI point" );
}

/**
 * @brief Window, band and spacing settings reach the engine, and the band, spacing, argmax and kymograph files are written.
 */
void testSpectralKeywordsAndCutFiles() {
    TwoToneSource src;
    AnalysisEngine eng;
    PointTrackSpec p = toneSpec();
    p.tag             = "two";
    p.apply_smoothing = true;
    p.window_fn       = WindowFnHann;
    p.band            = true;
    p.band_lo         = 0.5;
    p.band_hi         = 1.1;
    p.spacing         = true;
    CutTrackSpec c;
    c.matrix       = "psi";
    c.tag          = "cut";
    c.slice_axis   = 1;
    c.hist_window  = 16;
    c.track_argmax = true;
    eng.configure( { p }, { c }, {}, &src );
    for ( int k = 0; k < kN; ++k ) {
        src.t = k * kDt;
        eng.samplePoints( src.t );
        if ( k < 10 ) eng.sampleCuts( src.t );
    }
    PointAnalysisView v;
    eng.pointAnalysis( 0, v );
    CHECK( v.cfg->apply_smoothing && v.cfg->window_fn_type == WindowFnHann, "the win keyword reaches the spectral config" );
    CHECK( v.tracker->tracks.size() >= 2, "two tones open two tracks" );

    const std::string dir = scratch( "keywords" );
    const std::string band = eng.writePointFile( 0, PointFile::Band, dir );
    CHECK( !band.empty() && firstLine( slurp( band ) ) == "time_ps,band_power,total_power,fraction,centroid_1ps,mag_mid,phase_mid",
           "_band.csv header" );
    const std::string spacing = eng.writePointFile( 0, PointFile::Spacing, dir );
    CHECK( !spacing.empty() && firstLine( slurp( spacing ) ) == "track_a,track_b,t,spacing_1ps", "_spacing.csv header" );

    const std::string out = scratch( "keywords_finish" );
    eng.finish( out );
    const std::string kymo = slurp( out + "/analysis/psi_cut_kymograph.csv" );
    CHECK( firstLine( kymo ) == "time_ps,-4,-2.85714,-1.71429,-0.571429,0.571429,1.71429,2.85714,4",
           "kymograph header lists the grid-point coordinates in um" );
    const std::string argmax = slurp( out + "/analysis/psi_cut_argmax.csv" );
    CHECK( firstLine( argmax ) == "time_ps,position_um", "_argmax.csv header" );
    CHECK( argmax.find( ",2.85714" ) != std::string::npos, "argmax lands on the physical position of node 6" );

    std::vector<PointTrackSpec> pts;
    std::vector<CutTrackSpec> cuts;
    std::vector<MatrixStatsSpec> stats;
    std::vector<TopologyTrackSpec> topo;
    std::vector<ModeTrackSpec> modes;
    eng.addStats( MatrixStatsSpec{} );
    TopologyTrackSpec ts;
    ts.matrix = "psi";
    eng.addTopology( ts );
    eng.exportSpecs( pts, cuts, stats, topo, modes );
    CHECK( pts.size() == 1 && cuts.size() == 1 && topo.size() == 1, "GUI-added topology is exported with the run" );
    CHECK( stats.empty(), "the transient stats preview is not exported" );

    PointTrackSpec renamed = toneSpec();
    renamed.tag        = "ren";
    renamed.out_suffix = "pp";
    const int ren_idx = eng.addPoint( renamed );
    src.t = 100.0;
    eng.samplePoints( src.t );
    const std::string sfx = eng.writePointFile( ren_idx, PointFile::Series, scratch( "suffix" ) );
    CHECK( !sfx.empty() && sfx.find( "psi_ren_pp_series.csv" ) != std::string::npos, "out <suffix> is part of the file name" );
    CHECK( eng.removePoint( ren_idx ) && !eng.removePoint( 99 ) && eng.pointCount() == 1, "removePoint drops one point" );
    CHECK( eng.removeCut( 0 ) && eng.cutCount() == 0, "removeCut drops the cut" );
    CHECK( pts[0].band && pts[0].spacing && pts[0].window_fn == WindowFnHann, "exported point spec keeps the spectral keywords" );
}

/**
 * @brief runCompare writes the metrics row and the delta matrix of two matrix files.
 */
void testRunCompare() {
    const std::string dir = scratch( "compare" );
    Output::MatrixData a, b;
    a.complex = b.complex = true;
    a.rows = b.rows = 2;
    a.cols = b.cols = 2;
    a.cdata = { { 1.0, 0.0 }, { 0.0, 1.0 }, { 2.0, 0.0 }, { 0.0, 0.0 } };
    b.cdata = { { 1.0, 0.0 }, { 0.0, 1.0 }, { 0.0, 0.0 }, { 0.0, 0.0 } };
    std::string err;
    CHECK( Output::writeMatrixFile( dir + "/a.txt", Output::MatrixFormat::Txt, a, -1, "", err ), "write A" );
    CHECK( Output::writeMatrixFile( dir + "/b.txt", Output::MatrixFormat::Txt, b, -1, "", err ), "write B" );

    CompareRequest req;
    req.a       = dir + "/a.txt";
    req.b       = dir + "/b.txt";
    req.name    = "ab";
    req.out_dir = dir;
    CompareResult res;
    CHECK( runCompare( req, res ), "compare succeeds" );
    CHECK( std::fabs( res.metrics.l2_diff - 2.0 ) < 1e-12 && std::fabs( res.metrics.max_abs_dev - 2.0 ) < 1e-12,
           "l2_diff and max deviation of the differing cell" );
    CHECK( firstLine( slurp( dir + "/compare_ab.csv" ) ) ==
               "a,b,delta,normalized,l2_diff,l2_norm_a,l2_norm_b,rel_l2_diff,max_abs_dev,overlap",
           "compare CSV header" );
    Output::MatrixData d;
    CHECK( Output::readMatrixFile( res.delta_path, d, err ) && d.complex && d.cdata.size() == 4 &&
               std::fabs( Math::real( d.cdata[2] ) - 2.0 ) < 1e-12,
           "delta matrix holds A - B" );

    b.cols = 3;
    b.cdata.assign( 6, Type::complex( 1.0, 0.0 ) );
    Output::writeMatrixFile( dir + "/c.txt", Output::MatrixFormat::Txt, b, -1, "", err );
    req.b = dir + "/c.txt";
    CHECK( !runCompare( req, res ) && res.error.find( "grid mismatch" ) != std::string::npos, "a grid mismatch is rejected" );
}

/**
 * @brief The snapshot matrix writer keeps geometry and full precision through a file round trip.
 */
void testSnapshotRoundTrip() {
    Output::MatrixData m;
    m.complex = true;
    m.rows    = 2;
    m.cols    = 3;
    m.cdata   = { { 1.0000000000000002, 0.1 }, { -2.5, 1.0 / 3.0 }, { 0.3, -3.25 },
                  { 1e-300, 7.0 }, { 123456.789012345678, -0.5 }, { 0.0, 0.0 } };
    const std::string path = scratch( "snapshot" ) + "/snap_test.txt";
    std::string error;
    const std::string geometry = "LX 12.5 LY 7.25 DX 0.125 DY 0.0625 TIME 3.141592653589793";
    CHECK( Output::writeMatrixFile( path, Output::MatrixFormat::Txt, m, -1, geometry, error ), "snapshot written" );

    Output::MatrixProbe probe;
    CHECK( Output::probeMatrixFile( path, probe, error ), "snapshot probed" );
    CHECK( probe.cols == 3 && probe.rows == 2, "probe reports the shape" );
    CHECK( probe.has_geometry && probe.Lx == 12.5 && probe.Ly == 7.25 && probe.dx == 0.125 &&
               probe.dy == 0.0625 && probe.t == 3.141592653589793,
           "probe restores LX, LY, DX, DY and TIME" );

    Output::MatrixData back;
    CHECK( Output::readMatrixFile( path, back, error ) && back.complex && back.elements() == 6, "snapshot read back" );
    bool exact = back.cdata.size() == m.cdata.size();
    for ( std::size_t i = 0; exact && i < m.cdata.size(); ++i ) exact = back.cdata[i] == m.cdata[i];
    CHECK( exact, "values survive at full precision" );
}

/**
 * @brief The delta field is computed on the given fields and optionally normalised by the common maximum.
 */
void testDeltaNormalize() {
    Type::host_vector<Type::complex> a( 4 ), b( 4 ), out;
    for ( int i = 0; i < 4; ++i ) {
        a[(std::size_t)i] = Type::complex( 2.0 * ( i + 1 ), 0.0 );
        b[(std::size_t)i] = Type::complex( 1.0 * ( i + 1 ), 0.0 );
    }
    buildDeltaField( DeltaKind::Complex, a, b, out );
    CHECK( out[3] == Type::complex( 4.0, 0.0 ), "plain complex delta" );
    buildDeltaField( DeltaKind::Complex, a, b, out, true );
    CHECK( std::fabs( Math::real( out[3] ) - 0.5 ) < 1e-12 && std::fabs( Math::real( out[0] ) - 0.125 ) < 1e-12,
           "normalised delta divides by the largest amplitude of either field" );
}

/**
 * @brief Evaluates an expression over a single-matrix grid and returns the field.
 * @param[in] text [const std::string&] Expression over the matrix `psi`.
 * @param[in] slice [const MatrixSlice&] The `psi` snapshot.
 * @param[in] L [double] Physical extent along both axes.
 * @param[in] periodic [bool] Whether derivatives wrap along both axes.
 * @param[out] field [std::vector<double>&] Receives the field.
 * @return [bool] True when the expression parsed and evaluated.
 */
bool fieldOf( const std::string& text, const MatrixSlice& slice, double L, bool periodic, std::vector<double>& field ) {
    ObservableExpr expr;
    std::string    err;
    if ( !ObservableExpr::parse( text, expr, err ) ) return false;
    int nc = 0, nr = 0;
    return evaluateField( expr, { { "psi", slice } }, {}, L, L, periodic, periodic, field, nc, nr );
}

/**
 * @brief `arg`, `atan2` and the spatial derivatives against analytic fields, plus parse-time arity checks.
 */
void testExpressionFunctions() {
    const int    N  = 65;
    const double L  = 10.0;
    const double dx = L / ( N - 1 );
    auto xc = [&]( int j ) { return -L / 2.0 + j * dx; };

    std::vector<std::complex<double>> wave( (std::size_t)N * N );
    std::vector<double>               gauss( (std::size_t)N * N ), ramp( (std::size_t)N * N );
    const double kx = 1.3, ky = -0.7, sigma = 1.5;
    for ( int r = 0; r < N; ++r )
        for ( int c = 0; c < N; ++c ) {
            const std::size_t i = (std::size_t)r * N + c;
            wave[i]  = std::polar( 1.0, kx * xc( c ) + ky * xc( r ) );
            gauss[i] = std::exp( -( xc( c ) * xc( c ) + xc( r ) * xc( r ) ) / ( 2.0 * sigma * sigma ) );
            ramp[i]  = xc( c );
        }
    MatrixSlice wslice;
    wslice.cdata = wave.data();
    wslice.is_complex = true;
    wslice.n = wave.size();
    wslice.n_c = wslice.n_r = N;
    MatrixSlice gslice;
    gslice.rdata = gauss.data();
    gslice.n = gauss.size();
    gslice.n_c = gslice.n_r = N;
    MatrixSlice rslice = gslice;
    rslice.rdata = ramp.data();

    std::vector<double> f;
    const std::size_t   mid = (std::size_t)( N / 2 ) * N + N / 2;

    CHECK( fieldOf( "arg(in(psi))", wslice, L, false, f ), "arg evaluates" );
    double worst = 0.0;
    for ( std::size_t i = 0; i < f.size(); ++i ) worst = std::max( worst, std::fabs( f[i] - std::arg( wave[i] ) ) );
    CHECK( worst < 1e-12, "arg returns the phase of a plane wave" );

    CHECK( fieldOf( "imag(ddx(in(psi)) / in(psi))", wslice, L, false, f ), "ddx of a plane wave evaluates" );
    CHECK( std::fabs( f[mid] - std::sin( kx * dx ) / dx ) < 1e-12, "ddx is the central difference sin(k dx)/dx" );
    CHECK( std::fabs( f[mid] - kx ) < 0.02 * kx, "ddx recovers the wave number kx" );
    CHECK( fieldOf( "imag(ddy(in(psi)) / in(psi))", wslice, L, false, f ) && std::fabs( f[mid] - ky ) < 0.02 * std::fabs( ky ),
           "ddy recovers the wave number ky" );

    CHECK( fieldOf( "real(lap(in(psi)) / in(psi))", wslice, L, false, f ) &&
               std::fabs( f[mid] + ( kx * kx + ky * ky ) ) < 0.02 * ( kx * kx + ky * ky ),
           "lap of a plane wave is -|k|^2" );

    CHECK( fieldOf( "lap(in(psi))", gslice, L, false, f ), "lap of a Gaussian evaluates" );
    CHECK( std::fabs( f[mid] + 2.0 / ( sigma * sigma ) ) < 0.01 * 2.0 / ( sigma * sigma ), "Gaussian Laplacian at the centre is -2/sigma^2" );
    double lap_err = 0.0;
    for ( int r = 1; r < N - 1; ++r )
        for ( int c = 1; c < N - 1; ++c ) {
            const double x = xc( c ), y = xc( r );
            const double exact = gauss[(std::size_t)r * N + c] * ( ( x * x + y * y ) / std::pow( sigma, 4 ) - 2.0 / ( sigma * sigma ) );
            lap_err = std::max( lap_err, std::fabs( f[(std::size_t)r * N + c] - exact ) );
        }
    CHECK( lap_err < 5e-3, "Gaussian Laplacian matches the analytic field over the interior" );
    CHECK( fieldOf( "lap(ddx(in(psi)))", gslice, L, false, f ), "derivatives nest" );

    CHECK( fieldOf( "ddx(in(psi))", rslice, L, false, f ), "ddx of a ramp evaluates" );
    CHECK( std::fabs( f[(std::size_t)5 * N] - 1.0 ) < 1e-12 && std::fabs( f[(std::size_t)5 * N + N - 1] - 1.0 ) < 1e-12 &&
               std::fabs( f[mid] - 1.0 ) < 1e-12,
           "clamped edges use one-sided differences, exact for a ramp" );
    CHECK( fieldOf( "ddx(in(psi))", rslice, L, true, f ) &&
               std::fabs( f[(std::size_t)5 * N] - ( ramp[(std::size_t)5 * N + 1] - ramp[(std::size_t)5 * N + N - 1] ) / ( 2.0 * dx ) ) < 1e-12,
           "periodic edges wrap to the opposite cell" );
    CHECK( fieldOf( "coord_x", rslice, L, false, f ) && f[0] == -L / 2.0 && std::fabs( f[N - 1] - L / 2.0 ) < 1e-12 &&
               std::fabs( f[40] - xc( 40 ) ) < 1e-12,
           "coord_x runs over the grid points -L/2 .. L/2 (spacing L/(N-1))" );
    CHECK( fieldOf( "coord_y", rslice, L, false, f ) && f[0] == -L / 2.0 && std::fabs( f[(std::size_t)( N - 1 ) * N] - L / 2.0 ) < 1e-12,
           "coord_y runs over the grid points" );
    CHECK( fieldOf( "ddx(coord_x * coord_x)", rslice, L, false, f ) &&
               std::fabs( f[(std::size_t)10 * N + 40] - 2.0 * xc( 40 ) ) < 1e-9,
           "neighbours see shifted coordinates" );

    const double pi = std::numbers::pi;
    struct Quadrant { const char* text; double expect; };
    const Quadrant quads[] = { { "atan2(1, 1)", pi / 4 }, { "atan2(1, -1)", 3 * pi / 4 }, { "atan2(-1, -1)", -3 * pi / 4 },
                               { "atan2(-1, 1)", -pi / 4 }, { "atan2(0, -1)", pi }, { "atan2(1, 0)", pi / 2 } };
    for ( const Quadrant& q : quads )
        CHECK( fieldOf( q.text, gslice, L, false, f ) && std::fabs( f[mid] - q.expect ) < 1e-12, q.text );

    ObservableExpr bad;
    std::string    err;
    CHECK( !ObservableExpr::parse( "ddx(1, 2)", bad, err ), "a derivative takes one argument" );
    CHECK( !ObservableExpr::parse( "atan2(1)", bad, err ), "atan2 takes two arguments" );
    CHECK( !ObservableExpr::parse( "arg()", bad, err ), "arg takes one argument" );
}

/**
 * @brief The `field` reduction keeps the grid, and `none` is an alias.
 */
void testFieldReduction() {
    std::vector<double> data( 12 );
    for ( std::size_t i = 0; i < data.size(); ++i ) data[i] = (double)i;
    MatrixSlice s;
    s.rdata = data.data();
    s.n     = data.size();
    s.n_c   = 4;
    s.n_r   = 3;

    ObservableExpr expr;
    std::string    err;
    CHECK( ObservableExpr::parse( "2 * in(psi)", expr, err ), "field expression parses" );
    std::vector<double> out;
    int                 nc = 0, nr = 0;
    CHECK( evaluateField( expr, { { "psi", s } }, {}, 0.0, 0.0, false, false, out, nc, nr ), "field evaluates" );
    CHECK( nc == 4 && nr == 3 && out.size() == 12, "field keeps the grid shape" );
    CHECK( out[(std::size_t)2 * 4 + 1] == 18.0, "field is row-major and pointwise" );
    CHECK( !evaluateField( expr, {}, {}, 0.0, 0.0, false, false, out, nc, nr ), "no slice yields no field" );

    CHECK( isFieldReducer( "field" ) && isFieldReducer( "none" ) && !isFieldReducer( "sum" ), "field reducer names" );
    CHECK( reduceExpression( expr, { { "psi", s } }, {}, "sum", 0.0, 0.0 ) == 132.0, "scalar reducers are unchanged" );
}

}

/**
 * @brief Pins the single grid-point coordinate convention: the first node sits at -L/2, the last at +L/2.
 */
void testGridCoordinates() {
    std::printf( "-- unit: grid-point coordinates --\n" );
    const GridAxis a = GridAxis::of( 100.0, 101 );
    CHECK( a.at( 0 ) == -50.0 && std::fabs( a.at( 100 ) - 50.0 ) < 1e-12 && std::fabs( a.step - 1.0 ) < 1e-12,
           "nodes span -L/2 .. +L/2 with spacing L/(N-1)" );
    const GridAxis unknown = GridAxis::of( 0.0, 11 );
    CHECK( unknown.at( 0 ) == -5.5 && std::fabs( unknown.at( 10 ) - 5.5 ) < 1e-12 && std::fabs( unknown.step - 1.1 ) < 1e-12,
           "an unknown extent falls back to L = N (nodes span -N/2 .. +N/2)" );
    CHECK( GridAxis::of( 10.0, 1 ).step == 1.0, "a single node gets unit spacing" );

    const int          n = 11;
    std::vector<float> flat( (std::size_t)n, 0.0f );
    std::deque<float>  times{ 0.0f };
    ArgmaxTrack        track;
    flat[0] = 1.0f;
    argmaxTrack( flat, 1, n, times, 0, 20.0, track );
    CHECK( track.x.size() == 1 && track.x[0] == -10.0f, "a peak in the first cut column is at -L/2" );
    flat[0] = 0.0f;
    flat[(std::size_t)n - 1] = 1.0f;
    argmaxTrack( flat, 1, n, times, 0, 20.0, track );
    CHECK( track.x.size() == 1 && track.x[0] == 10.0f, "a peak in the last cut column is at +L/2" );
    flat[(std::size_t)n - 1] = 0.0f;
    flat[3] = 1.0f;
    argmaxTrack( flat, 1, n, times, 0, 20.0, track );
    CHECK( track.x.size() == 1 && std::fabs( track.x[0] - ( -10.0f + 3 * 2.0f ) ) < 1e-5f, "interior columns sit at -L/2 + i L/(N-1)" );

    std::vector<double> ramp( (std::size_t)n * n, 0.0 );
    MatrixSlice         slice;
    slice.rdata = ramp.data();
    slice.n     = ramp.size();
    slice.n_c   = n;
    slice.n_r   = n;
    std::vector<double> f;
    CHECK( fieldOf( "coord_x", slice, 0.0, false, f ) && f[0] == -5.5 && std::fabs( f[n - 1] - 5.5 ) < 1e-12,
           "an unknown extent (L = 0) keeps coord_x on the same node axis" );
}

/**
 * @brief Runs every analysis case and returns non-zero on any failed check.
 * @return [int] 0 when every check passed, 1 otherwise.
 */
int main() {
    testExpressionFunctions();
    testGridCoordinates();
    testFieldReduction();
    testSpectrumAndPeaks();
    testSettingsAndParity();
    testTrackSummary();
    testWriters();
    testSpectralKeywordsAndCutFiles();
    testRunCompare();
    testSnapshotRoundTrip();
    testDeltaNormalize();

    std::printf( "\n%d checks, %d failures\n", g_checks, g_failures );
    if ( g_failures == 0 ) std::printf( "ALL ANALYSIS CHECKS PASSED\n" );
    return g_failures == 0 ? 0 : 1;
}
