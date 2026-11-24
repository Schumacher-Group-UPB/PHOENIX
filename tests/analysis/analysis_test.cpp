/**
 * @file analysis_test.cpp
 * @brief Pins the analysis engine's point spectrum, peak tracker and writers that the GUI consumes, the shared matrix writer used for snapshots, and the delta-field normalisation.
 */

#include <cmath>
#include <complex>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>

#include "analysis/analysis_engine.hpp"
#include "analysis/snapshot_compare.hpp"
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
    CHECK( firstLine( kymo ) == "time_ps,-3.5,-2.5,-1.5,-0.5,0.5,1.5,2.5,3.5",
           "kymograph header lists the physical cell centres in um" );
    const std::string argmax = slurp( out + "/analysis/psi_cut_argmax.csv" );
    CHECK( firstLine( argmax ) == "time_ps,position_um", "_argmax.csv header" );
    CHECK( argmax.find( ",2.5" ) != std::string::npos, "argmax lands on the physical position of cell 6" );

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

}

/**
 * @brief Runs every analysis case and returns non-zero on any failed check.
 * @return [int] 0 when every check passed, 1 otherwise.
 */
int main() {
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
