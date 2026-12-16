/**
 * @file snapshot_compare.cpp
 * @brief Field metrics and delta images for comparing two snapshots.
 */

#include "analysis/snapshot_compare.hpp"

#include <cstdio>
#include <filesystem>
#include <string>

#include "analysis/csv.hpp"
#include "misc/matrix_io.hpp"

#include <algorithm>
#include <cmath>
#include <complex>

namespace PHOENIX::Analysis {

namespace {

/**
 * @brief Plain modulus of a complex sample, from its squared modulus.
 * @param[in] z [const Type::complex&] Complex sample.
 * @return [double] |z|.
 */
inline double modulus( const Type::complex& z ) {
    return std::sqrt( Math::abs2( z ) );
}

}

FieldComparison compareFields( const Type::host_vector<Type::complex>& a,
                               const Type::host_vector<Type::complex>& b,
                               std::size_t N_c, std::size_t N_r,
                               double dx, double dy, double hbar, double meff, double g_c ) {
    FieldComparison r;
    if ( a.size() != b.size() || a.size() != N_c * N_r ) return r;
    r.valid = true;
    if ( a.empty() ) return r;

    double sum_abs2_diff = 0.0;
    double sum_abs2_a    = 0.0;
    double sum_abs2_b    = 0.0;
    double sum_dot       = 0.0;
    double sum_dot_im    = 0.0;
    double max_dev       = 0.0;

    for ( size_t i = 0; i < a.size(); ++i ) {
        const Type::complex d  = a[i] - b[i];
        const double        ad2 = Math::abs2( d );
        sum_abs2_diff += ad2;
        if ( ad2 > max_dev ) max_dev = ad2;

        const double aa = Math::abs2( a[i] );
        const double bb = Math::abs2( b[i] );
        sum_abs2_a += aa;
        sum_abs2_b += bb;

        sum_dot    += Math::real( a[i] ) * Math::real( b[i] ) + Math::imag( a[i] ) * Math::imag( b[i] );
        sum_dot_im += Math::real( a[i] ) * Math::imag( b[i] ) - Math::imag( a[i] ) * Math::real( b[i] );
    }

    r.l2_diff     = std::sqrt( sum_abs2_diff );
    r.l2_norm_a   = std::sqrt( sum_abs2_a );
    r.l2_norm_b   = std::sqrt( sum_abs2_b );
    r.max_abs_dev = std::sqrt( max_dev );

    const double denom = sum_abs2_a * sum_abs2_b;
    if ( denom > 0.0 ) {
        const double dot2 = sum_dot * sum_dot + sum_dot_im * sum_dot_im;
        r.overlap = dot2 / denom;
    }

    if ( dx > 0.0 && dy > 0.0 ) {
        r.has_energy  = true;
        r.energy_diff = std::fabs( fieldEnergyApprox( a, N_c, N_r, dx, dy, hbar, meff, g_c ) -
                                   fieldEnergyApprox( b, N_c, N_r, dx, dy, hbar, meff, g_c ) );
    }
    return r;
}

double fieldEnergyApprox( const Type::host_vector<Type::complex>& wf,
                          std::size_t N_c, std::size_t N_r,
                          double dx, double dy, double hbar, double meff, double g_c ) {
    if ( wf.empty() || N_c == 0 || N_r == 0 || wf.size() != N_c * N_r ) return 0.0;
    if ( dx <= 0.0 || dy <= 0.0 ) return 0.0;

    const double hb   = ( hbar > 0.0 ) ? hbar : 1.0;
    const double m    = ( meff > 0.0 ) ? meff : 1.0;
    const double gc   = g_c;
    const double dV   = dx * dy;
    const double kin  = 0.5 * hb * hb / m;
    const double inv2x = 1.0 / ( 2.0 * dx );
    const double inv2y = 1.0 / ( 2.0 * dy );

    double kinetic = 0.0;
    double contact = 0.0;
    for ( size_t r = 0; r < N_r; ++r ) {
        const size_t rp = ( r + 1 ) % N_r;
        const size_t rm = ( r + N_r - 1 ) % N_r;
        for ( size_t c = 0; c < N_c; ++c ) {
            const size_t cp = ( c + 1 ) % N_c;
            const size_t cm = ( c + N_c - 1 ) % N_c;
            const size_t i  = r * N_c + c;

            const Type::complex dpsi_dx = ( wf[r * N_c + cp] - wf[r * N_c + cm] ) * inv2x;
            const Type::complex dpsi_dy = ( wf[rp * N_c + c] - wf[rm * N_c + c] ) * inv2y;
            kinetic += Math::abs2( dpsi_dx ) + Math::abs2( dpsi_dy );

            if ( gc != 0.0 ) {
                const double a2 = Math::abs2( wf[i] );
                contact += a2 * a2;
            }
        }
    }
    return kin * kinetic * dV + 0.5 * gc * contact * dV;
}

void buildDeltaField( DeltaKind kind,
                      const Type::host_vector<Type::complex>& a,
                      const Type::host_vector<Type::complex>& b,
                      Type::host_vector<Type::complex>& out,
                      bool normalize ) {
    out.assign( a.size(), Type::complex( 0.0, 0.0 ) );
    if ( a.size() != b.size() ) return;

    double scale = 1.0;
    if ( normalize ) {
        double max_pow = 0.0;
        for ( size_t i = 0; i < a.size(); ++i )
            max_pow = std::max( max_pow, std::max( Math::abs2( a[i] ), Math::abs2( b[i] ) ) );
        if ( max_pow > 0.0 ) scale = 1.0 / std::sqrt( max_pow );
    }

    for ( size_t i = 0; i < a.size(); ++i ) {
        const Type::complex   za = a[i] * (Type::real)scale, zb = b[i] * (Type::real)scale;
        const double          ma = modulus( za ), mb = modulus( zb );
        switch ( kind ) {
            case DeltaKind::Complex:
                out[i] = za - zb;
                break;
            case DeltaKind::AbsDelta:
                out[i] = Type::complex( ma - mb, 0.0 );
                break;
            case DeltaKind::Abs2Delta:
                out[i] = Type::complex( Math::abs2( za ) - Math::abs2( zb ), 0.0 );
                break;
            case DeltaKind::PhaseDelta:
                if ( ma > 0.0 && mb > 0.0 )
                    out[i] = Type::complex( ( za / ma ) ) * std::conj( zb / mb );
                break;
        }
    }
}

namespace {

/**
 * @brief Loads a matrix file as a complex field.
 * @param[in] path [const std::string&] Matrix file.
 * @param[out] m [PHOENIX::Output::MatrixData&] Receives the decoded matrix.
 * @param[out] field [Type::host_vector<Type::complex>&] Receives the complex payload (a real matrix is promoted).
 * @param[out] err [std::string&] Receives the failure reason.
 * @return [bool] true when the file holds a non-empty matrix.
 */
bool loadComplexField( const std::string& path, PHOENIX::Output::MatrixData& m,
                       Type::host_vector<Type::complex>& field, std::string& err ) {
    if ( !PHOENIX::Output::readMatrixFile( path, m, err ) ) return false;
    if ( m.empty() ) { err = "'" + path + "' holds no data"; return false; }
    field.resize( m.elements() );
    for ( std::size_t i = 0; i < m.elements(); ++i )
        field[i] = m.complex ? m.cdata[i] : Type::complex( m.rdata[i], 0.0 );
    return true;
}

/**
 * @brief File name without directory and extension.
 * @param[in] path [const std::string&] File path.
 * @return [std::string] The stem, sanitised for use in an output file name.
 */
std::string fileStem( const std::string& path ) {
    return sanitiseFileComponent( std::filesystem::path( path ).stem().string() );
}

/**
 * @brief Formats a number for the compare CSV.
 * @param[in] v [double] Value.
 * @return [std::string] `%.10g` text.
 */
std::string num( double v ) {
    char b[48];
    std::snprintf( b, sizeof( b ), "%.10g", v );
    return b;
}

}

bool runCompare( const CompareRequest& req, CompareResult& res ) {
    res = CompareResult{};
    PHOENIX::Output::MatrixData ma, mb;
    Type::host_vector<Type::complex> fa, fb;
    if ( !loadComplexField( req.a, ma, fa, res.error ) || !loadComplexField( req.b, mb, fb, res.error ) ) return false;
    if ( ma.rows != mb.rows || ma.cols != mb.cols ) {
        res.error = "grid mismatch: " + std::to_string( ma.cols ) + "x" + std::to_string( ma.rows ) + " vs " +
                    std::to_string( mb.cols ) + "x" + std::to_string( mb.rows );
        return false;
    }
    res.metrics = compareFields( fa, fb, ma.cols, ma.rows );

    const std::string name = req.name.empty() ? fileStem( req.a ) + "_vs_" + fileStem( req.b ) : sanitiseFileComponent( req.name );
    const double rel = res.metrics.l2_norm_b > 0.0 ? res.metrics.l2_diff / res.metrics.l2_norm_b : 0.0;
    static const char* kKind[] = { "diff", "abs", "phase", "abs2" };
    res.csv_path = req.out_dir + "/compare_" + name + ".csv";
    if ( !writeCsvFile( res.csv_path,
                        { "a", "b", "delta", "normalized", "l2_diff", "l2_norm_a", "l2_norm_b", "rel_l2_diff", "max_abs_dev", "overlap" },
                        { { req.a, req.b, kKind[(int)req.delta], req.normalize ? "1" : "0", num( res.metrics.l2_diff ),
                            num( res.metrics.l2_norm_a ), num( res.metrics.l2_norm_b ), num( rel ),
                            num( res.metrics.max_abs_dev ), num( res.metrics.overlap ) } } ) ) {
        res.error = "cannot write '" + res.csv_path + "'";
        return false;
    }

    Type::host_vector<Type::complex> delta;
    buildDeltaField( req.delta, fa, fb, delta, req.normalize );
    PHOENIX::Output::MatrixData out;
    out.complex = true;
    out.rows    = ma.rows;
    out.cols    = ma.cols;
    out.cdata.assign( delta.begin(), delta.end() );
    const PHOENIX::Output::MatrixFormat fmt = PHOENIX::Output::formatFromPath( req.a );
    res.delta_path = req.out_dir + "/compare_" + name + "_delta." + PHOENIX::Output::extensionFor( fmt );
    if ( !PHOENIX::Output::writeMatrixFile( res.delta_path, fmt, out, -1, "", res.error ) ) return false;
    return true;
}

}
