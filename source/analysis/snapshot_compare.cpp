#include "analysis/snapshot_compare.hpp"

#include <algorithm>
#include <cmath>
#include <complex>

namespace PHOENIX::Analysis {

namespace {

// |z|² is the squared modulus (Math::abs2); the plain modulus is its sqrt.
inline double modulus( const Type::complex& z ) {
    return std::sqrt( Math::abs2( z ) );
}

} // namespace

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
    double sum_dot       = 0.0; // Re(⟨A|B⟩) buffer; imag tracked separately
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
        const double dot2 = sum_dot * sum_dot + sum_dot_im * sum_dot_im; // |⟨A|B⟩|²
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

            // Central-difference gradient components (periodic wrap).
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
                      Type::host_vector<Type::complex>& out ) {
    out.assign( a.size(), Type::complex( 0.0, 0.0 ) );
    if ( a.size() != b.size() ) return;

    for ( size_t i = 0; i < a.size(); ++i ) {
        const Type::complex   za = a[i], zb = b[i];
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
                    // exp(i(φA − φB)) = (A/|A|)·conj(B/|B|): real^2+imag^2 == 1,
                    // and arg() of it is exactly the wrapped phase difference —
                    // so the difference panel colorizes with DisplayMode::Phase.
                    out[i] = Type::complex( ( za / ma ) ) * std::conj( zb / mb );
                break;
        }
    }
}

} // namespace PHOENIX::Analysis
