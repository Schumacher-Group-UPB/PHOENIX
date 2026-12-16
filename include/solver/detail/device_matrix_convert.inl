/**
 * @file device_matrix_convert.inl
 * @brief Element-type conversion between the host mirror and the device element layout of DeviceMatrix.
 *
 * Out-of-class definitions of DeviceMatrix members; the declarations and their
 * documentation are in `solver/device_matrix.hpp`, which includes this file.
 */

namespace PHOENIX {

template <typename T>
void DeviceMatrix<T>::convertHostToDevice( const T* src, void* dst, size_t n ) const {
    if constexpr ( std::is_same_v<T, Type::complex> ) {
        switch ( device_elem_ ) {
            case DSL::VectorType::Complex64: {
                if constexpr ( sizeof( Type::complex ) == sizeof( std::complex<double> ) ) {
                    std::memcpy( dst, src, n * sizeof( Type::complex ) );
                } else {
                    auto* out = static_cast<std::complex<double>*>( dst );
                    for ( size_t i = 0; i < n; i++ )
                        out[i] = std::complex<double>( static_cast<double>( src[i].real() ), static_cast<double>( src[i].imag() ) );
                }
                break;
            }
            case DSL::VectorType::Complex32: {
                if constexpr ( sizeof( Type::complex ) == sizeof( std::complex<float> ) ) {
                    std::memcpy( dst, src, n * sizeof( Type::complex ) );
                } else {
                    auto* out = static_cast<std::complex<float>*>( dst );
                    for ( size_t i = 0; i < n; i++ )
                        out[i] = std::complex<float>( static_cast<float>( src[i].real() ), static_cast<float>( src[i].imag() ) );
                }
                break;
            }
            default:
                throw std::invalid_argument( "DeviceMatrix::convertHostToDevice: complex host matrix requires Complex32 or Complex64 device type" );
        }
    } else {
        switch ( device_elem_ ) {
            case DSL::VectorType::Float64: {
                if constexpr ( sizeof( Type::real ) == sizeof( double ) ) {
                    std::memcpy( dst, src, n * sizeof( Type::real ) );
                } else {
                    auto* out = static_cast<double*>( dst );
                    for ( size_t i = 0; i < n; i++ ) out[i] = static_cast<double>( src[i] );
                }
                break;
            }
            case DSL::VectorType::Float32: {
                if constexpr ( sizeof( Type::real ) == sizeof( float ) ) {
                    std::memcpy( dst, src, n * sizeof( Type::real ) );
                } else {
                    auto* out = static_cast<float*>( dst );
                    for ( size_t i = 0; i < n; i++ ) out[i] = static_cast<float>( src[i] );
                }
                break;
            }
            case DSL::VectorType::Float16: {
                auto* out = static_cast<half_t*>( dst );
                for ( size_t i = 0; i < n; i++ ) out[i] = halfFromFloat( static_cast<float>( src[i] ) );
                break;
            }
            default:
                throw std::invalid_argument( "DeviceMatrix::convertHostToDevice: real host matrix requires Float16, Float32 or Float64 device type" );
        }
    }
}

template <typename T>
void DeviceMatrix<T>::convertDeviceToHost( const void* src, T* dst, size_t n ) const {
    if constexpr ( std::is_same_v<T, Type::complex> ) {
        switch ( device_elem_ ) {
            case DSL::VectorType::Complex64: {
                if constexpr ( sizeof( Type::complex ) == sizeof( std::complex<double> ) ) {
                    std::memcpy( dst, src, n * sizeof( Type::complex ) );
                } else {
                    const auto* in = static_cast<const std::complex<double>*>( src );
                    for ( size_t i = 0; i < n; i++ )
                        dst[i] = T( static_cast<Type::real>( in[i].real() ), static_cast<Type::real>( in[i].imag() ) );
                }
                break;
            }
            case DSL::VectorType::Complex32: {
                if constexpr ( sizeof( Type::complex ) == sizeof( std::complex<float> ) ) {
                    std::memcpy( dst, src, n * sizeof( Type::complex ) );
                } else {
                    const auto* in = static_cast<const std::complex<float>*>( src );
                    for ( size_t i = 0; i < n; i++ )
                        dst[i] = T( static_cast<Type::real>( in[i].real() ), static_cast<Type::real>( in[i].imag() ) );
                }
                break;
            }
            default:
                throw std::invalid_argument( "DeviceMatrix::convertDeviceToHost: complex host matrix requires Complex32 or Complex64 device type" );
        }
    } else {
        switch ( device_elem_ ) {
            case DSL::VectorType::Float64: {
                if constexpr ( sizeof( Type::real ) == sizeof( double ) ) {
                    std::memcpy( dst, src, n * sizeof( Type::real ) );
                } else {
                    const auto* in = static_cast<const double*>( src );
                    for ( size_t i = 0; i < n; i++ ) dst[i] = static_cast<Type::real>( in[i] );
                }
                break;
            }
            case DSL::VectorType::Float32: {
                if constexpr ( sizeof( Type::real ) == sizeof( float ) ) {
                    std::memcpy( dst, src, n * sizeof( Type::real ) );
                } else {
                    const auto* in = static_cast<const float*>( src );
                    for ( size_t i = 0; i < n; i++ ) dst[i] = static_cast<Type::real>( in[i] );
                }
                break;
            }
            case DSL::VectorType::Float16: {
                const auto* in = static_cast<const half_t*>( src );
                for ( size_t i = 0; i < n; i++ ) dst[i] = static_cast<Type::real>( halfToFloat( in[i] ) );
                break;
            }
            default:
                throw std::invalid_argument( "DeviceMatrix::convertDeviceToHost: real host matrix requires Float16, Float32 or Float64 device type" );
        }
    }
}

template <typename T>
Type::host_vector<T> DeviceMatrix<T>::getFullMatrix( bool sync, PHOENIX::Type::uint32 matrix ) {
    Type::host_vector<T> out;
    if ( not is_constructed )
        return out;
    out.resize( total_size_host );
    if ( sync ) {
        toFull( matrix );
    }
    TaggedDeviceBuffer& fb = fullGridBuffer();
    if ( byteCompatibleHostDevice() ) {
        fb.toHost( out.data(), total_size_host * sizeof( T ) );
    } else {
        Type::host_vector<unsigned char> staging( total_size_host * deviceElemSize() );
        fb.toHost( staging.data() );
        convertDeviceToHost( staging.data(), out.data(), total_size_host );
    }
    return out;
}

}
