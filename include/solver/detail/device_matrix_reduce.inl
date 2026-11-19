/**
 * @file device_matrix_reduce.inl
 * @brief Interior reductions (norm, extrema, mean, fused stats, sum) of DeviceMatrix.
 *
 * Out-of-class definitions of DeviceMatrix members; the declarations and their
 * documentation are in `solver/device_matrix.hpp`, which includes this file.
 */

namespace PHOENIX {

template <typename T>
Type::real DeviceMatrix<T>::norm( size_t matrix ) {
    if ( not is_constructed or num_matrices == 0 or !device_buffer_ )
        return Type::real( 0 );
    ensureDevice();
    const Type::uint32 offset = (Type::uint32)matrix * subgrid_size_with_halo + halo_size * subgrid_cols_with_halo + halo_size;
    const Type::uint32 interior = subgrid_rows * subgrid_cols;
    Type::real result = Type::real( 0 );
    for ( size_t sg = 0; sg < total_num_subgrids; sg++ )
        result += dispatcher_->reduceNorm( *device_buffer_, interior, device_elem_,
                                           offset + (Type::uint32)( sg * subgrid_size_with_halo ), subgrid_cols, subgrid_cols_with_halo );
    return result;
}

template <typename T>
std::pair<Type::real, Type::real> DeviceMatrix<T>::minmax( KernelRuntime::ReduceMap map, size_t matrix ) {
    if ( not is_constructed or num_matrices == 0 or !device_buffer_ )
        return { std::numeric_limits<Type::real>::max(), std::numeric_limits<Type::real>::lowest() };
    ensureDevice();
    const Type::uint32 offset = (Type::uint32)matrix * subgrid_size_with_halo + halo_size * subgrid_cols_with_halo + halo_size;
    const Type::uint32 interior = subgrid_rows * subgrid_cols;
    Type::real lo = std::numeric_limits<Type::real>::max();
    Type::real hi = std::numeric_limits<Type::real>::lowest();
    for ( size_t sg = 0; sg < total_num_subgrids; sg++ ) {
        const auto [sg_lo, sg_hi] = dispatcher_->reduceExtrema( *device_buffer_, interior, device_elem_,
                                                                offset + (Type::uint32)( sg * subgrid_size_with_halo ), subgrid_cols, subgrid_cols_with_halo,
                                                                map );
        lo = Math::min( lo, sg_lo );
        hi = Math::max( hi, sg_hi );
    }
    return { lo, hi };
}

template <typename T>
Type::real DeviceMatrix<T>::meanAbs( size_t matrix ) {
    if ( not is_constructed or num_matrices == 0 or !device_buffer_ )
        return Type::real( 0 );
    ensureDevice();
    const Type::uint32 offset = (Type::uint32)matrix * subgrid_size_with_halo + halo_size * subgrid_cols_with_halo + halo_size;
    const Type::uint32 interior = subgrid_rows * subgrid_cols;
    Type::real sum = Type::real( 0 );
    for ( size_t sg = 0; sg < total_num_subgrids; sg++ )
        sum += dispatcher_->reduceAbs( *device_buffer_, interior, device_elem_,
                                       offset + (Type::uint32)( sg * subgrid_size_with_halo ), subgrid_cols, subgrid_cols_with_halo );
    const Type::real cells = Type::real( rows ) * Type::real( cols );
    return cells > Type::real( 0 ) ? sum / cells : Type::real( 0 );
}

template <typename T>
Reduce::Stats DeviceMatrix<T>::stats( size_t matrix ) {
    Reduce::Stats out;
    if ( not is_constructed or num_matrices == 0 or !device_buffer_ )
        return out;
    ensureDevice();
    const Type::uint32 offset = (Type::uint32)matrix * subgrid_size_with_halo + halo_size * subgrid_cols_with_halo + halo_size;
    const Type::uint32 interior = subgrid_rows * subgrid_cols;
    for ( size_t sg = 0; sg < total_num_subgrids; sg++ )
        out.merge( dispatcher_->reduceStats( *device_buffer_, interior, device_elem_,
                                             offset + (Type::uint32)( sg * subgrid_size_with_halo ), subgrid_cols, subgrid_cols_with_halo ) );
    return out;
}

template <typename T>
T DeviceMatrix<T>::sum( size_t matrix ) {
    if ( not is_constructed or num_matrices == 0 or !device_buffer_ )
        return T( 0 );
    ensureDevice();
    const Type::uint32 offset = (Type::uint32)matrix * subgrid_size_with_halo + halo_size * subgrid_cols_with_halo + halo_size;
    const Type::uint32 interior = subgrid_rows * subgrid_cols;
    T result = T( 0 );
    for ( size_t sg = 0; sg < total_num_subgrids; sg++ ) {
        const Type::complex part = dispatcher_->reduceSum( *device_buffer_, interior, device_elem_,
                                                           offset + (Type::uint32)( sg * subgrid_size_with_halo ), subgrid_cols, subgrid_cols_with_halo );
        if constexpr ( std::is_same_v<T, Type::real> )
            result += Math::real( part );
        else
            result += part;
    }
    return result;
}

}
