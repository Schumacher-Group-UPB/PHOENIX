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
    return dispatcher_->reduceNorm( *device_buffer_, interior, device_elem_, offset, subgrid_cols, subgrid_cols_with_halo,
                                    (Type::uint32)total_num_subgrids, (Type::uint32)subgrid_size_with_halo );
}

template <typename T>
Reduce::Job DeviceMatrix<T>::reduceJob( Reduce::Kind kind, size_t matrix ) {
    ensureDevice();
    Reduce::Job job;
    job.kind = kind;
    job.buffer = device_buffer_.get();
    job.count = subgrid_rows * subgrid_cols;
    job.elem = device_elem_;
    job.offset = (Type::uint32)matrix * subgrid_size_with_halo + halo_size * subgrid_cols_with_halo + halo_size;
    job.cols = subgrid_cols;
    job.row_stride = subgrid_cols_with_halo;
    job.regions = (Type::uint32)total_num_subgrids;
    job.region_stride = (Type::uint32)subgrid_size_with_halo;
    return job;
}

template <typename T>
std::pair<Type::real, Type::real> DeviceMatrix<T>::minmax( KernelRuntime::ReduceMap map, size_t matrix ) {
    if ( not is_constructed or num_matrices == 0 or !device_buffer_ )
        return { std::numeric_limits<Type::real>::max(), std::numeric_limits<Type::real>::lowest() };
    ensureDevice();
    const Type::uint32 offset = (Type::uint32)matrix * subgrid_size_with_halo + halo_size * subgrid_cols_with_halo + halo_size;
    const Type::uint32 interior = subgrid_rows * subgrid_cols;
    return dispatcher_->reduceExtrema( *device_buffer_, interior, device_elem_, offset, subgrid_cols, subgrid_cols_with_halo, map,
                                       (Type::uint32)total_num_subgrids, (Type::uint32)subgrid_size_with_halo );
}

template <typename T>
Type::real DeviceMatrix<T>::meanAbs( size_t matrix ) {
    if ( not is_constructed or num_matrices == 0 or !device_buffer_ )
        return Type::real( 0 );
    ensureDevice();
    const Type::uint32 offset = (Type::uint32)matrix * subgrid_size_with_halo + halo_size * subgrid_cols_with_halo + halo_size;
    const Type::uint32 interior = subgrid_rows * subgrid_cols;
    const Type::real sum = dispatcher_->reduceAbs( *device_buffer_, interior, device_elem_, offset, subgrid_cols, subgrid_cols_with_halo,
                                                   (Type::uint32)total_num_subgrids, (Type::uint32)subgrid_size_with_halo );
    const Type::real cells = Type::real( rows ) * Type::real( cols );
    return cells > Type::real( 0 ) ? sum / cells : Type::real( 0 );
}

template <typename T>
Reduce::Stats DeviceMatrix<T>::stats( size_t matrix ) {
    if ( not is_constructed or num_matrices == 0 or !device_buffer_ )
        return Reduce::Stats{};
    ensureDevice();
    const Type::uint32 offset = (Type::uint32)matrix * subgrid_size_with_halo + halo_size * subgrid_cols_with_halo + halo_size;
    const Type::uint32 interior = subgrid_rows * subgrid_cols;
    return dispatcher_->reduceStats( *device_buffer_, interior, device_elem_, offset, subgrid_cols, subgrid_cols_with_halo,
                                     (Type::uint32)total_num_subgrids, (Type::uint32)subgrid_size_with_halo );
}

template <typename T>
T DeviceMatrix<T>::sum( size_t matrix ) {
    if ( not is_constructed or num_matrices == 0 or !device_buffer_ )
        return T( 0 );
    ensureDevice();
    const Type::uint32 offset = (Type::uint32)matrix * subgrid_size_with_halo + halo_size * subgrid_cols_with_halo + halo_size;
    const Type::uint32 interior = subgrid_rows * subgrid_cols;
    const Type::complex total = dispatcher_->reduceSum( *device_buffer_, interior, device_elem_, offset, subgrid_cols, subgrid_cols_with_halo,
                                                        (Type::uint32)total_num_subgrids, (Type::uint32)subgrid_size_with_halo );
    if constexpr ( std::is_same_v<T, Type::real> )
        return Math::real( total );
    else
        return total;
}

}
