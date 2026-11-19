/**
 * @file device_matrix_halo.inl
 * @brief Subgrid/full-grid halo transfer and subgrid pointer table access of DeviceMatrix.
 *
 * Out-of-class definitions of DeviceMatrix members; the declarations and their
 * documentation are in `solver/device_matrix.hpp`, which includes this file.
 */

namespace PHOENIX {

template <typename T>
DeviceMatrix<T>& DeviceMatrix<T>::toFull( void* out, PHOENIX::Type::uint32 matrix, PHOENIX::StreamHandle stream ) {
    if ( not is_constructed )
        return *this;
    ensureDevice();
    auto dev_ptrs = getSubgridDevicePtrs( matrix );
    PHOENIX::print::trace( "Copying " + std::to_string( subgrids_columns ) + "x" + std::to_string( subgrids_rows ) + " subgrids to full grid buffer for matrix '" + name + "' (" + std::to_string( matrix ) + ")", PHOENIX::print::Style::Secondary );
    dispatcher_->haloToFullGrid( out, dev_ptrs, device_elem_, haloTransferGeometry(), stream );
    return *this;
}

template <typename T>
DeviceMatrix<T>& DeviceMatrix<T>::toFull( PHOENIX::Type::uint32 matrix, PHOENIX::StreamHandle stream ) {
    if ( not is_constructed )
        return *this;
    toFull( fullGridBuffer().devicePtr(), matrix, stream );
    return *this;
}

template <typename T>
DeviceMatrix<T>& DeviceMatrix<T>::toSubgrids( void* in, PHOENIX::Type::uint32 matrix, PHOENIX::StreamHandle stream ) {
    if ( not is_constructed )
        return *this;
    ensureDevice();
    auto dev_ptrs = getSubgridDevicePtrs( matrix );
    PHOENIX::print::trace( "Copying full grid buffer to subgrids for matrix '" + name + "' (" + std::to_string( matrix ) + ")", PHOENIX::print::Style::Secondary );
    dispatcher_->fullGridToHalos( in, dev_ptrs, device_elem_, haloTransferGeometry(), stream );
    return *this;
}

template <typename T>
DeviceMatrix<T>& DeviceMatrix<T>::toSubgrids( PHOENIX::Type::uint32 matrix, PHOENIX::StreamHandle stream ) {
    if ( not is_constructed )
        return *this;
    toSubgrids( fullGridBuffer().devicePtr(), matrix, stream );
    return *this;
}

template <typename T>
void** DeviceMatrix<T>::getSubgridDevicePtrs( Type::uint32 matrix ) {
    if ( not is_constructed or num_matrices == 0 )
        return nullptr;
    ensureDevice();
    if ( matrix >= subgrid_pointers_device.size() || !subgrid_pointers_device[matrix] ) return nullptr;
    return reinterpret_cast<void**>( subgrid_pointers_device[matrix]->deviceAddress() );
}

template <typename T>
HaloTransferGeometry DeviceMatrix<T>::haloTransferGeometry() const {
    HaloTransferGeometry g;
    g.full_cols          = cols;
    g.full_rows          = rows;
    g.subgrids_columns   = subgrids_columns;
    g.subgrids_rows      = subgrids_rows;
    g.subgrid_cols       = subgrid_cols;
    g.subgrid_rows       = subgrid_rows;
    g.halo               = halo_size;
    return g;
}

template <typename T>
void* DeviceMatrix<T>::getDevicePtr( Type::uint32 subgrid, Type::uint32 matrix ) {
    if ( not is_constructed or num_matrices == 0 )
        return nullptr;
    if ( host_is_ahead )
        hostToDeviceSync( matrix );
    if ( device_base_.size() <= subgrid or not device_base_[subgrid] ) {
        ensureDevice();
        if ( device_base_.size() <= subgrid or not device_base_[subgrid] )
            return nullptr;
    }
    return static_cast<unsigned char*>( device_base_[subgrid] ) + static_cast<size_t>( matrix ) * subgrid_size_with_halo * deviceElemSize();
}

}
