/**
 * @file device_matrix_mirror.inl
 * @brief Host/device mirror bookkeeping: lazy allocation, memory accounting, upload/download and construction of DeviceMatrix.
 *
 * Out-of-class definitions of DeviceMatrix members; the declarations and their
 * documentation are in `solver/device_matrix.hpp`, which includes this file.
 */

namespace PHOENIX {

template <typename T>
void DeviceMatrix<T>::ensureHost() {
    if ( host_allocated_ ) return;
    if ( total_size_host * num_matrices == 0 ) return;
    host_data = Type::host_vector<T>( total_size_host * num_matrices, (T)0.0 );
    markHostAllocated();
}

template <typename T>
void DeviceMatrix<T>::markHostAllocated() {
    if ( host_allocated_ ) return;
    host_allocated_ = true;
    global_total_host_mb += size_in_mb_host * num_matrices;
    global_total_host_mb_max = std::max( global_total_host_mb, global_total_host_mb_max );
}

template <typename T>
void DeviceMatrix<T>::freeHost() {
    if ( not host_allocated_ ) return;
    host_data = Type::host_vector<T>();
    display_data = Type::host_vector<T>();
    host_allocated_ = false;
    global_total_host_mb -= size_in_mb_host * num_matrices;
    invalidateMirrors();
}

template <typename T>
void DeviceMatrix<T>::ensureDevice() {
    if ( device_allocated_ ) return;
    if ( not is_constructed or !device_buffer_ ) return;
    device_buffer_->devicePtr();
    device_buffer_->zeroDevice();
    global_total_device_mb += size_in_mb_device * num_matrices;
    global_total_device_mb_max = std::max( global_total_device_mb, global_total_device_mb_max );
    device_allocated_ = true;
    rebuildSubgridPointers();
}

template <typename T>
void DeviceMatrix<T>::freeDevice() {
    if ( not device_allocated_ ) return;
    if ( device_buffer_ ) device_buffer_->freeDevice();
    for ( size_t i = 0; i < device_base_.size(); i++ ) device_base_[i] = nullptr;
    global_total_device_mb -= size_in_mb_device * num_matrices;
    device_allocated_ = false;
}

template <typename T>
void DeviceMatrix<T>::rebuildSubgridPointers() {
    if ( !is_constructed || num_matrices == 0 || !device_buffer_ )
        return;
    subgrid_pointers_device.resize( num_matrices );
    device_base_.resize( total_num_subgrids );
    std::vector<std::vector<void*>> staged( num_matrices, std::vector<void*>( total_num_subgrids, nullptr ) );
    const size_t matrix_bytes = (size_t)subgrid_size_with_halo * deviceElemSize();
    unsigned char* allocation = reinterpret_cast<unsigned char*>( device_buffer_->deviceAddress() );
    for ( int i = 0; i < (int)total_num_subgrids; i++ ) {
        void* base = allocation ? static_cast<void*>( allocation + size_t( i ) * subgrid_bytes_ ) : nullptr;
        device_base_[i] = base;
        for ( int nm = 0; nm < (int)num_matrices; nm++ )
            staged[nm][i] = static_cast<unsigned char*>( base ) + nm * matrix_bytes;
    }
    for ( int nm = 0; nm < (int)num_matrices; nm++ ) {
        if ( !subgrid_pointers_device[nm] )
            subgrid_pointers_device[nm] = dispatcher_->getBuffer( size_t( total_num_subgrids ) * sizeof( void* ),
                                                                  BufferPersistence::PersistentDevice,
                                                                  name + "_subgrid_ptrs" );
        subgrid_pointers_device[nm]->copyIn( 0, staged[nm].size() * sizeof( void* ), staged[nm].data() );
    }
}

template <typename T>
TaggedDeviceBuffer& DeviceMatrix<T>::fullGridBuffer() {
    const FullGridKey key{ total_size_host, device_elem_ };
    auto it = device_data_full.find( key );
    if ( it == device_data_full.end() ) {
        if ( not dispatcher_ )
            throw std::runtime_error( "DeviceMatrix::fullGridBuffer: matrix not constructed" );
        PHOENIX::print::trace( "Full grid buffer for size " + std::to_string( total_size_host ) + " not found, creating new buffer.", PHOENIX::print::Style::Secondary );
        auto buf = std::make_unique<TaggedDeviceBuffer>();
        buf->construct( *dispatcher_, device_elem_, total_size_host, name + "_fullgrid", BufferPersistence::PersistentDevice );
        it = device_data_full.emplace( key, std::move( buf ) ).first;
    }
    return *it->second;
}

template <typename T>
void DeviceMatrix<T>::syncDeviceToHost( Type::uint32 matrix ) {
    ensureDevice();
    ensureHost();
    const Type::uint32 fullgrid_host_ptr_matrix_offset = total_size_host * matrix;
    if ( subgrid_size == 1 and halo_size == 0 ) {
        const size_t byte_off = static_cast<size_t>( matrix ) * subgrid_size_with_halo * deviceElemSize();
        if ( byteCompatibleHostDevice() ) {
            device_buffer_->copyOut( byte_off, total_size_host * sizeof( T ),
                                         host_data.data() + fullgrid_host_ptr_matrix_offset );
        } else {
            Type::host_vector<unsigned char> staging( total_size_host * deviceElemSize() );
            device_buffer_->copyOut( byte_off, staging.size(), staging.data() );
            convertDeviceToHost( staging.data(), host_data.data() + fullgrid_host_ptr_matrix_offset, total_size_host );
        }
    } else {
        toFull( matrix );
        TaggedDeviceBuffer& fb = fullGridBuffer();
        if ( byteCompatibleHostDevice() ) {
            fb.toHost( host_data.data() + fullgrid_host_ptr_matrix_offset, total_size_host * sizeof( T ) );
        } else {
            Type::host_vector<unsigned char> staging( total_size_host * deviceElemSize() );
            fb.toHost( staging.data() );
            convertDeviceToHost( staging.data(), host_data.data() + fullgrid_host_ptr_matrix_offset, total_size_host );
        }
    }
    host_is_ahead = false;
    host_sync_.markDownloaded( matrix, currentGeneration() );
}

template <typename T>
void DeviceMatrix<T>::syncHostToDevice( Type::uint32 matrix ) {
    ensureHost();
    ensureDevice();
    const Type::uint32 fullgrid_host_ptr_matrix_offset = total_size_host * matrix;
    if ( subgrid_size == 1 and halo_size == 0 ) {
        const size_t byte_off = static_cast<size_t>( matrix ) * subgrid_size_with_halo * deviceElemSize();
        if ( byteCompatibleHostDevice() ) {
            device_buffer_->copyIn( byte_off, total_size_host * sizeof( T ),
                                        host_data.data() + fullgrid_host_ptr_matrix_offset );
        } else {
            Type::host_vector<unsigned char> staging( total_size_host * deviceElemSize() );
            convertHostToDevice( host_data.data() + fullgrid_host_ptr_matrix_offset, staging.data(), total_size_host );
            device_buffer_->copyIn( byte_off, staging.size(), staging.data() );
        }
    } else {
        TaggedDeviceBuffer& fb = fullGridBuffer();
        if ( byteCompatibleHostDevice() ) {
            fb.fromHost( host_data.data() + fullgrid_host_ptr_matrix_offset, total_size_host * sizeof( T ) );
        } else {
            Type::host_vector<unsigned char> staging( total_size_host * deviceElemSize() );
            convertHostToDevice( host_data.data() + fullgrid_host_ptr_matrix_offset, staging.data(), total_size_host );
            fb.fromHost( staging.data() );
        }
        toSubgrids( matrix );
    }
    host_is_ahead = false;
    host_sync_.markUploaded( matrix, currentGeneration() );
}

template <typename T>
DeviceMatrix<T>& DeviceMatrix<T>::construct( Dispatcher& dispatcher, Type::uint32 rows, Type::uint32 cols, Type::uint32 subgrids_columns, Type::uint32 subgrids_rows, Type::uint32 halo_size, DSL::VectorType device_elem, const std::string& name, const Type::uint32 num_matrices, BufferPersistence persistence ) {
    if constexpr ( std::is_same_v<T, Type::complex> ) {
        if ( device_elem != DSL::VectorType::Complex64 and device_elem != DSL::VectorType::Complex32 )
            throw std::invalid_argument( "DeviceMatrix<complex>::construct: device element type must be Complex32 or Complex64" );
    } else {
        if ( device_elem != DSL::VectorType::Float64 and device_elem != DSL::VectorType::Float32 and device_elem != DSL::VectorType::Float16 )
            throw std::invalid_argument( "DeviceMatrix<real>::construct: device element type must be Float16, Float32 or Float64" );
    }
    this->name = name;
    this->dispatcher_ = &dispatcher;
    this->rows = rows;
    this->cols = cols;
    this->subgrids_columns = subgrids_columns;
    this->subgrids_rows = subgrids_rows;
    this->halo_size = halo_size;
    this->num_matrices = num_matrices;
    this->persistence_ = persistence;
    this->device_elem_ = device_elem;
    calculateSizes();
    if ( this->rows * this->cols == 0 ) {
        return *this;
    }
    is_constructed = true;
        PHOENIX::print::trace( "Allocating " + std::to_string( size_in_mb_device ) + " MB for " + std::to_string( num_matrices ) + "x(" + std::to_string( rows ) + "+" + std::to_string( 2 * halo_size ) + ")x(" + std::to_string( cols ) + "+" + std::to_string( 2 * halo_size ) + ")" + " device matrix '" + name + "' with halo " + std::to_string( halo_size ) + " and " + std::to_string( total_num_subgrids ) +
                                                     " total subgrids, persistence " + std::to_string( (int)persistence_ ) + ".", PHOENIX::print::Style::Secondary );
    subgrid_bytes_ = (size_t)subgrid_size_with_halo * num_matrices * deviceElemSize();
    device_buffer_ = dispatcher.getBuffer( subgrid_bytes_ * total_num_subgrids, persistence_, name + "_buffer" );

    if ( persistence_ == BufferPersistence::PersistentDevice || persistence_ == BufferPersistence::PersistentBoth )
        ensureDevice();
    if ( persistence_ == BufferPersistence::PersistentHost || persistence_ == BufferPersistence::PersistentBoth )
        ensureHost();

    host_is_ahead = false;
    invalidateMirrors();
    return *this;
}

template <typename T>
DeviceMatrix<T>& DeviceMatrix<T>::hostToDeviceSync( PHOENIX::Type::uint32 matrix ) {
    if ( not is_constructed or num_matrices == 0 )
        return *this;
    PHOENIX::print::trace( "Host to Device Sync for matrix '" + name + "' (" + std::to_string( matrix ) + ").", PHOENIX::print::Style::Secondary );
    syncHostToDevice( matrix );
    if ( not persistentHost() ) freeHost();
    return *this;
}

template <typename T>
DeviceMatrix<T>& DeviceMatrix<T>::hostToDeviceSync( PHOENIX::Type::uint32 matrix, bool keep_host ) {
    if ( not is_constructed or num_matrices == 0 )
        return *this;
    PHOENIX::print::trace( "Host to Device Sync for matrix '" + name + "' (" + std::to_string( matrix ) + ", keep_host=" + std::to_string( keep_host ) + ").", PHOENIX::print::Style::Secondary );
    syncHostToDevice( matrix );
    if ( not keep_host ) freeHost();
    return *this;
}

template <typename T>
DeviceMatrix<T>& DeviceMatrix<T>::deviceToHostSync( PHOENIX::Type::uint32 matrix, bool keep_host ) {
    if ( not is_constructed or num_matrices == 0 )
        return *this;
    PHOENIX::print::trace( "Device to Host Sync for matrix '" + name + "' (keep_host=" + std::to_string( keep_host ) + ").", PHOENIX::print::Style::Secondary );
    syncDeviceToHost( matrix );
    if ( not keep_host ) freeHost();
    return *this;
}

template <typename T>
DeviceMatrix<T>& DeviceMatrix<T>::ensureHostCurrent( Type::uint32 matrix ) {
    if ( not is_constructed or num_matrices == 0 )
        return *this;
    ensureHost();
    if ( host_is_ahead )
        return *this;
    const std::uint64_t gen = currentGeneration();
    if ( host_sync_.isCurrent( matrix, gen ) ) {
        DeviceMatrixBase::host_sync_cache_hits.fetch_add( 1, std::memory_order_relaxed );
        PHOENIX::print::debug( "Host mirror cache hit for '" + name + "' at generation " + std::to_string( gen ) + ".", PHOENIX::print::Style::Secondary );
        return *this;
    }
    const std::uint64_t downloads = DeviceMatrixBase::host_sync_downloads.fetch_add( 1, std::memory_order_relaxed ) + 1;
    PHOENIX::print::debug( "Host mirror download for '" + name + "' (generation " + std::to_string( gen ) + ").", PHOENIX::print::Style::Secondary );
    syncDeviceToHost( matrix );
    if ( DeviceMatrixBase::host_sync_reported_generation.exchange( gen, std::memory_order_relaxed ) != gen ) {
        const std::uint64_t hits = DeviceMatrixBase::host_sync_cache_hits.load( std::memory_order_relaxed );
        const std::uint64_t d0   = DeviceMatrixBase::host_sync_reported_downloads.exchange( downloads, std::memory_order_relaxed );
        const std::uint64_t h0   = DeviceMatrixBase::host_sync_reported_hits.exchange( hits, std::memory_order_relaxed );
        PHOENIX::print::debug( "Host-mirror sync generation " + std::to_string( gen ) + ": "
                               + std::to_string( downloads - d0 ) + " download(s), "
                               + std::to_string( hits - h0 ) + " cache hit(s)." );
    }
    return *this;
}

template <typename T>
DeviceMatrix<T>& DeviceMatrix<T>::syncDisplayAggregate() {
    if ( not is_constructed or num_matrices == 0 )
        return *this;
    if ( num_matrices == 1 )
        return ensureHostCurrent( 0 );
    const std::uint64_t gen = currentGeneration();
    bool need = host_is_ahead or not host_sync_.aggregateCurrent( gen ) or display_data.empty();
    if ( not need )
        for ( Type::uint32 m = 0; m < num_matrices; m++ )
            if ( not host_sync_.isCurrent( m, gen ) ) { need = true; break; }
    if ( not need )
        return *this;
    for ( Type::uint32 m = 0; m < num_matrices; m++ )
        ensureHostCurrent( m );
    display_data.assign( total_size_host, (T)0.0 );
    for ( Type::uint32 m = 0; m < num_matrices; m++ ) {
        const T* src = host_data.data() + (size_t)m * total_size_host;
        for ( Type::uint32 i = 0; i < total_size_host; i++ )
            display_data[i] += src[i];
    }
    host_sync_.markAggregate( gen );
    return *this;
}

template <typename T>
DeviceMatrix<T>::~DeviceMatrix() {
    if ( device_allocated_ ) global_total_device_mb -= size_in_mb_device * num_matrices;
    if ( host_allocated_ )   global_total_host_mb -= size_in_mb_host * num_matrices;
    PHOENIX::print::trace( "Freeing " + std::to_string( num_matrices ) + "x" + std::to_string( rows ) + "x" + std::to_string( rows ) + " matrix '" + name + "'. Total allocated space: " + std::to_string( global_total_host_mb ) + "MB (host), " + std::to_string( global_total_device_mb ) + "MB (device)", PHOENIX::print::Style::Secondary );
    host_data.clear();
    device_buffer_.reset();
    device_data_full.clear();
    host_is_ahead = false;
    is_constructed = false;
}

template <typename T>
DeviceMatrix<T>& DeviceMatrix<T>::setTo( const Type::host_vector<T>& data ) {
    host_data = data;
    host_is_ahead = true;
    invalidateMirrors();
    markHostAllocated();
    PHOENIX::print::trace( "Copied " + std::to_string( data.size() ) + " elements to '" + getName() + "'.", PHOENIX::print::Style::Secondary );
    return *this;
}

template <typename T>
void DeviceMatrix<T>::calculateSizes() {
    total_size_host = rows * cols;
    size_in_mb_host = total_size_host * sizeof( T ) / 1024.0 / 1024.0;
    total_size_device = ( rows + 2 * halo_size ) * ( cols + 2 * halo_size );
    size_in_mb_device = total_size_device * deviceElemSize() / 1024.0 / 1024.0;
    subgrid_rows = rows / subgrids_rows;
    subgrid_rows_with_halo = subgrid_rows + 2 * halo_size;
    subgrid_cols = cols / subgrids_columns;
    subgrid_cols_with_halo = subgrid_cols + 2 * halo_size;
    total_num_subgrids = subgrids_columns * subgrids_rows;
    subgrid_size = subgrid_rows * subgrid_cols;
    subgrid_size_with_halo = subgrid_rows_with_halo * subgrid_cols_with_halo;
}

template <typename T>
void DeviceMatrix<T>::swap( DeviceMatrix& other ) noexcept {
    using std::swap;

    swap( static_cast<DeviceMatrixBase&>( *this ), static_cast<DeviceMatrixBase&>( other ) );

    swap( rows, other.rows );
    swap( cols, other.cols );
    swap( subgrid_rows, other.subgrid_rows );
    swap( subgrid_cols, other.subgrid_cols );
    swap( subgrid_rows_with_halo, other.subgrid_rows_with_halo );
    swap( subgrid_cols_with_halo, other.subgrid_cols_with_halo );
    swap( total_size_host, other.total_size_host );
    swap( total_size_device, other.total_size_device );
    swap( subgrids_columns, other.subgrids_columns );
    swap( subgrids_rows, other.subgrids_rows );
    swap( total_num_subgrids, other.total_num_subgrids );
    swap( subgrid_size, other.subgrid_size );
    swap( subgrid_size_with_halo, other.subgrid_size_with_halo );
    swap( halo_size, other.halo_size );
    swap( num_matrices, other.num_matrices );
    swap( name, other.name );
    swap( persistence_, other.persistence_ );
    swap( dispatcher_, other.dispatcher_ );
    swap( device_elem_, other.device_elem_ );
    swap( device_buffer_, other.device_buffer_ );
    swap( subgrid_bytes_, other.subgrid_bytes_ );
    swap( device_base_, other.device_base_ );
    swap( subgrid_pointers_device, other.subgrid_pointers_device );
    swap( host_data, other.host_data );
    swap( display_data, other.display_data );
    host_sync_.swap( other.host_sync_ );
    swap( size_in_mb_host, other.size_in_mb_host );
    swap( size_in_mb_device, other.size_in_mb_device );
    swap( host_allocated_, other.host_allocated_ );
    swap( device_allocated_, other.device_allocated_ );
    swap( host_is_ahead, other.host_is_ahead );
    swap( is_constructed, other.is_constructed );
}

template <typename T>
template <typename Func>
DeviceMatrix<T>& DeviceMatrix<T>::transform( Func func, size_t matrix ) {
    ensureHostCurrent( (Type::uint32)matrix );
    T* slice = host_data.data() + matrix * total_size_host;
    std::transform( slice, slice + total_size_host, slice, func );
    hostToDeviceSync( (Type::uint32)matrix, true );
    return *this;
}

}
