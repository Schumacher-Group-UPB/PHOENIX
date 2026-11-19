/**
 * @file device_matrix_extract.inl
 * @brief Batched region, point and line extraction of DeviceMatrix.
 *
 * Out-of-class definitions of DeviceMatrix members; the declarations and their
 * documentation are in `solver/device_matrix.hpp`, which includes this file.
 */

namespace PHOENIX {

template <typename T>
std::vector<Type::host_vector<T>> DeviceMatrix<T>::extractRegions( const std::vector<BatchRegion>& regions, size_t matrix ) {
    std::vector<Type::host_vector<T>> out;
    if ( not is_constructed or num_matrices == 0 or !device_buffer_ ) return out;
    if ( regions.empty() or matrix >= num_matrices ) return out;

    toFull( (Type::uint32)matrix );
    void* src = fullGridBuffer().devicePtr();

    gather_requests_.clear();
    gather_requests_.reserve( regions.size() );
    for ( const BatchRegion& r : regions ) {
        GatherRequest g;
        g.src_full = src;
        g.full_w   = cols;
        g.full_h   = rows;
        g.region   = r;
        g.elem     = device_elem_;
        gather_requests_.push_back( g );
    }

    dispatcher_->gatherSamples( gather_requests_, gather_host_bytes_ );
    if ( gather_host_bytes_.empty() ) return out;
    out.resize( regions.size() );
    for ( size_t i = 0; i < regions.size(); i++ ) {
        const size_t count = size_t( regions[i].w ) * regions[i].h;
        const size_t byte_count = count * deviceElemSize();
        if ( gather_requests_[i].dst_offset + byte_count > gather_host_bytes_.size() ) return {};
        out[i].resize( count );
        convertDeviceToHost( gather_host_bytes_.data() + gather_requests_[i].dst_offset, out[i].data(), count );
    }
    return out;
}

template <typename T>
Type::host_vector<T> DeviceMatrix<T>::extractRegion( Type::uint32 x0, Type::uint32 y0, Type::uint32 w, Type::uint32 h,
                                           Type::uint32 sx, Type::uint32 sy, size_t matrix ) {
    std::vector<Type::host_vector<T>> v = extractRegions( { BatchRegion{ x0, y0, w, h, sx, sy } }, matrix );
    if ( v.empty() ) return {};
    return std::move( v.front() );
}

template <typename T>
bool DeviceMatrix<T>::extractPoints( const std::vector<std::pair<Type::uint32, Type::uint32>>& coords,
                                std::vector<T>& out, size_t matrix ) {
    out.clear();
    if ( coords.empty() ) return false;
    std::vector<BatchRegion> regions;
    regions.reserve( coords.size() );
    for ( const auto& c : coords ) {
        if ( c.first >= cols or c.second >= rows ) return false;
        regions.push_back( BatchRegion{ c.first, c.second, 1, 1, 1, 1 } );
    }
    std::vector<Type::host_vector<T>> grids = extractRegions( regions, matrix );
    if ( grids.size() != coords.size() ) return false;
    out.resize( coords.size() );
    for ( size_t i = 0; i < coords.size(); i++ )
        out[i] = grids[i].empty() ? T{} : grids[i][0];
    return true;
}

template <typename T>
bool DeviceMatrix<T>::extractPoint( Type::uint32 col, Type::uint32 row, T& out, size_t matrix ) {
    if ( col >= cols or row >= rows ) return false;
    std::vector<T> v;
    if ( !extractPoints( { { col, row } }, v, matrix ) or v.empty() ) return false;
    out = v[0];
    return true;
}

template <typename T>
bool DeviceMatrix<T>::extractLines( const std::vector<std::pair<int, int>>& slices,
                               std::vector<Type::host_vector<T>>& out, size_t matrix ) {
    out.clear();
    if ( slices.empty() ) return false;
    std::vector<BatchRegion> regions;
    regions.reserve( slices.size() );
    for ( const auto& s : slices ) {
        if ( s.first == 0 ) {
            if ( (Type::uint32)s.second >= cols ) return false;
            regions.push_back( BatchRegion{ (Type::uint32)s.second, 0, 1, rows, 1, 1 } );
        } else if ( s.first == 1 ) {
            if ( (Type::uint32)s.second >= rows ) return false;
            regions.push_back( BatchRegion{ 0, (Type::uint32)s.second, cols, 1, 1, 1 } );
        } else {
            return false;
        }
    }
    out = extractRegions( regions, matrix );
    return out.size() == slices.size();
}

template <typename T>
Type::host_vector<T> DeviceMatrix<T>::extractLine( int axis, Type::uint32 index, size_t matrix ) {
    std::vector<Type::host_vector<T>> v;
    if ( !extractLines( { { axis, (int)index } }, v, matrix ) or v.empty() ) return {};
    return std::move( v.front() );
}

}
