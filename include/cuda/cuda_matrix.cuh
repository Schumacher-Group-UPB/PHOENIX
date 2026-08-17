#pragma once
#include <iostream>
#include <string>
#include <vector>
#include <map>
#include <memory>
#include <fstream>
#include <algorithm>
#include "cuda/typedef.cuh"
#include "cuda/cuda_macro.cuh"
#include "kernel/kernel_halo.cuh"
#include "misc/escape_sequences.hpp"
#include "cuda/cuda_matrix_base.hpp"
#include "misc/commandline_io.hpp"
#include "backend/buffer.hpp"
#include "backend/dispatcher.hpp"

namespace PHOENIX {

/**
 * @brief CUDA Wrapper for a matrix
 * Handles memory management and host-device synchronization when
 * using the getDevicePtr() and getHostPtr() functions.
 *
 * NEW: The main purpose of this class remains the communication between
 * the full size host matrices (NxN) and the device matrices, which are halo'ed
 * and may be composed of multiple MxM subgrids, each with its own device pointer.
 *
 * Since subplan 04 the per-subgrid device allocations are backend-neutral
 * Buffers (I-5/A6) created via the Dispatcher's getBuffer() verb. The H6
 * persistence flags (D-36) control whether the host mirror survives a sync:
 *  - persistent_host == false  -> host mirror created on demand, freed after a
 *                                 sync unless keep_host is passed.
 *  - persistent_device == false -> device side allocated on demand, freed after
 *                                 a host->device sync unless kept.
 * Raw device pointers are cached at allocation time so the solver hot path
 * (getDevicePtr) never dispatches virtually per call (H2).
 *
 * @tparam T either Type::real or Type::complex
 */
template <typename T>
class CUDAMatrix : CUDAMatrixBase {
   private:
    // Rows and Cols of the Matrix. These can be different, so rows =/= cols
    Type::uint32 rows, cols;
    Type::uint32 subgrid_rows, subgrid_cols, subgrid_rows_with_halo, subgrid_cols_with_halo;
    // The total Size of the Matrix = rows*cols. Used for allocation purposes.
    Type::uint32 total_size_host;
    Type::uint32 total_size_device;
    // The number of subgrids the device matrix is composed of
    Type::uint32 subgrids_columns, subgrids_rows;
    Type::uint32 total_num_subgrids;     // = subgrids_columns * subgrids_rows;
    Type::uint32 subgrid_size;           // = subgrid_rows * subgrid_cols;
    Type::uint32 subgrid_size_with_halo; // = subgrid_rows_with_halo * subgrid_cols_with_halo;
    // The size of the halo around each subgrid
    Type::uint32 halo_size;
    // The number of individual matrices inside this buffer. All matrices are chained after each other.
    Type::uint32 num_matrices;
    // Name of the Matrix. Mostly used for debugging purposes.
    std::string name;

    // H6 persistence flags (D-36). At least one of host/device must persist.
    BufferPersistence persistence_ = BufferPersistence::PersistentBoth;

    // Device side: one Buffer per subgrid, each holding num_matrices chained
    // matrices of subgrid_size_with_halo elements. Created via the Dispatcher's
    // getBuffer() verb (I-5). Allocation is lazy (transient device side).
    std::vector<std::unique_ptr<Buffer>> device_buffers_;
    // Cached raw device base pointers per subgrid (set by rebuildSubgridPointers,
    // nulled by freeDevice). Used by getDevicePtr — no virtual dispatch in the
    // hot path (H2). Invalidated when the device side is freed.
    Type::host_vector<T*> device_base_;
    // Save a host vector of device vectors of pointers to the subgrids. this way we can access a pointer to the respective subgrids of each submatrix.
    Type::host_vector<Type::device_vector<T*>> subgrid_pointers_device;
    // Host Vector. When using nvcc, this is a thrust::host_vector. When using gcc, this is a std::vector
    // Allocated on demand (H6 refinement): persistent_host matrices keep it,
    // transient matrices allocate it for a transfer and free it afterwards.
    Type::host_vector<T> host_data;

    // Static buffer for the full size device matrix. This is used when the full grid is required on the device, for example
    // when doing a FFT or when synchronizing the device with the host matrices. We specifically use a map here to allow
    // for multiple sizes of matrices. Shared across all matrices of the same size.
    inline static std::map<Type::uint32, Type::device_vector<T>> device_data_full;

    // Size of this Matrix. Mostly used for debugging and the Summary
    double size_in_mb_host = 0;
    double size_in_mb_device = 0;

    // Whether the corresponding mirror is currently allocated (drives the
    // global memory accounting; the host mirror may be empty while transient).
    bool host_allocated_ = false;
    bool device_allocated_ = false;

    // Synchronization Flag
    bool host_is_ahead = true;

    // Is constructed flag
    bool is_constructed = false;

    // Allocates (lazily) the host mirror, zero-filled, and accounts the memory.
    void ensureHost() {
        if ( host_allocated_ ) return;
        if ( total_size_host * num_matrices == 0 ) return;
        host_data = Type::host_vector<T>( total_size_host * num_matrices, (T)0.0 );
        markHostAllocated();
    }

    void markHostAllocated() {
        if ( host_allocated_ ) return;
        host_allocated_ = true;
        global_total_host_mb += size_in_mb_host * num_matrices;
        global_total_host_mb_max = std::max( global_total_host_mb, global_total_host_mb_max );
    }

    // Releases the host mirror (H6: transient host is freed after a sync).
    void freeHost() {
        if ( not host_allocated_ ) return;
        host_data = Type::host_vector<T>();
        host_allocated_ = false;
        global_total_host_mb -= size_in_mb_host * num_matrices;
    }

    // Allocates the device side of every subgrid buffer (zero-filled) and
    // rebuilds the subgrid pointer table + the raw pointer cache.
    void ensureDevice() {
        if ( device_allocated_ ) return;
        if ( not is_constructed or device_buffers_.empty() ) return;
        for ( auto& b : device_buffers_ ) {
            if ( not b ) continue;
            void* d = b->devicePtr();
            if ( d and b->sizeBytes() > 0 ) cudaMemset( d, 0, b->sizeBytes() );
        }
        global_total_device_mb += size_in_mb_device * num_matrices;
        global_total_device_mb_max = std::max( global_total_device_mb, global_total_device_mb_max );
        device_allocated_ = true;
        rebuildSubgridPointers();
    }

    void freeDevice() {
        if ( not device_allocated_ ) return;
        for ( auto& b : device_buffers_ )
            if ( b ) b->freeDevice();
        for ( size_t i = 0; i < device_base_.size(); i++ ) device_base_[i] = nullptr;
        global_total_device_mb -= size_in_mb_device * num_matrices;
        device_allocated_ = false;
    }

    // After a deep copy (or any allocation) the subgrid pointer table must be
    // rebuilt to point into this instance's own device buffers. Pointers are
    // NOT copied across instances: each instance needs its own table.
    void rebuildSubgridPointers() {
        if ( !is_constructed || num_matrices == 0 || device_buffers_.size() != total_num_subgrids )
            return;
        subgrid_pointers_device.resize( num_matrices );
        for ( int nm = 0; nm < (int)num_matrices; nm++ )
            subgrid_pointers_device[nm] = Type::device_vector<T*>( total_num_subgrids );
        device_base_.resize( total_num_subgrids );
        for ( int i = 0; i < (int)total_num_subgrids; i++ ) {
            T* base = device_buffers_[i] ? reinterpret_cast<T*>( device_buffers_[i]->devicePtr() ) : nullptr;
            device_base_[i] = base;
            for ( int nm = 0; nm < (int)num_matrices; nm++ )
                subgrid_pointers_device[nm][i] = base + nm * subgrid_size_with_halo;
        }
    }

    // device -> host copy without the H6 freeing step (used by the host accessors,
    // which must keep the mirror alive for the returned pointer/reference).
    void syncDeviceToHost( Type::uint32 matrix = 0 ) {
        ensureDevice();
        ensureHost();
        const Type::uint32 fullgrid_host_ptr_matrix_offset = total_size_host * matrix;
        if ( subgrid_size == 1 and halo_size == 0 ) {
            const auto dev = thrust::device_pointer_cast( device_base_[0] );
            thrust::copy( dev + fullgrid_host_ptr_matrix_offset, dev + fullgrid_host_ptr_matrix_offset + total_size_host, host_data.begin() + fullgrid_host_ptr_matrix_offset );
        } else {
            toFull( matrix );
            thrust::copy( device_data_full[total_size_host].begin(), device_data_full[total_size_host].end(), host_data.begin() + fullgrid_host_ptr_matrix_offset );
        }
        host_is_ahead = true;
    }

    // host -> device copy without the H6 freeing step.
    void syncHostToDevice( Type::uint32 matrix = 0 ) {
        ensureHost();
        ensureDevice();
        const Type::uint32 fullgrid_host_ptr_matrix_offset = total_size_host * matrix;
        if ( subgrid_size == 1 and halo_size == 0 ) {
            thrust::copy( host_data.begin() + fullgrid_host_ptr_matrix_offset, host_data.begin() + fullgrid_host_ptr_matrix_offset + total_size_host, thrust::device_pointer_cast( device_base_[0] ) + fullgrid_host_ptr_matrix_offset );
        } else {
            thrust::copy( host_data.begin() + fullgrid_host_ptr_matrix_offset, host_data.begin() + fullgrid_host_ptr_matrix_offset + total_size_host, device_data_full[total_size_host].begin() );
            toSubgrids( matrix );
        }
        host_is_ahead = false;
    }

   public:
    CUDAMatrix() {
        name = "unnamed";
        rows = 0;
        cols = 0;
        total_size_host = 0;
        total_size_device = 0;
        num_matrices = 0;
        host_is_ahead = true;
    };

    // Move-only: owns Buffer allocations (and rebuilds the pointer table), so
    // copying would duplicate GPU memory accounting and device allocations.
    CUDAMatrix( const CUDAMatrix& ) = delete;
    CUDAMatrix& operator=( const CUDAMatrix& ) = delete;
    CUDAMatrix( CUDAMatrix&& other ) noexcept = default;
    CUDAMatrix& operator=( CUDAMatrix&& other ) noexcept = default;

    /**
     * @return: std::string - The name of this matrix.
     */
    std::string getName() const {
        return name;
    }

    /**
     * Sets the host data of this matrix to the input.
     * @param data: Type::host_vector<T> Source vector. Only source vectors with matching types can be copied to the host data of the matrix.
     * @return: ptr to this object to enable chaining of these operations.
     */
    CUDAMatrix<T>& setTo( const Type::host_vector<T>& data ) {
        // Set the host data to the current data. This works fine with both std::vector and thrust::vector
        host_data = data;
        // The host data has been updated, so the host is now ahead.
        host_is_ahead = true;
        markHostAllocated();
        // Log this action
        if ( global_matrix_transfer_log ) {
            std::cout << PHOENIX::CLIO::prettyPrint( "Copied " + std::to_string( data.size() ) + " elements to '" + getName() + "'.", PHOENIX::CLIO::Control::Info | PHOENIX::CLIO::Control::Secondary ) << std::endl;
        }
        // Return this pointer
        return *this;
    }

    /**
     * Sets the host data of this matrix to the other matrix' data
     * @param other: Other CUDAMatrix of same size
     */
    CUDAMatrix<T>& setTo( CUDAMatrix<T>& other ) {
        // Set the host data to the current data. This works fine with both std::vector and thrust::vector
        host_data = other.getHostVector();
        // The host data has been updated, so the host is now ahead.
        host_is_ahead = true;
        markHostAllocated();
        // Log this action
        if ( global_matrix_transfer_log ) {
            std::cout << PHOENIX::CLIO::prettyPrint( "Copied '" + other.getName() + "' to '" + getName() + "'", PHOENIX::CLIO::Control::Info | PHOENIX::CLIO::Control::Secondary ) << std::endl;
        }
        // Return this pointer
        return *this;
    }

    /**
     * Overwrites the matrix contents with a HOST buffer and uploads it to the
     * device. This is the intended path for restoring snapshots / initial
     * conditions: the source of truth lives in RAM (host_vector) and is copied
     * host -> device. It never performs a device -> device copy, so the shared
     * device_data_full staging buffer is not involved. Equivalent to
     * setTo(host).hostToDeviceSync() but named for the snapshot use case.
     * @param data: host buffer of exactly N_c*N_r*num_matrices elements.
     */
    CUDAMatrix<T>& setFromHost( const Type::host_vector<T>& data ) {
        setTo( data );
        return hostToDeviceSync();
    }

    /**
     * Destructor. Destroys both the host and the device Matrix.
     */
    ~CUDAMatrix() {
        // Subtract the current size of this matrix from the global matrix size
        if ( device_allocated_ ) global_total_device_mb -= size_in_mb_device * num_matrices;
        if ( host_allocated_ )   global_total_host_mb -= size_in_mb_host * num_matrices;
        // Log this action. Mostly for simple debugging.
        if ( global_matrix_creation_log )
            std::cout << PHOENIX::CLIO::prettyPrint( "Freeing " + std::to_string( num_matrices ) + "x" + std::to_string( rows ) + "x" + std::to_string( rows ) + " matrix '" + name + "'. Total allocated space: " + std::to_string( global_total_host_mb ) + "MB (host), " + std::to_string( global_total_device_mb ) + "MB (device)", PHOENIX::CLIO::Control::Info | PHOENIX::CLIO::Control::Secondary ) << std::endl;
        // Clear the Host data
        host_data.clear();
        // Free the device buffers (unique_ptr handles the deallocation)
        device_buffers_.clear();
        device_data_full.clear();
        // Host is not ahead
        host_is_ahead = false;
        // The matrix is no longer constructed
        is_constructed = false;
    }

    /**
     * Calculates the sizes of the matrix and the subgrids from the rows, cols, subgrids_columns, subgrids_rows and halo_size.
     */
    void calculateSizes() {
        total_size_host = rows * cols;
        size_in_mb_host = total_size_host * sizeof( T ) / 1024.0 / 1024.0;
        total_size_device = ( rows + 2 * halo_size ) * ( cols + 2 * halo_size );
        size_in_mb_device = total_size_device * sizeof( T ) / 1024.0 / 1024.0;
        subgrid_rows = rows / subgrids_rows;
        subgrid_rows_with_halo = subgrid_rows + 2 * halo_size;
        subgrid_cols = cols / subgrids_columns;
        subgrid_cols_with_halo = subgrid_cols + 2 * halo_size;
        total_num_subgrids = subgrids_columns * subgrids_rows;
        subgrid_size = subgrid_rows * subgrid_cols;
        subgrid_size_with_halo = subgrid_rows_with_halo * subgrid_cols_with_halo;
    }

    /**
     * Constructs the Device Matrix. This function only allocates the memory and does not copy any data.
     * The per-subgrid device buffers are created via the Dispatcher's getBuffer() verb (I-5) and allocated
     * according to the H6 persistence flags (D-36). The host mirror is only allocated on demand.
     * @return: ptr to this matrix.
     */
    CUDAMatrix<T>& construct( Dispatcher& dispatcher, Type::uint32 rows, Type::uint32 cols, Type::uint32 subgrids_columns, Type::uint32 subgrids_rows, Type::uint32 halo_size, const std::string& name, const Type::uint32 num_matrices = 1, BufferPersistence persistence = BufferPersistence::PersistentBoth ) {
        this->name = name;
        this->rows = rows;
        this->cols = cols;
        this->subgrids_columns = subgrids_columns;
        this->subgrids_rows = subgrids_rows;
        this->halo_size = halo_size;
        this->num_matrices = num_matrices;
        this->persistence_ = persistence;
        // Calculate the total size of this matrix as well as its size in bytes
        calculateSizes();
        if ( this->rows * this->cols == 0 ) {
            return *this;
        }
        // Mark constructed before any allocation so ensureDevice/ensureHost
        // (which guard on is_constructed) can allocate during construction —
        // the device side must exist before the first solver use, otherwise the
        // lazy allocation would run inside CUDA graph capture.
        is_constructed = true;
        // Log this action.
        if ( global_matrix_creation_log )
            std::cout << PHOENIX::CLIO::prettyPrint( "Allocating " + std::to_string( size_in_mb_device ) + " MB for " + std::to_string( num_matrices ) + "x(" + std::to_string( rows ) + "+" + std::to_string( 2 * halo_size ) + ")x(" + std::to_string( cols ) + "+" + std::to_string( 2 * halo_size ) + ")" + " device matrix '" + name + "' with halo " + std::to_string( halo_size ) + " and " + std::to_string( total_num_subgrids ) +
                                                         " total subgrids, persistence " + std::to_string( (int)persistence_ ) + ".",
                                                     PHOENIX::CLIO::Control::Info | PHOENIX::CLIO::Control::Secondary )
                      << std::endl;
        // Create one Buffer per subgrid. The device allocation is lazy per the
        // H6 flags (persistent_device is allocated now via ensureDevice).
        device_buffers_.resize( total_num_subgrids );
        const size_t subgrid_bytes = (size_t)subgrid_size_with_halo * num_matrices * sizeof( T );
        for ( int i = 0; i < (int)total_num_subgrids; i++ )
            device_buffers_[i] = dispatcher.getBuffer( subgrid_bytes, persistence_, name + "_sg" + std::to_string( i ) );

        // Allocate a full-sized device matrix for manipulation of the full grid in e.g. FFTs or transfers.
        // This is the size of only one matrix, even if num_matrices is greater than 1. For larger matrices, a temporary buffer is created instead.
        if ( not device_data_full.count( total_size_host ) ) {
            if ( global_matrix_creation_log )
                std::cout << PHOENIX::CLIO::prettyPrint( "Full grid buffer for size " + std::to_string( total_size_host ) + " not found, creating new buffer.", PHOENIX::CLIO::Control::Info | PHOENIX::CLIO::Control::Secondary ) << std::endl;
            device_data_full[total_size_host] = Type::device_vector<T>( total_size_host );
        }

        // persistent_device: allocate the device side now. persistent_host:
        // allocate the host mirror now (the mirror is otherwise created on demand).
        if ( persistence_ == BufferPersistence::PersistentDevice || persistence_ == BufferPersistence::PersistentBoth )
            ensureDevice();
        if ( persistence_ == BufferPersistence::PersistentHost || persistence_ == BufferPersistence::PersistentBoth )
            ensureHost();

        // And the Device Matrix is now ahead of the host matrix
        host_is_ahead = true;
        // Return pointer to this
        return *this;
    }

    /**
     * Fill Matrix with set value. From host-side only.
     * If the matrix is also on the device, synchronize the data.
     */
    CUDAMatrix<T>& fill( T value, Type::uint32 matrix = 0 ) {
        ensureHost();
        std::fill( host_data.begin() + matrix * total_size_host, host_data.begin() + ( matrix + 1 ) * total_size_host, value );
        hostToDeviceSync( matrix );
        return *this;
    }

    /**
     * Synchronize the Host and Device matrices and copies to host data to the device data.
     * This functions usually doesn't have to be called manually by the user. Instead, is called automatically
     * depending on which access methods are called by the user.
     * This function ALWAYS syncronizes all num_matrices individual matrices.
     * `keep_host` overrides the H6 persistent_host flag: when false the host
     * mirror is freed after the sync (created on demand on the next access).
     */
    CUDAMatrix<T>& hostToDeviceSync( PHOENIX::Type::uint32 matrix = 0 ) {
        if ( not is_constructed or num_matrices == 0 )
            return *this;
        // Log this action
        if ( global_matrix_transfer_log )
            std::cout << PHOENIX::CLIO::prettyPrint( "Host to Device Sync for matrix '" + name + "' (" + std::to_string( matrix ) + ").", PHOENIX::CLIO::Control::Info | PHOENIX::CLIO::Control::Secondary ) << std::endl;
        syncHostToDevice( matrix );
        if ( not persistentHost() ) freeHost();
        // Return this pointer.
        return *this;
    }

    CUDAMatrix<T>& hostToDeviceSync( PHOENIX::Type::uint32 matrix, bool keep_host ) {
        if ( not is_constructed or num_matrices == 0 )
            return *this;
        if ( global_matrix_transfer_log )
            std::cout << PHOENIX::CLIO::prettyPrint( "Host to Device Sync for matrix '" + name + "' (" + std::to_string( matrix ) + ", keep_host=" + std::to_string( keep_host ) + ").", PHOENIX::CLIO::Control::Info | PHOENIX::CLIO::Control::Secondary ) << std::endl;
        syncHostToDevice( matrix );
        if ( not keep_host ) freeHost();
        return *this;
    }

    /**
     * Synchronize the Host and Device matrices and copies the device data to the host.
     * This functions usually doesn't have to be called manually by the user. Instead, is called automatically
     * depending on which access methods are called by the user.
     * `keep_host` overrides the H6 persistent_host flag: when false the host
     * mirror is freed after the sync (created on demand on the next access).
     */
    CUDAMatrix<T>& deviceToHostSync( PHOENIX::Type::uint32 matrix = 0 ) {
        if ( not is_constructed or num_matrices == 0 )
            return *this;
        // Log this data
        if ( global_matrix_transfer_log )
            std::cout << PHOENIX::CLIO::prettyPrint( "Device to Host Sync for matrix '" + name + "'.", PHOENIX::CLIO::Control::Info | PHOENIX::CLIO::Control::Secondary ) << std::endl;
        syncDeviceToHost( matrix );
        if ( not persistentHost() ) freeHost();
        // Return this pointer
        return *this;
    }

    CUDAMatrix<T>& deviceToHostSync( PHOENIX::Type::uint32 matrix, bool keep_host ) {
        if ( not is_constructed or num_matrices == 0 )
            return *this;
        if ( global_matrix_transfer_log )
            std::cout << PHOENIX::CLIO::prettyPrint( "Device to Host Sync for matrix '" + name + "' (keep_host=" + std::to_string( keep_host ) + ").", PHOENIX::CLIO::Control::Info | PHOENIX::CLIO::Control::Secondary ) << std::endl;
        syncDeviceToHost( matrix );
        if ( not keep_host ) freeHost();
        return *this;
    }

    // Debug purposes only
    void print() {
        if ( not is_constructed or device_buffers_.empty() ) return;
        ensureDevice();
        Type::host_vector<T> tmp( subgrid_size_with_halo );
        thrust::copy( thrust::device_pointer_cast( device_base_[0] ), thrust::device_pointer_cast( device_base_[0] ) + subgrid_size_with_halo, tmp.begin() );
        for ( int i = 0; i < 10 && i < (int)subgrid_rows_with_halo; i++ ) {
            for ( int j = 0; j < (int)subgrid_cols_with_halo; j++ ) {
                std::cout << tmp[i * subgrid_cols_with_halo + j] << " ";
            }
            std::cout << std::endl;
        }
    }
    // output device subgrids to files
    void dumpToFile( std::string path, std::string fp ) {
        if ( not is_constructed or device_buffers_.empty() ) return;
        ensureDevice();
        Type::host_vector<T> tmp( subgrid_size_with_halo );
        for ( int r = 0; r < (int)subgrids_rows; r++ ) {
            for ( int c = 0; c < (int)subgrids_columns; c++ ) {
                const int sg = r * subgrids_columns + c;
                thrust::copy( thrust::device_pointer_cast( device_base_[sg] ), thrust::device_pointer_cast( device_base_[sg] ) + subgrid_size_with_halo, tmp.begin() );
                std::ofstream file;
                file.open( path + std::to_string( r ) + std::string( "_" ) + std::to_string( c ) + std::string( "_" ) + fp + std::string( ".txt" ) );
                for ( int i = 0; i < (int)subgrid_rows_with_halo; i++ ) {
                    for ( int j = 0; j < (int)subgrid_cols_with_halo; j++ ) {
                        T v = tmp[i * subgrid_cols_with_halo + j];
                        file << CUDA::real( v ) << " ";
                    }
                    file << std::endl;
                }
                file.close();
            }
        }
    }

    /**
     * Returns the total size of this matrix.
     */
    inline Type::uint32 getTotalSize() const {
        return total_size_host;
    }

    CUDAMatrix<T>& toFull( PHOENIX::Type::device_vector<T>& out, PHOENIX::Type::uint32 matrix = 0, PHOENIX::Type::stream_t stream = 0 ) {
        if ( not is_constructed )
            return *this;
        ensureDevice();
// Copy all device data to a device buffer.
        // On the GPU, we need at least one thread per cell
        dim3 block_size( 256, 1 );
        dim3 grid_size( ( rows * cols + block_size.x ) / block_size.x, 1 );
        auto fullgrid_dev_ptr = GET_RAW_PTR( out );
        auto dev_ptrs = getSubgridDevicePtrs( matrix );
        if ( global_matrix_transfer_log )
            std::cout << PHOENIX::CLIO::prettyPrint( "Copying " + std::to_string( subgrids_columns ) + "x" + std::to_string( subgrids_rows ) + " subgrids to full grid buffer for matrix '" + name + "' (" + std::to_string( matrix ) + ")", PHOENIX::CLIO::Control::Info | PHOENIX::CLIO::Control::Secondary ) << std::endl;
        CALL_FULL_KERNEL( PHOENIX::Kernel::Halo::halo_grid_to_full_grid, "halo_to_full:" + name, grid_size, block_size, stream, cols, rows, subgrids_columns, subgrid_cols, subgrid_rows, halo_size, fullgrid_dev_ptr, dev_ptrs );

        return *this;
    }

    CUDAMatrix<T>& toFull( PHOENIX::Type::uint32 matrix = 0, PHOENIX::Type::stream_t stream = 0 ) {
        // Copy all device data to the full static device_data_full buffer
        // This function will copy the data within the respective halos, if they exist,
        // to the full matrix.
        toFull( device_data_full[total_size_host], matrix, stream );
        return *this;
    }

    CUDAMatrix<T>& toSubgrids( PHOENIX::Type::device_vector<T>& in, PHOENIX::Type::uint32 matrix = 0, PHOENIX::Type::stream_t stream = 0 ) {
        if ( not is_constructed )
            return *this;
        ensureDevice();
// Copy all device data of a device_vector to the subgrids.
        // On the GPU, we need at least one thread per cell
        dim3 block_size( 256, 1 );
        dim3 grid_size( ( rows * cols + block_size.x ) / block_size.x, 1 );

        auto fullgrid_dev_ptr = GET_RAW_PTR( in );
        auto dev_ptrs = getSubgridDevicePtrs( matrix );
        if ( global_matrix_transfer_log )
            std::cout << PHOENIX::CLIO::prettyPrint( "Copying full grid buffer to subgrids for matrix '" + name + "' (" + std::to_string( matrix ) + ")", PHOENIX::CLIO::Control::Info | PHOENIX::CLIO::Control::Secondary ) << std::endl;
        CALL_FULL_KERNEL( PHOENIX::Kernel::Halo::full_grid_to_halo_grid, "full_to_halo:" + name, grid_size, block_size, stream, cols, rows, subgrids_columns, subgrid_cols, subgrid_rows, halo_size, fullgrid_dev_ptr, dev_ptrs );

        return *this;
    }

    CUDAMatrix<T>& toSubgrids( PHOENIX::Type::uint32 matrix = 0, PHOENIX::Type::stream_t stream = 0 ) {
        // Copy all device data of the full static device_data_full buffer
        // This function will copy the data within the full matrix to the respective subgrid
        // The halos will remain unsynchronized
        toSubgrids( device_data_full[total_size_host], matrix, stream );
        return *this;
    }

    // MARK: Data Accessing
    // ===================================================================== //
    // =------------------------- Data Accessing --------------------------= //
    // ===================================================================== //

    /**
     * Returns the raw pointer to the device memory. This is used in the Kernels, because they
     * cannot directly work with std::vector or thrust::device_vectors.
     * The pointer comes from a cached non-virtual base pointer (H2): allocation
     * and the pointer-table rebuild happen once, not per call.
     */
    inline T* getDevicePtr( Type::uint32 subgrid = 0, Type::uint32 matrix = 0 ) {
        if ( not is_constructed or num_matrices == 0 )
            return nullptr;
        // If the host is ahead, synchronize first
        if ( host_is_ahead )
            hostToDeviceSync( matrix );
        if ( device_base_.size() <= subgrid or not device_base_[subgrid] ) {
            ensureDevice();
            // Device still unavailable (shouldn't happen for num_matrices > 0):
            // hand out nullptr instead of indexing an empty pointer table.
            if ( device_base_.size() <= subgrid or not device_base_[subgrid] )
                return nullptr;
        }
        return device_base_[subgrid] + matrix * subgrid_size_with_halo;
    }

    /**
     * Returns a vector of device pointers
     * @return T** - Pointer to the device pointers
     */
    inline T** getSubgridDevicePtrs( Type::uint32 matrix = 0 ) {
        if ( not is_constructed or num_matrices == 0 )
            return nullptr;
        ensureDevice();
        return GET_RAW_PTR( subgrid_pointers_device[matrix] );
    }

    /**
     * Returns the raw pointer to the host memory. The host mirror is created
     * on demand (H6) and kept alive until the next explicit sync with
     * keep_host=false / a non-persistent host.
    */
    inline T* getHostPtr( Type::uint32 matrix = 0 ) {
        if ( not is_constructed )
            return nullptr;
        ensureHost();
        // If the device is ahead, synchronize first
        if ( not host_is_ahead )
            syncDeviceToHost();
        // In this case, we can just return .data() on either std::vector or thrust::host_vector
        return host_data.data() + matrix * total_size_host;
    }

    /**
     * Returns the host vector. The return type is const because you are not supposed to manipulated
     * the data this way.
     */

    inline const Type::host_vector<T>& getHostVector() {
        ensureHost();
        if ( not host_is_ahead )
            syncDeviceToHost();
        return host_data;
    }

    /**
     * Returns the raw pointer to the device memory buffer. To get the correct matrix data,
     * use toFull().fullMatrixPointer().
     */
    // Pointer
    T* fullMatrixPointer() {
        if ( not is_constructed )
            return nullptr;
        return GET_RAW_PTR( device_data_full[total_size_host] );
    }
    // Begin Iterator
    auto fullMatrixBegin() {
        return device_data_full[total_size_host].begin();
    }
    // End Iterator
    auto fullMatrixEnd() {
        return device_data_full[total_size_host].end();
    }

    Type::device_vector<T>& getFullMatrix( bool sync = false, PHOENIX::Type::uint32 matrix = 0 ) {
        if ( sync ) {
            toFull( matrix );
        }
        return device_data_full[total_size_host];
    }

    // Direct access to the host mirror (no implicit device sync). The GUI reads
    // display matrices through this under the display mutex after the solver
    // thread called syncDisplayMatrices(). Creates the mirror on demand.
    Type::host_vector<T>& getHostData() {
        ensureHost();
        return host_data;
    }
    const Type::host_vector<T>& getHostData() const {
        return host_data;
    }

    // H6 persistence accessors (used as the default `keep_host` for the syncs).
    bool persistentHost() const {
        return persistence_ == BufferPersistence::PersistentHost || persistence_ == BufferPersistence::PersistentBoth;
    }
    bool persistentDevice() const {
        return persistence_ == BufferPersistence::PersistentDevice || persistence_ == BufferPersistence::PersistentBoth;
    }

    void swap( CUDAMatrix& other ) noexcept {
        using std::swap;

        // If your base‐class has any state, swap it first:
        swap( static_cast<CUDAMatrixBase&>( *this ), static_cast<CUDAMatrixBase&>( other ) );

        // Now swap every non‐static data member:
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
        swap( device_buffers_, other.device_buffers_ );
        swap( device_base_, other.device_base_ );
        swap( subgrid_pointers_device, other.subgrid_pointers_device );
        swap( host_data, other.host_data );
        swap( size_in_mb_host, other.size_in_mb_host );
        swap( size_in_mb_device, other.size_in_mb_device );
        swap( host_allocated_, other.host_allocated_ );
        swap( device_allocated_, other.device_allocated_ );
        swap( host_is_ahead, other.host_is_ahead );
        swap( is_constructed, other.is_constructed );
        // note: we do *not* swap the static device_data_full map
    }

    // MARK: Transformations on Device Data
    // ===================================================================== //
    // =------------------------- Transformations -------------------------= //
    // ===================================================================== //
    // These functions are used to transform the device data in the matrix.
    // They are applied per-subgrid and may change the actual subgrid device
    // data in place. The host data is then marked as outdated.
    // Oh and these also transform all num_matrices matrices. :)

    struct transform_abs2 {
        PHOENIX_HOST_DEVICE T operator()( const T& x ) const {
            const T res = CUDA::abs2( x );
            return res;
        }
    };
    struct transform_sum {
        PHOENIX_HOST_DEVICE T operator()( const T& lhs, const T& rhs ) const {
            return lhs + rhs;
        }
    };

    /**
     * Transforms the device data in the matrix using a lambda function.
     * Transformations happen per subgrid. This function changes the device data in place.
     * @param func: Lambda function that takes a T and returns a T.
     */
    template <typename Func>
    CUDAMatrix<T>& transform( Func func, size_t matrix = 0 ) {
        ensureDevice();
        size_t matrix_start = matrix * subgrid_size_with_halo;
        size_t matrix_end = ( matrix + 1 ) * subgrid_size_with_halo;
// Transform the data
        for ( int i = 0; i < (int)total_num_subgrids; i++ ) {
            const auto base = thrust::device_pointer_cast( device_base_[i] );
            thrust::transform( base + matrix_start, base + matrix_end, base + matrix_start, func );
        }
        // The device matrix is now ahead
        host_is_ahead = false;
        // Return this pointer
        return *this;
    }

    /**
     * Transforms and reduces the device data in the matrix using a lambda function.
     * Transformations happen per subgrid. This function does not change the device data.
     * @param func: Lambda function that takes a T and returns a T.
     * @param reduction: Lambda function that takes two Ts and returns a T. 
    */
    template <typename Func, typename Reduction>
    T transformReduce( T init, Func func, Reduction reduction, size_t matrix = 0 ) {
        ensureDevice();
        T result = init;
        size_t matrix_start = matrix * subgrid_size_with_halo;
        size_t matrix_end = ( matrix + 1 ) * subgrid_size_with_halo;
// Transform the data
        for ( int i = 0; i < (int)total_num_subgrids; i++ ) {
            const auto base = thrust::device_pointer_cast( device_base_[i] );
            result = thrust::transform_reduce( base + matrix_start, base + matrix_end, func, result, reduction );
        }
        // Return this pointer
        return result;
    }

    /**
     * Calculates the minimum and maximum values of the device data in the matrix.
     * Transformations happen per subgrid. This function does not change the device data.
     * @return: std::pair<T, T> - The minimum and maximum values of the matrix.
    */
    std::tuple<T, T> extrema( size_t matrix = 0 ) {
        ensureDevice();
        T min = std::numeric_limits<T>::max();
        T max = std::numeric_limits<T>::min();
        size_t matrix_start = matrix * subgrid_size_with_halo;
        size_t matrix_end = ( matrix + 1 ) * subgrid_size_with_halo;
        // Transform the data
        for ( int i = 0; i < (int)total_num_subgrids; i++ ) {
            const auto base = thrust::device_pointer_cast( device_base_[i] );
            auto result = thrust::minmax_element( base + matrix_start, base + matrix_end, [] PHOENIX_DEVICE( T a, T b ) { return a < b; } );
            // Result contains pointers to DEVICE memory, so we cant just dereference them
            T min_i, max_i;
            thrust::copy( result.first, result.first + 1, &min_i );
            thrust::copy( result.second, result.second + 1, &max_i );
            min = min < min_i ? min : min_i;
            max = max > max_i ? max : max_i;
        }
        // Return the result
        return std::make_tuple( min, max );
    }

    /**
     * Reduces the device data in the matrix using a lambda function.
     * Transformations happen per subgrid. This function does not change the device data.
     * @param reduction: Lambda function that takes two Ts and returns a T. 
    */
    template <typename Reduction>
    T reduce( T init, Reduction reduction, size_t matrix = 0 ) {
        ensureDevice();
        T result = init;
        size_t matrix_start = matrix * subgrid_size_with_halo;
        size_t matrix_end = ( matrix + 1 ) * subgrid_size_with_halo;
// Transform the data
        for ( int i = 0; i < (int)total_num_subgrids; i++ ) {
            const auto base = thrust::device_pointer_cast( device_base_[i] );
            result = thrust::reduce( thrust::device, base + matrix_start, base + matrix_end, result, reduction );
        }
        return result;
    }

    /**
     * Calculates the sum of the device data in the matrix.
     * Transformations happen per subgrid. This function does not change the device data.
     * @return: T - The sum of the matrix.
    */
    T sum( size_t matrix = 0 ) {
        return reduce( T( 0.0 ), thrust::plus<T>(), matrix );
    }

    // MARK: Transforms on Static Device Data
    // ===================================================================== //
    // =---------------- Transformations on Static Data -------------------= //
    // ===================================================================== //
    // These functions are used to transform the full device data in the matrix.
    // They are applied to the full device data and do not change any of the
    // subgrid device data.

    // Example usecase: m.staticCWiseAbs2(true).staticNormalize().toSubgrids()
    // Which calculates moves the subgrid data to the static device buffer,
    // calculates the cwise abs2 and normalizes the full matrix, and then moves
    // the data back to the subgrids.
    // m.staticFunc(true) is equivalent to m.toFull().staticFunc()

    CUDAMatrix<T>& staticCWiseAbs2( bool first_time = false, PHOENIX::Type::uint32 matrix = 0 ) {
        if ( first_time )
            toFull( matrix );
        thrust::transform( device_data_full[total_size_host].begin(), device_data_full[total_size_host].end(), device_data_full[total_size_host].begin(), [] PHOENIX_DEVICE( T x ) { return CUDA::abs2( x ); } );
        return *this;
    }

    CUDAMatrix<T>& staticNormalize( T& min, T& max, bool first_time = false, PHOENIX::Type::uint32 matrix = 0 ) {
        if ( first_time )
            toFull( matrix );
        thrust::transform( device_data_full[total_size_host].begin(), device_data_full[total_size_host].end(), device_data_full[total_size_host].begin(), [min, max] PHOENIX_DEVICE( T x ) { return ( x - min ) / ( max - min ); } );
        return *this;
    }

    CUDAMatrix<T>& staticNormalize( bool first_time = false, PHOENIX::Type::uint32 matrix = 0 ) {
        auto [min, max] = extrema();
        return staticNormalize( min, max, first_time, matrix );
    }

    CUDAMatrix<T>& staticAngle( bool first_time = false, PHOENIX::Type::uint32 matrix = 0 ) {
        if ( first_time )
            toFull( matrix );
        thrust::transform( device_data_full[total_size_host].begin(), device_data_full[total_size_host].end(), device_data_full[total_size_host].begin(), [] PHOENIX_DEVICE( T x ) { return CUDA::arg( x ); } );
        return *this;
    }
};

} // namespace PHOENIX
