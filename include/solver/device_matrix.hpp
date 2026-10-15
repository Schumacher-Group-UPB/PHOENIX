#pragma once
#include <iostream>
#include <string>
#include <vector>
#include <map>
#include <memory>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <cstring>
#include <cstdint>
#include <atomic>
#include <type_traits>
#include <stdexcept>
#include <limits>
#include "core/types.hpp"
#include "core/half.hpp"
#include "backend/launch_types.hpp"
#include "misc/escape_sequences.hpp"
#include "solver/device_matrix_base.hpp"
#include "solver/host_mirror_sync.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "backend/buffer.hpp"
#include "backend/dispatcher.hpp"
#include "dsl/kernel_args.hpp"
#include "dsl/kernel_format.hpp"
#include "solver/tagged_device_buffer.hpp"

namespace PHOENIX {

/**
 * @brief Subgridded, halo-aware device matrix.
 *
 * BACKEND-NEUTRAL: every allocation goes through Dispatcher::getBuffer() ->
 * Buffer, so the same class serves CUDA and Vulkan. Handles memory management
 * and host-device synchronization for getDevicePtr() / getHostPtr().
 *
 * The class bridges full-size host matrices (NxN) and device matrices, which
 * are halo'ed and may be composed of multiple MxM subgrids. Per-subgrid device
 * allocations are backend-neutral Buffers; the persistence flags control
 * whether the host mirror survives a sync:
 *  - persistent_host == false   -> host mirror created on demand, freed after a
 *                                  sync unless keep_host is passed.
 *  - persistent_device == false -> device side allocated on demand, freed after
 *                                  a host->device sync unless kept.
 * Raw device pointers are cached at allocation time so the solver hot path
 * (getDevicePtr) never dispatches virtually per call.
 *
 * DEVICE PRECISION: the device element type (DSL::VectorType, chosen at
 * construct()) may differ from the host element type T. Device buffers are
 * sized by the device element size; host <-> device syncs convert between T and
 * the device type through a host staging buffer (demote/widen). Raw device
 * accessors return void* so the JIT bindings / Pointers are type-erased.
 *
 * @tparam T either Type::real or Type::complex
 */
template <typename T>
class DeviceMatrix : DeviceMatrixBase {
   private:
    /** Rows and columns of the matrix; they may differ. */
    Type::uint32 rows, cols;
    /** Per-subgrid dimensions, with and without halo. */
    Type::uint32 subgrid_rows, subgrid_cols, subgrid_rows_with_halo, subgrid_cols_with_halo;
    /** Total host size = rows*cols; used for allocation. */
    Type::uint32 total_size_host;
    /** Total device size including halo padding. */
    Type::uint32 total_size_device;
    /** The number of subgrids the device matrix is composed of. */
    Type::uint32 subgrids_columns, subgrids_rows;
    Type::uint32 total_num_subgrids;     ///< = subgrids_columns * subgrids_rows
    Type::uint32 subgrid_size;           ///< = subgrid_rows * subgrid_cols
    Type::uint32 subgrid_size_with_halo; ///< = subgrid_rows_with_halo * subgrid_cols_with_halo
    /** The size of the halo around each subgrid. */
    Type::uint32 halo_size;
    /** The number of chained matrices inside this buffer. */
    Type::uint32 num_matrices;
    /** Name of the matrix; mostly used for debugging. */
    std::string name;

    /** Persistence flags. At least one of host/device must persist. */
    BufferPersistence persistence_ = BufferPersistence::PersistentBoth;

    /**
     * The dispatcher this matrix was constructed with; provides the reduction
     * verbs. Set in construct(); never null for constructed matrices
     * (nullptr-guarded via is_constructed in the reduction methods).
     */
    Dispatcher* dispatcher_ = nullptr;

    /**
     * Device element type: the per-run device precision ceiling converted into a
     * concrete DSL::VectorType for this matrix's family. Set (and validated
     * against T) in construct().
     */
    DSL::VectorType device_elem_ = std::is_same_v<T, Type::complex> ? DSL::VectorType::Complex64 : DSL::VectorType::Float64;

    /**
     * Device side: ONE Buffer holding every subgrid's `num_matrices` chained
     * matrices, subgrid blocks laid out consecutively. A single allocation per
     * matrix (rather than one per subgrid) keeps the whole wavefunction in one
     * contiguous region — better TLB/L2 locality for the cross-subgrid halo
     * kernels — and removes total_num_subgrids allocations per matrix. Each
     * subgrid block is `subgrid_size_with_halo * num_matrices` device elements;
     * device_base_[i] caches its base. Created via the Dispatcher's getBuffer()
     * verb; allocation is lazy (transient device side).
     */
    std::unique_ptr<Buffer> device_buffer_;
    size_t subgrid_bytes_ = 0; ///< bytes per subgrid block (all matrices)
    /**
     * Host-side staging for the batched sample gather: extractRegions() fills it
     * with the raw device bytes of every requested region in one readback, then
     * converts each region out of it. Reused across ticks (resize, not append),
     * so a steady tick does not allocate.
     */
    std::vector<unsigned char> gather_host_bytes_;

    /**
     * Reusable request scratch for extractRegions(): the planner assigns the
     * byte offsets in place, so no per-tick copy of the request list is needed.
     */
    std::vector<GatherRequest> gather_requests_;
    /**
     * Cached raw device base pointers per subgrid (set by rebuildSubgridPointers,
     * nulled by freeDevice). Used by getDevicePtr — no virtual dispatch in the
     * hot path. Invalidated when the device side is freed.
     */
    std::vector<void*> device_base_;
    /**
     * Per-matrix device array of the per-subgrid base ADDRESSES, which the halo
     * kernels take as their `& matrix*` pointer-array parameter.
     *
     * Backend Buffers rather than raw device allocations: this array is bound to
     * a kernel, so it has to be allocated by the ACTIVE backend. A CUDA
     * allocation whose address is handed to a Vulkan shader names
     * memory that backend knows nothing about.
     */
    std::vector<std::unique_ptr<Buffer>> subgrid_pointers_device;
    /**
     * Host mirror (Type::host_vector is std::vector). Allocated on demand:
     * persistent_host matrices keep it, transient matrices allocate it for a
     * transfer and free it afterwards.
     */
    Type::host_vector<T> host_data;

    /**
     * Display aggregate: matrices that chain several sub-matrices (the envelope
     * group matrices — pulse/pump/potential hold one grid per temporal group)
     * have no single grid that represents "the envelope". The GUI must not just
     * look at group 0, so syncDisplayAggregate() sums the groups into this
     * mirror and getDisplayData() hands it out. Empty (and unused) whenever
     * num_matrices == 1.
     */
    Type::host_vector<T> display_data;

    /**
     * Key of the shared static full-grid staging buffer: total size (in device
     * elements, one matrix worth — the staging region of matrix `m` is at
     * element offset m*total_size_host of the HOST mirror, but the shared
     * device staging holds ONE matrix at byte offset 0, mirroring the pre-FFT
     * static layout) + device element type. Shared across all matrices of the
     * same size and device precision.
     */
    struct FullGridKey {
        Type::uint32 size;    ///< total host size (one matrix)
        DSL::VectorType elem; ///< device element type
        /**
         * @brief Strict ordering by (size, element type).
         * @param o  the other key.
         * @return   true when this key precedes @p o.
         */
        bool operator<( const FullGridKey& o ) const {
            if ( size != o.size ) return size < o.size;
            return static_cast<int>( elem ) < static_cast<int>( o.elem );
        }
    };
    /**
     * Static buffer for the full size device matrix. This is used when the full
     * grid is required on the device, for example when doing a FFT or when
     * synchronizing the device with the host matrices. A map allows for multiple
     * sizes of matrices. Shared across all matrices of the same size.
     */
    inline static std::map<FullGridKey, std::unique_ptr<TaggedDeviceBuffer>> device_data_full;

    double size_in_mb_host = 0;   ///< size of this matrix's host mirror in MB
    double size_in_mb_device = 0; ///< size of this matrix's device allocation in MB

    /**
     * Whether the corresponding mirror is currently allocated (drives the
     * global memory accounting; the host mirror may be empty while transient).
     */
    bool host_allocated_ = false;
    bool device_allocated_ = false;

    /**
     * Transfer direction for the host mirror: true when host edits have not
     * been uploaded yet, so a device-side read must push the mirror first. Set
     * by host mutations, cleared by any host->device transfer. A device->host
     * transfer leaves it false: the device stays authoritative and the mirror
     * is only a cache.
     */
    bool host_is_ahead = false;

    /**
     * Generation bookkeeping for the host mirror (per chained matrix) and the
     * display aggregate. Reset to HostMirrorSync::kNeverSynced on construct /
     * host mutation so the first ensureHostCurrent() always downloads.
     */
    HostMirrorSync host_sync_;

    /** @return the current device-state generation. */
    static std::uint64_t currentGeneration() {
        return DeviceMatrixBase::state_generation.load( std::memory_order_relaxed );
    }

    /** @brief Invalidate every cached mirror generation. */
    void invalidateMirrors() {
        host_sync_.reset( num_matrices );
    }

    /** True once construct() has set the geometry and allocated the buffers. */
    bool is_constructed = false;

    /** @brief Lazily allocate the zero-filled host mirror and account the memory. */
    void ensureHost() {
        if ( host_allocated_ ) return;
        if ( total_size_host * num_matrices == 0 ) return;
        host_data = Type::host_vector<T>( total_size_host * num_matrices, (T)0.0 );
        markHostAllocated();
    }

    /** @brief Mark the host mirror allocated and update the memory accounting. */
    void markHostAllocated() {
        if ( host_allocated_ ) return;
        host_allocated_ = true;
        global_total_host_mb += size_in_mb_host * num_matrices;
        global_total_host_mb_max = std::max( global_total_host_mb, global_total_host_mb_max );
    }

    /** @brief Release the host mirror and update the memory accounting. */
    void freeHost() {
        if ( not host_allocated_ ) return;
        host_data = Type::host_vector<T>();
        display_data = Type::host_vector<T>();
        host_allocated_ = false;
        global_total_host_mb -= size_in_mb_host * num_matrices;
        invalidateMirrors();
    }

    /**
     * @brief Lazily allocate the device side of every subgrid buffer.
     *
     * The allocation is zero-filled and the subgrid pointer table + the raw
     * pointer cache are rebuilt.
     */
    void ensureDevice() {
        if ( device_allocated_ ) return;
        if ( not is_constructed or !device_buffer_ ) return;
        device_buffer_->devicePtr();
        device_buffer_->zeroDevice();
        global_total_device_mb += size_in_mb_device * num_matrices;
        global_total_device_mb_max = std::max( global_total_device_mb, global_total_device_mb_max );
        device_allocated_ = true;
        rebuildSubgridPointers();
    }

    /** @brief Release the device side and update the memory accounting. */
    void freeDevice() {
        if ( not device_allocated_ ) return;
        if ( device_buffer_ ) device_buffer_->freeDevice();
        for ( size_t i = 0; i < device_base_.size(); i++ ) device_base_[i] = nullptr;
        global_total_device_mb -= size_in_mb_device * num_matrices;
        device_allocated_ = false;
    }

    /**
     * @brief Rebuild the subgrid pointer table and raw pointer cache.
     *
     * Pointers are NOT copied across instances: each instance needs its own
     * table pointing into its own device buffers.
     */
    void rebuildSubgridPointers() {
        if ( !is_constructed || num_matrices == 0 || !device_buffer_ )
            return;
        subgrid_pointers_device.resize( num_matrices );
        device_base_.resize( total_num_subgrids );
        // Staged on the host, then uploaded once per matrix below: a device
        // buffer cannot be written element-by-element on every backend.
        std::vector<std::vector<void*>> staged( num_matrices, std::vector<void*>( total_num_subgrids, nullptr ) );
        const size_t matrix_bytes = (size_t)subgrid_size_with_halo * deviceElemSize();
        unsigned char* allocation = reinterpret_cast<unsigned char*>( device_buffer_->deviceAddress() );
        for ( int i = 0; i < (int)total_num_subgrids; i++ ) {
            // The ADDRESS, not devicePtr(): on CUDA the two are the same value,
            // but on a backend without a flat address space devicePtr() is null
            // while the address is what identifies the allocation to a kernel.
            // Binding sites hand these to kernels, so taking the address here is
            // what lets one matrix layer serve both backends. The subgrid blocks
            // are consecutive inside the single allocation.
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

    /**
     * @brief Looks up / lazily creates the shared full-grid staging buffer for
     *        (total_size_host, device_elem_).
     *
     * The buffer holds ONE matrix's worth of device elements; the sync paths
     * stage one matrix at a time at byte offset 0.
     *
     * @return the shared staging buffer.
     */
    TaggedDeviceBuffer& fullGridBuffer() {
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

    /**
     * @brief True when the host element T and the device element have the same
     *        byte layout, so syncs can skip the conversion staging.
     */
    bool byteCompatibleHostDevice() const {
        return deviceElemSize() == sizeof( T );
    }

    /**
     * @brief Host mirror -> device byte buffer (n DEVICE elements at @p dst).
     *
     * Dispatched on device_elem_; converts (demotes) from T when the sizes
     * differ.
     */
    void convertHostToDevice( const T* src, void* dst, size_t n ) const {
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

    /**
     * @brief Device byte buffer (n DEVICE elements at @p src) -> host mirror.
     *
     * Dispatched on device_elem_; converts (widens) to T when the sizes differ.
     */
    void convertDeviceToHost( const void* src, T* dst, size_t n ) const {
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

    /**
     * @brief device -> host copy without the freeing step.
     *
     * Used by the host accessors, which must keep the mirror alive for the
     * returned pointer/reference.
     */
    void syncDeviceToHost( Type::uint32 matrix = 0 ) {
        ensureDevice();
        ensureHost();
        const Type::uint32 fullgrid_host_ptr_matrix_offset = total_size_host * matrix;
        if ( subgrid_size == 1 and halo_size == 0 ) {
            const size_t byte_off = static_cast<size_t>( matrix ) * subgrid_size_with_halo * deviceElemSize();
            if ( byteCompatibleHostDevice() ) {
                // Same bytes on both sides: copy straight out, no conversion
                // staging. Through the Buffer rather than thrust — device_base_
                // holds a device ADDRESS, which is a usable pointer only on
                // CUDA; on Vulkan it is a VkDeviceAddress and cudaMemcpy rejects
                // it (cudaErrorInvalidValue). This path is only reachable when
                // the host and device element sizes match, i.e. --precision
                // fp64, which is why fp32 Vulkan runs never hit it.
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
                // See the note in the branch above: fb.devicePtr() is an
                // address, not a CUDA-dereferenceable pointer on every backend.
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

    /** @brief host -> device copy without the freeing step. */
    void syncHostToDevice( Type::uint32 matrix = 0 ) {
        ensureHost();
        ensureDevice();
        const Type::uint32 fullgrid_host_ptr_matrix_offset = total_size_host * matrix;
        if ( subgrid_size == 1 and halo_size == 0 ) {
            const size_t byte_off = static_cast<size_t>( matrix ) * subgrid_size_with_halo * deviceElemSize();
            if ( byteCompatibleHostDevice() ) {
                // Byte-identical element layout: upload directly, no staging.
                // Via the Buffer, not thrust — see syncDeviceToHost.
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

   public:
    /** @brief Construct an unconstructed, unnamed matrix. */
    DeviceMatrix() {
        name = "unnamed";
        rows = 0;
        cols = 0;
        total_size_host = 0;
        total_size_device = 0;
        num_matrices = 0;
        host_is_ahead = false;
    };

    /**
     * @brief Non-copyable: owns Buffer allocations (and the subgrid pointer
     *        table), so copying would duplicate GPU memory and accounting.
     */
    DeviceMatrix( const DeviceMatrix& ) = delete;
    DeviceMatrix& operator=( const DeviceMatrix& ) = delete;
    /** @brief Move-only: transfers ownership of the device allocations. */
    DeviceMatrix( DeviceMatrix&& other ) noexcept = default;
    DeviceMatrix& operator=( DeviceMatrix&& other ) noexcept = default;

    /**
     * @return: std::string - The name of this matrix.
     */
    std::string getName() const {
        return name;
    }

    /**
     * @return: The number of chained matrices (envelope groups) in this buffer.
     */
    Type::uint32 matrixCount() const {
        return num_matrices;
    }


    /**
     * Sets the host data of this matrix to the input.
     * @param data: Type::host_vector<T> Source vector. Only source vectors with matching types can be copied to the host data of the matrix.
     * @return: ptr to this object to enable chaining of these operations.
     */
    DeviceMatrix<T>& setTo( const Type::host_vector<T>& data ) {
        host_data = data;
        // The host data has been updated, so the host is now ahead.
        host_is_ahead = true;
        invalidateMirrors();
        markHostAllocated();
        PHOENIX::print::trace( "Copied " + std::to_string( data.size() ) + " elements to '" + getName() + "'.", PHOENIX::print::Style::Secondary );
        return *this;
    }

    /**
     * Sets the host data of this matrix to the other matrix' data
     * @param other: Other DeviceMatrix of same size
     */
    DeviceMatrix<T>& setTo( DeviceMatrix<T>& other ) {
        host_data = other.getHostVector();
        // The host data has been updated, so the host is now ahead.
        host_is_ahead = true;
        invalidateMirrors();
        markHostAllocated();
        PHOENIX::print::trace( "Copied '" + other.getName() + "' to '" + getName() + "'", PHOENIX::print::Style::Secondary );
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
    DeviceMatrix<T>& setFromHost( const Type::host_vector<T>& data ) {
        setTo( data );
        return hostToDeviceSync();
    }

    /**
     * Destructor. Destroys both the host and the device Matrix.
     */
    ~DeviceMatrix() {
        if ( device_allocated_ ) global_total_device_mb -= size_in_mb_device * num_matrices;
        if ( host_allocated_ )   global_total_host_mb -= size_in_mb_host * num_matrices;
        PHOENIX::print::trace( "Freeing " + std::to_string( num_matrices ) + "x" + std::to_string( rows ) + "x" + std::to_string( rows ) + " matrix '" + name + "'. Total allocated space: " + std::to_string( global_total_host_mb ) + "MB (host), " + std::to_string( global_total_device_mb ) + "MB (device)", PHOENIX::print::Style::Secondary );
        host_data.clear();
        device_buffer_.reset();
        device_data_full.clear();
        host_is_ahead = false;
        is_constructed = false;
    }

    /**
     * Calculates the sizes of the matrix and the subgrids from the rows, cols, subgrids_columns, subgrids_rows and halo_size.
     */
    void calculateSizes() {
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

    /**
     * Constructs the Device Matrix. This function only allocates the memory and does not copy any data.
     * The per-subgrid device buffers are created via the Dispatcher's getBuffer() verb and allocated
     * according to the persistence flags. The host mirror is only allocated on demand.
     * `device_elem` is the runtime device element type (must be in the same family as T: complex host
     * matrices accept Complex32/Complex64, real host matrices Float16/Float32/Float64).
     * @return: ptr to this matrix.
     */
    DeviceMatrix<T>& construct( Dispatcher& dispatcher, Type::uint32 rows, Type::uint32 cols, Type::uint32 subgrids_columns, Type::uint32 subgrids_rows, Type::uint32 halo_size, DSL::VectorType device_elem, const std::string& name, const Type::uint32 num_matrices = 1, BufferPersistence persistence = BufferPersistence::PersistentBoth ) {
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
        // Mark constructed before any allocation so ensureDevice/ensureHost
        // (which guard on is_constructed) can allocate during construction —
        // the device side must exist before the first solver use, otherwise the
        // lazy allocation would run inside CUDA graph capture.
        is_constructed = true;
            PHOENIX::print::trace( "Allocating " + std::to_string( size_in_mb_device ) + " MB for " + std::to_string( num_matrices ) + "x(" + std::to_string( rows ) + "+" + std::to_string( 2 * halo_size ) + ")x(" + std::to_string( cols ) + "+" + std::to_string( 2 * halo_size ) + ")" + " device matrix '" + name + "' with halo " + std::to_string( halo_size ) + " and " + std::to_string( total_num_subgrids ) +
                                                         " total subgrids, persistence " + std::to_string( (int)persistence_ ) + ".", PHOENIX::print::Style::Secondary );
        // One Buffer for all subgrids (see device_buffer_): subgrid blocks are
        // consecutive, each `subgrid_size_with_halo * num_matrices` elements.
        subgrid_bytes_ = (size_t)subgrid_size_with_halo * num_matrices * deviceElemSize();
        device_buffer_ = dispatcher.getBuffer( subgrid_bytes_ * total_num_subgrids, persistence_, name + "_buffer" );

        // The shared full-grid staging buffer is created lazily on first use
        // (fullGridBuffer), keyed by (total size, device element type).

        // persistent_device: allocate the device side now. persistent_host:
        // allocate the host mirror now (the mirror is otherwise created on demand).
        if ( persistence_ == BufferPersistence::PersistentDevice || persistence_ == BufferPersistence::PersistentBoth )
            ensureDevice();
        if ( persistence_ == BufferPersistence::PersistentHost || persistence_ == BufferPersistence::PersistentBoth )
            ensureHost();

        host_is_ahead = false;
        invalidateMirrors();
        return *this;
    }

    /**
     * Fill Matrix with set value. From host-side only.
     * If the matrix is also on the device, synchronize the data.
     */
    DeviceMatrix<T>& fill( T value, Type::uint32 matrix = 0 ) {
        ensureHost();
        std::fill( host_data.begin() + matrix * total_size_host, host_data.begin() + ( matrix + 1 ) * total_size_host, value );
        hostToDeviceSync( matrix );
        return *this;
    }

    /**
     * Zero the whole device allocation (every subgrid, including the halo
     * padding). Device-side only: no host mirror is touched or allocated. Used
     * by "Reset to Initial" to guarantee no stale values (e.g. inf/NaN left by
     * a crashed run) survive in any matrix or buffer.
     */
    void zeroDevice() {
        if ( not is_constructed or !device_buffer_ )
            return;
        ensureDevice();
        device_buffer_->zeroDevice();
    }

    /**
     * Synchronize the Host and Device matrices and copies to host data to the device data.
     * This functions usually doesn't have to be called manually by the user. Instead, is called automatically
     * depending on which access methods are called by the user.
     * This function ALWAYS syncronizes all num_matrices individual matrices.
     * `keep_host` overrides the persistent_host flag: when false the host
     * mirror is freed after the sync (created on demand on the next access).
     */
    DeviceMatrix<T>& hostToDeviceSync( PHOENIX::Type::uint32 matrix = 0 ) {
        if ( not is_constructed or num_matrices == 0 )
            return *this;
        PHOENIX::print::trace( "Host to Device Sync for matrix '" + name + "' (" + std::to_string( matrix ) + ").", PHOENIX::print::Style::Secondary );
        syncHostToDevice( matrix );
        if ( not persistentHost() ) freeHost();
        return *this;
    }

    /**
     * @brief host -> device sync that keeps the host mirror when @p keep_host.
     * @param matrix     index of the chained matrix to sync.
     * @param keep_host  when true the host mirror is retained after the sync.
     */
    DeviceMatrix<T>& hostToDeviceSync( PHOENIX::Type::uint32 matrix, bool keep_host ) {
        if ( not is_constructed or num_matrices == 0 )
            return *this;
        PHOENIX::print::trace( "Host to Device Sync for matrix '" + name + "' (" + std::to_string( matrix ) + ", keep_host=" + std::to_string( keep_host ) + ").", PHOENIX::print::Style::Secondary );
        syncHostToDevice( matrix );
        if ( not keep_host ) freeHost();
        return *this;
    }

    /**
     * Synchronize the Host and Device matrices and copies the device data to the host.
     * This functions usually doesn't have to be called manually by the user. Instead, is called automatically
     * depending on which access methods are called by the user.
     * `keep_host` overrides the persistent_host flag: when false the host
     * mirror is freed after the sync (created on demand on the next access).
     */
    DeviceMatrix<T>& deviceToHostSync( PHOENIX::Type::uint32 matrix = 0 ) {
        if ( not is_constructed or num_matrices == 0 )
            return *this;
        PHOENIX::print::trace( "Device to Host Sync for matrix '" + name + "'.", PHOENIX::print::Style::Secondary );
        syncDeviceToHost( matrix );
        if ( not persistentHost() ) freeHost();
        return *this;
    }

    /**
     * @brief device -> host sync that keeps the host mirror when @p keep_host.
     * @param matrix     index of the chained matrix to sync.
     * @param keep_host  when true the host mirror is retained after the sync.
     */
    DeviceMatrix<T>& deviceToHostSync( PHOENIX::Type::uint32 matrix, bool keep_host ) {
        if ( not is_constructed or num_matrices == 0 )
            return *this;
        PHOENIX::print::trace( "Device to Host Sync for matrix '" + name + "' (keep_host=" + std::to_string( keep_host ) + ").", PHOENIX::print::Style::Secondary );
        syncDeviceToHost( matrix );
        if ( not keep_host ) freeHost();
        return *this;
    }

    /** @brief Debug helper: print the first rows of the first subgrid. */
    void print() {
        if ( not is_constructed or !device_buffer_ ) return;
        ensureDevice();
        syncDeviceToHost( 0 );
        const size_t nrows = std::min<size_t>( subgrid_rows_with_halo, 10 );
        for ( size_t i = 0; i < nrows; i++ ) {
            std::ostringstream row;
            for ( size_t j = 0; j < subgrid_cols_with_halo; j++ ) {
                if ( i * subgrid_cols_with_halo + j >= total_size_host ) break;
                row << host_data[i * subgrid_cols_with_halo + j] << " ";
            }
            PHOENIX::print::debug( row.str() );
        }
    }
    /**
     * @brief Debug helper: write every device subgrid to a text file.
     * @param path  output directory / filename prefix.
     * @param fp    extra filename component inserted before the extension.
     */
    void dumpToFile( std::string path, std::string fp ) {
        if ( not is_constructed or !device_buffer_ ) return;
        ensureDevice();
        const size_t n = subgrid_size_with_halo;
        Type::host_vector<unsigned char> staging( n * deviceElemSize() );
        Type::host_vector<T> tmp( n );
        for ( int r = 0; r < (int)subgrids_rows; r++ ) {
            for ( int c = 0; c < (int)subgrids_columns; c++ ) {
                const int sg = r * subgrids_columns + c;
                device_buffer_->copyOut( size_t( sg ) * subgrid_bytes_, staging.size(), staging.data() );
                convertDeviceToHost( staging.data(), tmp.data(), n );
                std::ofstream file;
                file.open( path + std::to_string( r ) + std::string( "_" ) + std::to_string( c ) + std::string( "_" ) + fp + std::string( ".txt" ) );
                for ( int i = 0; i < (int)subgrid_rows_with_halo; i++ ) {
                    for ( int j = 0; j < (int)subgrid_cols_with_halo; j++ ) {
                        T v = tmp[i * subgrid_cols_with_halo + j];
                        file << Math::real( v ) << " ";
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

    /**
     * @brief The runtime device element type of this matrix's device buffers.
     *
     * Used by the dispatcher for halo-sync / reduction kernel variant selection.
     * @return the device element type.
     */
    DSL::VectorType deviceElemType() const {
        return device_elem_;
    }

    /**
     * @brief The runtime device element size in bytes of this matrix's device
     *        buffers.
     *
     * The JIT binding sites use it to tag SlangBuffers with the actual element
     * size (the arglist cross-check then verifies kernel-expected type == buffer
     * type).
     * @return the device element size in bytes.
     */
    size_t deviceElemSize() const {
        return DSL::vectorTypeSize( device_elem_ );
    }

    /**
     * @brief Build a DSL binding for @p ptr (one of this matrix's device
     *        pointers) with the actual element size attached for the arglist
     *        cross-check.
     *
     * A null @p ptr means the matrix is not constructed / has no device side:
     * the binding is a never-read placeholder for a kernel whose feature flag is
     * off (the DSL emitter still declares every metadata binding, resolved at
     * the run ceiling), and the default element type of an unconstructed matrix
     * is meaningless — leave it untagged so the arglist cross-check is skipped.
     * Real buffers always carry the tag.
     *
     * @param ptr    the device pointer (may be null).
     * @param count  the element count.
     * @return       the tagged binding.
     */
    DSL::SlangBuffer binding( void* ptr, size_t count ) const {
        if ( !ptr ) return { ptr, count };
        return { ptr, count, deviceElemSize() };
    }

    /**
     * @brief Build the matrix's own subgrid layout for the halo transfer verbs.
     *
     * The matrix geometry may differ from the solver's (e.g. the 1x1 / halo-0
     * fft display matrices), so the verbs must receive it explicitly.
     * @return the matrix's halo transfer geometry.
     */
    inline HaloTransferGeometry haloTransferGeometry() const {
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

    /**
     * @brief Gather the subgrids of @p matrix into an external full-grid device
     *        buffer of deviceElemSize()*total_size_host bytes (one matrix's
     *        worth).
     * @param out     destination full-grid device buffer.
     * @param matrix  index of the chained matrix to gather.
     * @param stream  optional stream to run the copy on.
     */
    DeviceMatrix<T>& toFull( void* out, PHOENIX::Type::uint32 matrix = 0, PHOENIX::StreamHandle stream = nullptr ) {
        if ( not is_constructed )
            return *this;
        ensureDevice();
        auto dev_ptrs = getSubgridDevicePtrs( matrix );
        PHOENIX::print::trace( "Copying " + std::to_string( subgrids_columns ) + "x" + std::to_string( subgrids_rows ) + " subgrids to full grid buffer for matrix '" + name + "' (" + std::to_string( matrix ) + ")", PHOENIX::print::Style::Secondary );
        dispatcher_->haloToFullGrid( out, dev_ptrs, device_elem_, haloTransferGeometry(), stream );
        return *this;
    }

    /**
     * @brief Gather @p matrix into the shared static full-grid staging buffer.
     *
     * The data inside the respective halos, if they exist, is copied to the full
     * matrix.
     * @param matrix  index of the chained matrix to gather.
     * @param stream  optional stream to run the copy on.
     */
    DeviceMatrix<T>& toFull( PHOENIX::Type::uint32 matrix = 0, PHOENIX::StreamHandle stream = nullptr ) {
        if ( not is_constructed )
            return *this;
        toFull( fullGridBuffer().devicePtr(), matrix, stream );
        return *this;
    }

    /**
     * @brief Scatter an external full-grid device buffer
     *        (deviceElemSize()*total_size_host bytes) into the subgrids of
     *        @p matrix.
     * @param in      source full-grid device buffer.
     * @param matrix  index of the chained matrix to scatter.
     * @param stream  optional stream to run the copy on.
     */
    DeviceMatrix<T>& toSubgrids( void* in, PHOENIX::Type::uint32 matrix = 0, PHOENIX::StreamHandle stream = nullptr ) {
        if ( not is_constructed )
            return *this;
        ensureDevice();
        auto dev_ptrs = getSubgridDevicePtrs( matrix );
        PHOENIX::print::trace( "Copying full grid buffer to subgrids for matrix '" + name + "' (" + std::to_string( matrix ) + ")", PHOENIX::print::Style::Secondary );
        dispatcher_->fullGridToHalos( in, dev_ptrs, device_elem_, haloTransferGeometry(), stream );
        return *this;
    }

    /**
     * @brief Scatter the shared static full-grid staging buffer into the
     *        subgrids of @p matrix.
     *
     * The data within the full matrix is copied to the respective subgrid; the
     * halos remain unsynchronized.
     * @param matrix  index of the chained matrix to scatter.
     * @param stream  optional stream to run the copy on.
     */
    DeviceMatrix<T>& toSubgrids( PHOENIX::Type::uint32 matrix = 0, PHOENIX::StreamHandle stream = nullptr ) {
        if ( not is_constructed )
            return *this;
        toSubgrids( fullGridBuffer().devicePtr(), matrix, stream );
        return *this;
    }

    /**
     * Returns the raw pointer to the device memory. This is used in the Kernels, because they
     * cannot directly work with std::vector.
     * The pointer comes from a cached non-virtual base pointer: allocation and
     * the pointer-table rebuild happen once, not per call.
     * The pointer is type-erased (void*): the device element type is a runtime
     * property (device_elem_), so the JIT bindings reinterpret it by the baked
     * kernel element type.
     */
    inline void* getDevicePtr( Type::uint32 subgrid = 0, Type::uint32 matrix = 0 ) {
        if ( not is_constructed or num_matrices == 0 )
            return nullptr;
        if ( host_is_ahead )
            hostToDeviceSync( matrix );
        if ( device_base_.size() <= subgrid or not device_base_[subgrid] ) {
            ensureDevice();
            // Device still unavailable (shouldn't happen for num_matrices > 0):
            // hand out nullptr instead of indexing an empty pointer table.
            if ( device_base_.size() <= subgrid or not device_base_[subgrid] )
                return nullptr;
        }
        return static_cast<unsigned char*>( device_base_[subgrid] ) + static_cast<size_t>( matrix ) * subgrid_size_with_halo * deviceElemSize();
    }

    /**
     * @brief Release the shared full-grid staging buffers.
     *
     * `device_data_full` is STATIC, so without this it is destroyed at program
     * exit — long after the backend device it was allocated from. On CUDA that
     * merely leaked until teardown; on Vulkan the buffers are freed against a
     * destroyed VMA allocator, which asserts. The solver calls this before it
     * releases the dispatcher.
     */
    static void releaseSharedStaging() {
        device_data_full.clear();
    }

    /**
     * @return a vector of device pointers, one per subgrid, to the base of
     *         `matrix` inside each subgrid buffer.
     */
    inline void** getSubgridDevicePtrs( Type::uint32 matrix = 0 ) {
        if ( not is_constructed or num_matrices == 0 )
            return nullptr;
        ensureDevice();
        if ( matrix >= subgrid_pointers_device.size() || !subgrid_pointers_device[matrix] ) return nullptr;
        // The ADDRESS of the pointer array, for the same reason the entries
        // themselves are addresses (see rebuildSubgridPointers).
        return reinterpret_cast<void**>( subgrid_pointers_device[matrix]->deviceAddress() );
    }

    /**
     * @brief Make the host mirror current for the active state generation,
     *        downloading at most once per generation.
     *
     * The mirror is authoritative while host edits are pending (host_is_ahead);
     * otherwise the device is, and the download happens only when this matrix's
     * cached mirror generation predates the current one. Repeated calls within
     * one batch are cache hits, so many consumers share one copyOut.
     *
     * @param matrix  index of the chained matrix to make current.
     * @return        this matrix, for chaining.
     */
    DeviceMatrix<T>& ensureHostCurrent( Type::uint32 matrix = 0 ) {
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
        // One info summary per generation: report the delta since the last one.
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

    /**
     * Returns the raw pointer to the host memory. The host mirror is created
     * on demand and refreshed through ensureHostCurrent().
     */
    inline T* getHostPtr( Type::uint32 matrix = 0 ) {
        if ( not is_constructed )
            return nullptr;
        ensureHostCurrent( matrix );
        return host_data.data() + matrix * total_size_host;
    }

    /**
     * Returns the host vector. The return type is const because you are not supposed to manipulated
     * the data this way.
     */

    inline const Type::host_vector<T>& getHostVector() {
        ensureHostCurrent();
        return host_data;
    }

    /**
     * Returns the raw pointer to the device memory buffer. To get the correct matrix data,
     * use toFull().fullMatrixPointer().
     */
    void* fullMatrixPointer() {
        if ( not is_constructed )
            return nullptr;
        return fullGridBuffer().devicePtr();
    }

    /**
     * @brief Full-grid staging buffer contents as a HOST vector of T (converted
     *        from the device element type).
     * @param sync    when true, gather the subgrids into the staging buffer first
     *                (toFull(matrix)); otherwise the existing staging contents are
     *                converted.
     * @param matrix  index of the chained matrix to gather.
     * @return        the full-grid host vector.
     */
    Type::host_vector<T> getFullMatrix( bool sync = false, PHOENIX::Type::uint32 matrix = 0 ) {
        Type::host_vector<T> out;
        if ( not is_constructed )
            return out;
        out.resize( total_size_host );
        if ( sync ) {
            toFull( matrix );
        }
        TaggedDeviceBuffer& fb = fullGridBuffer();
        if ( byteCompatibleHostDevice() ) {
            // Through the Buffer, not thrust: fb.devicePtr() is a device
            // ADDRESS, dereferenceable by cudaMemcpy only on CUDA (see
            // syncDeviceToHost). This one feeds the GUI and the file output.
            fb.toHost( out.data(), total_size_host * sizeof( T ) );
        } else {
            Type::host_vector<unsigned char> staging( total_size_host * deviceElemSize() );
            fb.toHost( staging.data() );
            convertDeviceToHost( staging.data(), out.data(), total_size_host );
        }
        return out;
    }

    /**
     * @brief Direct access to the host mirror (no implicit device sync).
     *
     * The GUI reads display matrices through this under the display mutex after
     * the solver thread called syncDisplayMatrices(). Creates the mirror on
     * demand.
     * @return the mutable host mirror.
     */
    Type::host_vector<T>& getHostData() {
        ensureHost();
        return host_data;
    }
    /** @return the host mirror without creating it on demand. */
    const Type::host_vector<T>& getHostData() const {
        return host_data;
    }

    /**
     * Refresh the display aggregate: pulls EVERY chained sub-matrix down from
     * the device and sums them into `display_data`.
     *
     * The envelope matrices (pulse/pump/potential) carry one full grid per
     * temporal group, so group 0 alone is not the envelope — a two-group pulse
     * displayed as group 0 shows exactly one of its two spots. Summing the
     * groups gives the spatial envelope the envelope editor draws.
     *
     * Called from the solver thread (syncDisplayMatrices) under the display
     * lock; the GUI then reads getDisplayData() under the same lock.
     */
    DeviceMatrix<T>& syncDisplayAggregate() {
        if ( not is_constructed or num_matrices == 0 )
            return *this;
        if ( num_matrices == 1 )
            return ensureHostCurrent( 0 );
        const std::uint64_t gen = currentGeneration();
        // Pending host edits supersede the device; otherwise re-sum only when a
        // group's mirror is stale for this generation.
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

    /**
     * The host data the GUI should display: the summed groups for a multi-group
     * matrix, the plain host mirror otherwise. Falls back to the host mirror if
     * syncDisplayAggregate() has not run yet.
     */
    const Type::host_vector<T>& getDisplayData() {
        if ( num_matrices > 1 and not display_data.empty() )
            return display_data;
        ensureHost();
        return host_data;
    }

    /** @brief Persistence accessor used as the default `keep_host` for the syncs.
     *  @return true when the host mirror persists. */
    bool persistentHost() const {
        return persistence_ == BufferPersistence::PersistentHost || persistence_ == BufferPersistence::PersistentBoth;
    }
    /** @return true when the device side persists. */
    bool persistentDevice() const {
        return persistence_ == BufferPersistence::PersistentDevice || persistence_ == BufferPersistence::PersistentBoth;
    }

    /**
     * @brief Swap this matrix's contents with @p other.
     *
     * The static full-grid staging map is deliberately not swapped.
     * @param other  the matrix to swap with.
     */
    void swap( DeviceMatrix& other ) noexcept {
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

    // Transformations on device data, applied over the HOST mirror (pushed to
    // the device after the transform), so they are device-precision agnostic:
    // the sync step converts at the matrix boundary.

    /**
     * Transforms the data in the matrix using a lambda function. The transform
     * runs over the host mirror (pulled from the device if it is ahead), then
     * the result is pushed back to the device.
     * @param func: Lambda function that takes a T and returns a T.
     */
    template <typename Func>
    DeviceMatrix<T>& transform( Func func, size_t matrix = 0 ) {
        ensureHostCurrent( (Type::uint32)matrix );
        T* slice = host_data.data() + matrix * total_size_host;
        std::transform( slice, slice + total_size_host, slice, func );
        hostToDeviceSync( (Type::uint32)matrix, /*keep_host=*/true );
        return *this;
    }

    /**
     * Reduces the device data in the matrix to the sum of |element|^2 over all
     * subgrids (two-pass block reduction via the Dispatcher). Only the INTERIOR
     * of each subgrid is counted: the halo rings hold copies of neighbouring
     * interiors, so a halo-inclusive reduction would double-count them whenever
     * subgrids > 1. Does not change the device data.
     * @return: Type::real - The sum of |element|^2 of the matrix.
     */
    Type::real norm( size_t matrix = 0 ) {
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

    /**
     * Calculates the minimum and maximum magnitudes (sqrt of min/max |element|^2)
     * of the device data in the matrix (two-pass block reduction via the
     * Dispatcher). Interior-only per subgrid (halos are duplicates of interiors,
     * so this is identical to the halo-inclusive result). Does not change the
     * device data.
     * @return: std::tuple<T, T> - The minimum and maximum magnitudes.
     */
    std::tuple<T, T> extrema( size_t matrix = 0 ) {
        const auto [lo, hi] = minmax( KernelRuntime::ReduceMap::Abs2, matrix );
        return std::make_tuple( T( Math::sqrt( lo ) ), T( Math::sqrt( hi ) ) );
    }

    /**
     * @brief Raw {min, max} of the selected reduce map over the matrix interior.
     *
     * Interior-only per subgrid (halos duplicate interiors). The map selects the
     * reduced scalar: Abs2 (|element|^2, the default), Abs (|element|), Re or Im
     * (a real element's Im is 0). Not meaningful for Sum.
     */
    std::pair<Type::real, Type::real> minmax( KernelRuntime::ReduceMap map, size_t matrix = 0 ) {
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

    /**
     * @brief Mean magnitude (sum |element| / interior cell count) over the matrix.
     *        Returns 0 for an unconstructed/empty matrix.
     */
    Type::real meanAbs( size_t matrix = 0 ) {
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

    /**
     * @brief The fused matrix stats set, computed with ONE reduction pair + ONE
     *        readback per subgrid (E1 D-E1-3). Interior-only per subgrid (halos
     *        duplicate interiors, so this is identical to halo-inclusive).
     *
     * @param matrix  which chained matrix/group to reduce.
     * @return        {abs2 min/max, Re min/max, Im min/max, sum|z|}; sentinels
     *                for an unconstructed/empty matrix.
     */
    Reduce::Stats stats( size_t matrix = 0 ) {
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

    /** @brief Whether the active backend offers the fused stats reduction. */
    bool supportsStats() const {
        return dispatcher_ != nullptr && dispatcher_->supportsFusedStats();
    }

    /** @brief Number of interior cells (rows*cols); 0 when unconstructed. */
    Type::uint32 cellCount() const {
        return is_constructed ? rows * cols : 0;
    }

    /**
     * @brief Extract many compact regions from the full grid with ONE gather and
     *        ONE readback.
     *
     * Gathers the subgrids into the full-grid staging buffer once, launches the
     * gather kernel for every requested region into a single backend staging
     * buffer, and copies the whole batch to the host in one transfer. That is
     * what makes a tick's cost independent of tracker count: a point is a 1x1
     * region, a row/column cut a 1-wide region, and sx/sy decimate.
     *
     * A batch must stay within one chained matrix because it shares one
     * full-grid staging buffer.
     *
     * @param regions  the regions to read, in this matrix's global coordinates.
     * @param matrix   which chained matrix/group to read.
     * @return one host vector per region, in order; empty when the matrix is
     *         unconstructed or the batch is invalid.
     */
    std::vector<Type::host_vector<T>> extractRegions( const std::vector<BatchRegion>& regions, size_t matrix = 0 ) {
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
        if ( gather_host_bytes_.empty() ) return out; // invalid batch: nothing to convert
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

    /**
     * @brief Extract a compact region from the full grid, on device.
     *
     * One-element convenience over extractRegions(); see there for the region
     * semantics (point = w=h=1, cut = a thin region, sx/sy decimate).
     *
     * @param x0/y0  global origin (column/row) of the region.
     * @param w/h    output extent (in sampled points).
     * @param sx/sy  global sample strides (1 = every element).
     * @return the compact host vector (row-major, w wide), empty on failure.
     */
    Type::host_vector<T> extractRegion( Type::uint32 x0, Type::uint32 y0, Type::uint32 w, Type::uint32 h,
                                        Type::uint32 sx = 1, Type::uint32 sy = 1, size_t matrix = 0 ) {
        std::vector<Type::host_vector<T>> v = extractRegions( { BatchRegion{ x0, y0, w, h, sx, sy } }, matrix );
        if ( v.empty() ) return {};
        return std::move( v.front() );
    }

    /**
     * @brief Extract many single elements from one matrix in ONE batched gather.
     * @param coords  global (col,row) pairs.
     * @param out     receives one value per coordinate.
     * @return false when any coordinate is out of range (nothing is written).
     */
    bool extractPoints( const std::vector<std::pair<Type::uint32, Type::uint32>>& coords,
                        std::vector<T>& out, size_t matrix = 0 ) {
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

    /** @brief Extract a single element by global (col,row). Returns false when out of range. */
    bool extractPoint( Type::uint32 col, Type::uint32 row, T& out, size_t matrix = 0 ) {
        if ( col >= cols or row >= rows ) return false;
        std::vector<T> v;
        if ( !extractPoints( { { col, row } }, v, matrix ) or v.empty() ) return false;
        out = v[0];
        return true;
    }

    /**
     * @brief Extract many rows/columns from one matrix in ONE batched gather.
     * @param slices  (axis,index) pairs: axis 0 = fixed column, axis 1 = fixed row.
     * @param out     one host vector per slice, in increasing index order.
     * @return false when any slice is out of range (nothing is written).
     */
    bool extractLines( const std::vector<std::pair<int, int>>& slices,
                       std::vector<Type::host_vector<T>>& out, size_t matrix = 0 ) {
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

    /**
     * @brief Extract one row/column (axis 0 = fixed column, axis 1 = fixed row).
     * @return host vector in increasing row (axis 0) / column (axis 1) order.
     */
    Type::host_vector<T> extractLine( int axis, Type::uint32 index, size_t matrix = 0 ) {
        std::vector<Type::host_vector<T>> v;
        if ( !extractLines( { { axis, (int)index } }, v, matrix ) or v.empty() ) return {};
        return std::move( v.front() );
    }

    /**
     * Calculates the sum of the device data in the matrix (two-pass block
     * reduction via the Dispatcher). Interior-only per subgrid (the halo rings
     * are duplicates, so counting them would double-count for subgrids > 1).
     * Does not change the device data.
     * @return: T - The sum of the matrix.
     */
    T sum( size_t matrix = 0 ) {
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
};

} // namespace PHOENIX
