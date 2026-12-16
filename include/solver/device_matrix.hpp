#pragma once

/**
 * @file device_matrix.hpp
 * @brief Subgridded, halo-aware device matrix with a typed host mirror.
 *
 * Backend-neutral: every allocation goes through Dispatcher::getBuffer(), so the
 * same class serves CUDA and Vulkan. The class body declares and documents every
 * member; the non-trivial definitions live in `solver/detail/device_matrix_*.inl`,
 * included at the bottom of this file.
 */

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
 * @brief Subgridded, halo-aware device matrix bridging an NxN host matrix and its
 * halo-padded subgrids.
 *
 * The persistence flags decide what survives a sync: an ephemeral host mirror is
 * freed after a transfer unless keep_host is passed, and an ephemeral device side
 * is allocated on demand.
 * @tparam T Host element type: Type::complex or Type::real.
 * @note The device element type chosen at construct() may differ from T, so syncs
 * convert through a host staging buffer and raw accessors return void*.
 */
template <typename T>
class DeviceMatrix : DeviceMatrixBase {
   private:
    Type::uint32 rows, cols; ///< Rows and columns of the matrix; they may differ.
    Type::uint32 subgrid_rows, subgrid_cols, subgrid_rows_with_halo, subgrid_cols_with_halo; ///< Per-subgrid dimensions, with and without halo.
    Type::uint32 total_size_host; ///< Total host size = rows*cols; used for allocation.
    Type::uint32 total_size_device; ///< Total device size including halo padding.
    Type::uint32 subgrids_columns, subgrids_rows; ///< The number of subgrids the device matrix is composed of.
    Type::uint32 total_num_subgrids;     ///< = subgrids_columns * subgrids_rows
    Type::uint32 subgrid_size;           ///< = subgrid_rows * subgrid_cols
    Type::uint32 subgrid_size_with_halo; ///< = subgrid_rows_with_halo * subgrid_cols_with_halo
    Type::uint32 halo_size; ///< The size of the halo around each subgrid.
    Type::uint32 num_matrices; ///< The number of chained matrices inside this buffer.
    std::string name; ///< Name of the matrix; mostly used for debugging.

    BufferPersistence persistence_ = BufferPersistence::PersistentBoth; ///< Persistence flags. At least one of host/device must persist.

    Dispatcher* dispatcher_ = nullptr; ///< The dispatcher this matrix was constructed with; provides the reduction verbs. Set in construct(); never null for constructed matrices (nullptr-guarded via is_constructed in the reduction methods).

    DSL::VectorType device_elem_ = std::is_same_v<T, Type::complex> ? DSL::VectorType::Complex64 : DSL::VectorType::Float64; ///< Device element type: the per-run device precision ceiling converted into a concrete DSL::VectorType for this matrix's family. Set (and validated against T) in construct().

    std::unique_ptr<Buffer> device_buffer_; ///< Device side: ONE Buffer holding every subgrid's `num_matrices` chained matrices, subgrid blocks laid out consecutively. A single allocation per matrix (rather than one per subgrid) keeps the whole wavefunction in one contiguous region — better TLB/L2 locality for the cross-subgrid halo kernels — and removes total_num_subgrids allocations per matrix. Each subgrid block is `subgrid_size_with_halo * num_matrices` device elements; device_base_[i] caches its base. Created via the Dispatcher's getBuffer() verb; allocation is lazy (transient device side).
    size_t subgrid_bytes_ = 0; ///< bytes per subgrid block (all matrices)
    std::vector<unsigned char> gather_host_bytes_; ///< Host-side staging for the batched sample gather: extractRegions() fills it with the raw device bytes of every requested region in one readback, then converts each region out of it. Reused across ticks (resize, not append), so a steady tick does not allocate.

    std::vector<GatherRequest> gather_requests_; ///< Reusable request scratch for extractRegions(): the planner assigns the byte offsets in place, so no per-tick copy of the request list is needed.
    std::vector<void*> device_base_; ///< Cached raw device base pointers per subgrid (set by rebuildSubgridPointers, nulled by freeDevice). Used by getDevicePtr — no virtual dispatch in the hot path. Invalidated when the device side is freed.
    std::vector<std::unique_ptr<Buffer>> subgrid_pointers_device; ///< Per-matrix device array of the per-subgrid base ADDRESSES, which the halo kernels take as their `& matrix*` pointer-array parameter. Backend Buffers rather than raw device allocations: this array is bound to a kernel, so it has to be allocated by the ACTIVE backend. A CUDA allocation whose address is handed to a Vulkan shader names memory that backend knows nothing about.
    Type::host_vector<T> host_data; ///< Host mirror (Type::host_vector is std::vector). Allocated on demand: persistent_host matrices keep it, transient matrices allocate it for a transfer and free it afterwards.

    Type::host_vector<T> display_data; ///< Display aggregate: matrices that chain several sub-matrices (the envelope group matrices — pulse/pump/potential hold one grid per temporal group) have no single grid that represents "the envelope". The GUI must not just look at group 0, so syncDisplayAggregate() sums the groups into this mirror and getDisplayData() hands it out. Empty (and unused) whenever num_matrices == 1.

    /**
     * @brief Key of the shared static full-grid staging buffer: total size (in device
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
         * @param[in] o [const FullGridKey&] the other key.
         * @return [bool] true when this key precedes @p o.
         */
        bool operator<( const FullGridKey& o ) const {
            if ( size != o.size ) return size < o.size;
            return static_cast<int>( elem ) < static_cast<int>( o.elem );
        }
    };
    inline static std::map<FullGridKey, std::unique_ptr<TaggedDeviceBuffer>> device_data_full; ///< Static buffer for the full size device matrix. This is used when the full grid is required on the device, for example when doing a FFT or when synchronizing the device with the host matrices. A map allows for multiple sizes of matrices. Shared across all matrices of the same size.

    double size_in_mb_host = 0;   ///< size of this matrix's host mirror in MB
    double size_in_mb_device = 0; ///< size of this matrix's device allocation in MB

    bool host_allocated_ = false; ///< Whether the corresponding mirror is currently allocated (drives the global memory accounting; the host mirror may be empty while transient).
    bool device_allocated_ = false; ///< Whether the device buffer is currently allocated (drives the global memory accounting; the buffer itself is created in construct()).

    bool host_is_ahead = false; ///< Transfer direction for the host mirror: true when host edits have not been uploaded yet, so a device-side read must push the mirror first. Set by host mutations, cleared by any host->device transfer. A device->host transfer leaves it false: the device stays authoritative and the mirror is only a cache.

    HostMirrorSync host_sync_; ///< Generation bookkeeping for the host mirror (per chained matrix) and the display aggregate. Reset to HostMirrorSync::kNeverSynced on construct / host mutation so the first ensureHostCurrent() always downloads.

    bool is_constructed = false; ///< True once construct() has set the geometry and allocated the buffers.

    /**
     * @brief Reads the process-wide device-state generation.
     * @return [std::uint64_t] the current device-state generation.
     */
    static std::uint64_t currentGeneration() {
        return DeviceMatrixBase::state_generation.load( std::memory_order_relaxed );
    }

    /**
     * @brief Invalidate every cached mirror generation.
     */
    void invalidateMirrors() {
        host_sync_.reset( num_matrices );
    }

    /**
     * @brief Lazily allocate the zero-filled host mirror and account the memory.
     */
    void ensureHost();

    /**
     * @brief Mark the host mirror allocated and update the memory accounting.
     */
    void markHostAllocated();

    /**
     * @brief Release the host mirror and update the memory accounting.
     */
    void freeHost();

    /**
     * @brief Lazily allocate the device side of every subgrid buffer.
     *
     * The allocation is zero-filled and the subgrid pointer table + the raw
     * pointer cache are rebuilt.
     */
    void ensureDevice();

    /**
     * @brief Release the device side and update the memory accounting.
     */
    void freeDevice();

    /**
     * @brief Rebuild the subgrid pointer table and raw pointer cache.
     *
     * Pointers are NOT copied across instances: each instance needs its own
     * table pointing into its own device buffers.
     * Stores the ADDRESS of each allocation, not devicePtr(): on a backend without
     * a flat address space devicePtr() is null while the address is what
     * identifies the allocation to a kernel, which is what lets one matrix layer
     * serve both backends. The table is staged on the host and uploaded once per
     * matrix, because a device buffer cannot be written element by element.
     */
    void rebuildSubgridPointers();

    /**
     * @brief Looks up / lazily creates the shared full-grid staging buffer for
     *        (total_size_host, device_elem_).
     *
     * The buffer holds ONE matrix's worth of device elements; the sync paths
     * stage one matrix at a time at byte offset 0.
     * @throws std::runtime_error When the matrix has no dispatcher yet (not constructed).
     * @return [TaggedDeviceBuffer&] the shared staging buffer.
     */
    TaggedDeviceBuffer& fullGridBuffer();

    /**
     * @brief True when the host element T and the device element have the same
     *        byte layout, so syncs can skip the conversion staging.
     * @return [bool] true when deviceElemSize() equals sizeof( T ).
     */
    bool byteCompatibleHostDevice() const {
        return deviceElemSize() == sizeof( T );
    }

    /**
     * @brief Host mirror -> device byte buffer (n DEVICE elements at @p dst).
     *
     * Dispatched on device_elem_; converts (demotes) from T when the sizes
     * differ.
     * @param[in] src [const T*] Host elements to convert.
     * @param[in,out] dst [void*] Receives @p n elements of the device element type.
     * @param[in] n [size_t] Number of elements to convert.
     * @throws std::invalid_argument When device_elem_ is not in T's family.
     */
    void convertHostToDevice( const T* src, void* dst, size_t n ) const;

    /**
     * @brief Device byte buffer (n DEVICE elements at @p src) -> host mirror.
     *
     * Dispatched on device_elem_; converts (widens) to T when the sizes differ.
     * @param[in] src [const void*] @p n elements of the device element type.
     * @param[in,out] dst [T*] Receives the converted host elements.
     * @param[in] n [size_t] Number of elements to convert.
     * @throws std::invalid_argument When device_elem_ is not in T's family.
     */
    void convertDeviceToHost( const void* src, T* dst, size_t n ) const;

    /**
     * @brief device -> host copy without the freeing step.
     *
     * Used by the host accessors, which must keep the mirror alive for the
     * returned pointer/reference.
     * Copies go through the Buffer rather than a raw pointer: device_base_ holds a
     * device ADDRESS, usable as a pointer only under CUDA, while a cudaMemcpy of a
     * Vulkan VkDeviceAddress fails with cudaErrorInvalidValue. The direct path is
     * reachable only when the host and device element sizes match, i.e.
     * --precision fp64.
     * @param[in] matrix [Type::uint32] Index of the chained matrix to download.
     */
    void syncDeviceToHost( Type::uint32 matrix = 0 );

    /**
     * @brief host -> device copy without the freeing step.
     * @param[in] matrix [Type::uint32] Index of the chained matrix to upload.
     */
    void syncHostToDevice( Type::uint32 matrix = 0 );

   public:
    /**
     * @brief Construct an unconstructed, unnamed matrix.
     */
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
    /**
     * @brief Non-copyable: owns Buffer allocations (and the subgrid pointer
     *        table), so copying would duplicate GPU memory and accounting.
     * @return [DeviceMatrix&] Never returns; the operator is deleted.
     */
    DeviceMatrix& operator=( const DeviceMatrix& ) = delete;
    /**
     * @brief Move-only: transfers ownership of the device allocations.
     * @param[in] other [DeviceMatrix&&] The matrix to move from.
     */
    DeviceMatrix( DeviceMatrix&& other ) noexcept = default;
    /**
     * @brief Move-only: transfers ownership of the device allocations.
     * @param[in] other [DeviceMatrix&&] The matrix to move from.
     * @return [DeviceMatrix&] This matrix.
     */
    DeviceMatrix& operator=( DeviceMatrix&& other ) noexcept = default;

    /**
     * @brief Destructor; releases both the host and the device side.
     */
    ~DeviceMatrix();

    /**
     * @brief Reads the name given at construct().
     * @return [std::string] The name of this matrix.
     */
    std::string getName() const {
        return name;
    }

    /**
     * @brief Reads the chained-matrix count.
     * @return [Type::uint32] The number of chained matrices (envelope groups) in this buffer.
     */
    Type::uint32 matrixCount() const {
        return num_matrices;
    }

    /**
     * @brief Sets the host data of this matrix to the input.
     * @param[in] data [const Type::host_vector<T>&] Source vector; it must have T's element type.
     * @return [DeviceMatrix<T>&] This matrix, for chaining.
     */
    DeviceMatrix<T>& setTo( const Type::host_vector<T>& data );

    /**
     * @brief Overwrite the matrix from a host buffer and upload it.
     *
     * The path for restoring snapshots and initial conditions: the source of truth lives in RAM,
     * so no device -> device copy and no shared staging buffer is involved.
     * @param[in] data [const Type::host_vector<T>&] Host buffer of exactly N_c*N_r*num_matrices elements.
     * @return [DeviceMatrix<T>&] This matrix, for chaining.
     */
    DeviceMatrix<T>& setFromHost( const Type::host_vector<T>& data ) {
        setTo( data );
        return hostToDeviceSync();
    }

    /**
     * @brief Derive the matrix and subgrid sizes from the rows, cols, layout and halo.
     */
    void calculateSizes();

    /**
     * @brief Allocate the matrix storage; no data is copied.
     *
     * The per-subgrid device buffers are created via the Dispatcher's getBuffer() verb and
     * allocated according to the persistence flags; the host mirror is allocated on demand.
     * `is_constructed` is set before any allocation so ensureDevice()/ensureHost() may run
     * during construction: the device side must exist before the first solver use, or the lazy
     * allocation would happen inside CUDA graph capture, where it is illegal.
     * @param[in,out] dispatcher [Dispatcher&] The backend that owns the allocations.
     * @param[in] rows [Type::uint32] Number of rows of the host matrix.
     * @param[in] cols [Type::uint32] Number of columns of the host matrix.
     * @param[in] subgrids_columns [Type::uint32] Number of subgrids along the column axis.
     * @param[in] subgrids_rows [Type::uint32] Number of subgrids along the row axis.
     * @param[in] halo_size [Type::uint32] Halo depth around each subgrid, in cells.
     * @param[in] device_elem [DSL::VectorType] The runtime device element type; it must share T's family.
     * @param[in] name [const std::string&] Name used in diagnostics and buffer labels.
     * @param[in] num_matrices [const Type::uint32] Number of chained matrices held in the buffer.
     * @param[in] persistence [BufferPersistence] Which sides (host/device) persist across syncs.
     * @throws std::invalid_argument When @p device_elem is not in T's family.
     * @return [DeviceMatrix<T>&] This matrix, for chaining.
     */
    DeviceMatrix<T>& construct( Dispatcher& dispatcher, Type::uint32 rows, Type::uint32 cols, Type::uint32 subgrids_columns, Type::uint32 subgrids_rows, Type::uint32 halo_size, DSL::VectorType device_elem, const std::string& name, const Type::uint32 num_matrices = 1, BufferPersistence persistence = BufferPersistence::PersistentBoth );

    /**
     * @brief Zero the whole device allocation (every subgrid, including the halo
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
     * @brief Upload the host mirrors to the device, then free them unless they persist.
     *
     * Called automatically by the accessors, so user code rarely needs it directly.
     * @param[in] matrix [PHOENIX::Type::uint32] Which chained matrix/group to sync.
     * @return [DeviceMatrix<T>&] This matrix, for chaining.
     */
    DeviceMatrix<T>& hostToDeviceSync( PHOENIX::Type::uint32 matrix = 0 );

    /**
     * @brief host -> device sync that keeps the host mirror when @p keep_host.
     * @param[in] matrix [PHOENIX::Type::uint32] index of the chained matrix to sync.
     * @param[in] keep_host [bool] when true the host mirror is retained after the sync.
     * @return [DeviceMatrix<T>&] This matrix, for chaining.
     */
    DeviceMatrix<T>& hostToDeviceSync( PHOENIX::Type::uint32 matrix, bool keep_host );

    /**
     * @brief device -> host sync that keeps the host mirror when @p keep_host.
     * @param[in] matrix [PHOENIX::Type::uint32] index of the chained matrix to sync.
     * @param[in] keep_host [bool] when true the host mirror is retained after the sync.
     * @return [DeviceMatrix<T>&] This matrix, for chaining.
     */
    DeviceMatrix<T>& deviceToHostSync( PHOENIX::Type::uint32 matrix, bool keep_host );

    /**
     * @brief Reads the host size of one chained matrix.
     * @return [Type::uint32] The total host size of one chained matrix.
     */
    inline Type::uint32 getTotalSize() const {
        return total_size_host;
    }

    /**
     * @brief The runtime device element type of this matrix's device buffers.
     *
     * Used by the dispatcher for halo-sync / reduction kernel variant selection.
     * @return [DSL::VectorType] the device element type.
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
     * @return [size_t] the device element size in bytes.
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
     * @param[in,out] ptr [void*] the device pointer (may be null).
     * @param[in] count [size_t] the element count.
     * @return [DSL::SlangBuffer] the tagged binding.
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
     * @return [HaloTransferGeometry] the matrix's halo transfer geometry.
     */
    inline HaloTransferGeometry haloTransferGeometry() const;

    /**
     * @brief Gather the subgrids of @p matrix into an external full-grid device
     *        buffer of deviceElemSize()*total_size_host bytes (one matrix's
     *        worth).
     * @param[in,out] out [void*] destination full-grid device buffer.
     * @param[in] matrix [PHOENIX::Type::uint32] index of the chained matrix to gather.
     * @param[in] stream [PHOENIX::StreamHandle] optional stream to run the copy on.
     * @return [DeviceMatrix<T>&] This matrix, for chaining.
     */
    DeviceMatrix<T>& toFull( void* out, PHOENIX::Type::uint32 matrix = 0, PHOENIX::StreamHandle stream = nullptr );

    /**
     * @brief Gather @p matrix into the shared static full-grid staging buffer.
     *
     * The data inside the respective halos, if they exist, is copied to the full
     * matrix.
     * @param[in] matrix [PHOENIX::Type::uint32] index of the chained matrix to gather.
     * @param[in] stream [PHOENIX::StreamHandle] optional stream to run the copy on.
     * @return [DeviceMatrix<T>&] This matrix, for chaining.
     */
    DeviceMatrix<T>& toFull( PHOENIX::Type::uint32 matrix = 0, PHOENIX::StreamHandle stream = nullptr );

    /**
     * @brief Scatter an external full-grid device buffer
     *        (deviceElemSize()*total_size_host bytes) into the subgrids of
     *        @p matrix.
     * @param[in,out] in [void*] source full-grid device buffer.
     * @param[in] matrix [PHOENIX::Type::uint32] index of the chained matrix to scatter.
     * @param[in] stream [PHOENIX::StreamHandle] optional stream to run the copy on.
     * @return [DeviceMatrix<T>&] This matrix, for chaining.
     */
    DeviceMatrix<T>& toSubgrids( void* in, PHOENIX::Type::uint32 matrix = 0, PHOENIX::StreamHandle stream = nullptr );

    /**
     * @brief Scatter the shared static full-grid staging buffer into the
     *        subgrids of @p matrix.
     *
     * The data within the full matrix is copied to the respective subgrid; the
     * halos remain unsynchronized.
     * @param[in] matrix [PHOENIX::Type::uint32] index of the chained matrix to scatter.
     * @param[in] stream [PHOENIX::StreamHandle] optional stream to run the copy on.
     * @return [DeviceMatrix<T>&] This matrix, for chaining.
     */
    DeviceMatrix<T>& toSubgrids( PHOENIX::Type::uint32 matrix = 0, PHOENIX::StreamHandle stream = nullptr );

    /**
     * @brief The raw pointer to a subgrid's device memory, for kernel bindings.
     * @param[in] subgrid [Type::uint32] The subgrid index.
     * @param[in] matrix [Type::uint32] The chained matrix (envelope group) index.
     * @return [void*] The type-erased pointer, or nullptr when unallocated.
     * @note The pointer comes from a cached base, so the hot path never dispatches virtually.
     */
    inline void* getDevicePtr( Type::uint32 subgrid = 0, Type::uint32 matrix = 0 );

    /**
     * @brief Release the shared full-grid staging buffers.
     * @note `device_data_full` is static, so without this it would be destroyed at program exit,
     * long after the backend device it was allocated from. The solver calls this before it
     * releases the dispatcher.
     */
    static void releaseSharedStaging() {
        device_data_full.clear();
    }

    /**
     * @brief The device array of per-subgrid base addresses for one chained matrix.
     * @param[in] matrix [Type::uint32] Which chained matrix/group to address.
     * @return [void**] a vector of device pointers, one per subgrid, to the base of
     *         `matrix` inside each subgrid buffer; nullptr when unconstructed.
     */
    inline void** getSubgridDevicePtrs( Type::uint32 matrix = 0 );

    /**
     * @brief Make the host mirror current for the active state generation.
     * @param[in] matrix [Type::uint32] Index of the chained matrix to make current.
     * @return [DeviceMatrix<T>&] This matrix, for chaining.
     * @note The mirror is authoritative while host edits are pending; otherwise the device is,
     * and repeated calls within one batch are cache hits that share one copyOut.
     */
    DeviceMatrix<T>& ensureHostCurrent( Type::uint32 matrix = 0 );

    /**
     * @brief The raw host pointer of a chained matrix, creating and refreshing the mirror.
     * @param[in] matrix [Type::uint32] Which chained matrix/group to address.
     * @return [T*] Pointer to the first element of the matrix, or nullptr when unconstructed.
     */
    inline T* getHostPtr( Type::uint32 matrix = 0 ) {
        if ( not is_constructed )
            return nullptr;
        ensureHostCurrent( matrix );
        return host_data.data() + matrix * total_size_host;
    }

    /**
     * @brief The whole host mirror, refreshed for chained matrix 0.
     * @return [const Type::host_vector<T>&] the host mirror, refreshed; const because callers must not mutate it.
     */
    inline const Type::host_vector<T>& getHostVector() {
        ensureHostCurrent();
        return host_data;
    }

    /**
     * @brief The shared full-grid staging buffer's device pointer.
     * @return [void*] The staging buffer's device pointer, or nullptr when unconstructed.
     * @note To read the matrix data, use toFull() first.
     */
    void* fullMatrixPointer() {
        if ( not is_constructed )
            return nullptr;
        return fullGridBuffer().devicePtr();
    }

    /**
     * @brief Full-grid staging buffer contents as a HOST vector of T (converted
     *        from the device element type).
     * @param[in] sync [bool] when true, gather the subgrids into the staging buffer first
     *                (toFull(matrix)); otherwise the existing staging contents are
     *                converted.
     * @param[in] matrix [PHOENIX::Type::uint32] index of the chained matrix to gather.
     * @return [Type::host_vector<T>] the full-grid host vector.
     */
    Type::host_vector<T> getFullMatrix( bool sync = false, PHOENIX::Type::uint32 matrix = 0 );

    /**
     * @brief Direct access to the host mirror (no implicit device sync).
     *
     * The GUI reads display matrices through this under the display mutex after
     * the solver thread called syncDisplayMatrices(). Creates the mirror on
     * demand.
     * @return [Type::host_vector<T>&] the mutable host mirror.
     */
    Type::host_vector<T>& getHostData() {
        ensureHost();
        return host_data;
    }
    /**
     * @brief Direct read access to the host mirror without creating it on demand.
     * @return [const Type::host_vector<T>&] the host mirror without creating it on demand.
     */
    const Type::host_vector<T>& getHostData() const {
        return host_data;
    }

    /**
     * @brief Refresh the display aggregate by summing every chained sub-matrix into
     * `display_data`.
     *
     * Group 0 alone is not the envelope: a two-group pulse displayed as group 0 shows exactly one
     * of its two spots, so the GUI needs the spatial sum.
     * @return [DeviceMatrix<T>&] This matrix, for chaining.
     * @note Called from the solver thread under the display lock; the GUI then reads
     * getDisplayData() under the same lock.
     */
    DeviceMatrix<T>& syncDisplayAggregate();

    /**
     * @brief The host data the GUI should display: the summed groups for a multi-group
     * matrix, the plain host mirror otherwise. Falls back to the host mirror if
     * syncDisplayAggregate() has not run yet.
     * @return [const Type::host_vector<T>&] The display aggregate or the host mirror.
     */
    const Type::host_vector<T>& getDisplayData() {
        if ( num_matrices > 1 and not display_data.empty() )
            return display_data;
        ensureHost();
        return host_data;
    }

    /**
     * @brief Persistence accessor used as the default `keep_host` for the syncs.
     * @return [bool] true when the host mirror persists.
     */
    bool persistentHost() const {
        return persistence_ == BufferPersistence::PersistentHost || persistence_ == BufferPersistence::PersistentBoth;
    }

    /**
     * @brief Transforms the data in the matrix using a lambda function. The transform
     * runs over the host mirror (pulled from the device if it is ahead), then
     * the result is pushed back to the device.
     * @tparam Func Callable taking a T and returning a T.
     * @param[in] func [Func] Lambda function that takes a T and returns a T.
     * @param[in] matrix [size_t] Which chained matrix/group to transform.
     * @return [DeviceMatrix<T>&] This matrix, for chaining.
     */
    template <typename Func>
    DeviceMatrix<T>& transform( Func func, size_t matrix = 0 );

    /**
     * @brief Sum of |element|^2 over all subgrid interiors (two-pass block reduction).
     * @param[in] matrix [size_t] Which chained matrix/group to reduce.
     * @return [Type::real] The squared norm.
     * @note Interior-only because the halo rings hold copies of neighbouring interiors, which a
     * halo-inclusive sum would double-count.
     */
    Type::real norm( size_t matrix = 0 );

    /**
     * @brief Describes a reduction of this matrix's subgrid interiors without running it.
     * @param[in] kind [Reduce::Kind] What to reduce.
     * @param[in] matrix [size_t] Which chained matrix/group to reduce.
     * @return [Reduce::Job] The arguments norm() would pass the Dispatcher, for a caller that records
     * several reductions into one plan.
     */
    Reduce::Job reduceJob( Reduce::Kind kind, size_t matrix = 0 );

    /**
     * @brief The minimum and maximum magnitudes (sqrt of the min/max |element|^2).
     * @param[in] matrix [size_t] Which chained matrix/group to reduce.
     * @return [std::tuple<T, T>] The minimum and maximum magnitudes.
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
     * @param[in] map [KernelRuntime::ReduceMap] Which scalar of each element to reduce.
     * @param[in] matrix [size_t] Which chained matrix/group to reduce.
     * @return [std::pair<Type::real, Type::real>] {min, max}; {max, lowest} sentinels for an unconstructed matrix.
     */
    std::pair<Type::real, Type::real> minmax( KernelRuntime::ReduceMap map, size_t matrix = 0 );

    /**
     * @brief Mean magnitude (sum |element| / interior cell count) over the matrix.
     *        Returns 0 for an unconstructed/empty matrix.
     * @param[in] matrix [size_t] Which chained matrix/group to reduce.
     * @return [Type::real] The mean magnitude.
     */
    Type::real meanAbs( size_t matrix = 0 );

    /**
     * @brief The fused matrix stats set, computed with one reduction pair and one readback per
     * subgrid; interior-only per subgrid, since halos duplicate interiors.
     * @param[in] matrix [size_t] Which chained matrix/group to reduce.
     * @return [Reduce::Stats] {abs2 min/max, Re min/max, Im min/max, sum|z|}; sentinels for an empty matrix.
     */
    Reduce::Stats stats( size_t matrix = 0 );

    /**
     * @brief Sum of the matrix interior (two-pass block reduction).
     * @param[in] matrix [size_t] Which chained matrix/group to reduce.
     * @return [T] The interior sum; for a real matrix, the real part of the reduced sum.
     */
    T sum( size_t matrix = 0 );

    /**
     * @brief Whether the active backend offers the fused stats reduction.
     * @return [bool] true when a dispatcher is bound and it supports fused stats.
     */
    bool supportsStats() const {
        return dispatcher_ != nullptr && dispatcher_->supportsFusedStats();
    }

    /**
     * @brief Number of interior cells (rows*cols); 0 when unconstructed.
     * @return [Type::uint32] The interior cell count.
     */
    Type::uint32 cellCount() const {
        return is_constructed ? rows * cols : 0;
    }

    /**
     * @brief Extract many compact regions from the full grid with one gather and one readback.
     * @param[in] regions [const std::vector<BatchRegion>&] The regions to read, in this matrix's global coordinates.
     * @param[in] matrix [size_t] Which chained matrix/group to read.
     * @return [std::vector<Type::host_vector<T>>] One host vector per region, in order; empty when the matrix is unconstructed or
     * the batch is invalid.
     * @note A point is a 1x1 region and a cut a 1-wide one, so a tick's cost is independent of
     * the tracker count. A batch must stay within one chained matrix because it shares one
     * full-grid staging buffer.
     */
    std::vector<Type::host_vector<T>> extractRegions( const std::vector<BatchRegion>& regions, size_t matrix = 0 );

    /**
     * @brief Extract a compact region from the full grid, on device.
     *
     * One-element convenience over extractRegions(); see there for the region
     * semantics (point = w=h=1, cut = a thin region, sx/sy decimate).
     * @param[in] x0 [Type::uint32] Global column of the region origin.
     * @param[in] y0 [Type::uint32] Global row of the region origin.
     * @param[in] w [Type::uint32] Output width, in sampled points.
     * @param[in] h [Type::uint32] Output height, in sampled points.
     * @param[in] sx [Type::uint32] Global column sample stride (1 = every element).
     * @param[in] sy [Type::uint32] Global row sample stride (1 = every element).
     * @param[in] matrix [size_t] Which chained matrix/group to read.
     * @return [Type::host_vector<T>] the compact host vector (row-major, w wide), empty on failure.
     */
    Type::host_vector<T> extractRegion( Type::uint32 x0, Type::uint32 y0, Type::uint32 w, Type::uint32 h,
                                        Type::uint32 sx = 1, Type::uint32 sy = 1, size_t matrix = 0 );

    /**
     * @brief Extract many single elements from one matrix in ONE batched gather.
     * @param[in] coords [const std::vector<std::pair<Type::uint32, Type::uint32>>&] global (col,row) pairs.
     * @param[in,out] out [std::vector<T>&] receives one value per coordinate.
     * @param[in] matrix [size_t] Which chained matrix/group to read.
     * @return [bool] false when any coordinate is out of range (nothing is written).
     */
    bool extractPoints( const std::vector<std::pair<Type::uint32, Type::uint32>>& coords,
                        std::vector<T>& out, size_t matrix = 0 );

    /**
     * @brief Extract a single element by global (col,row). Returns false when out of range.
     * @param[in] col [Type::uint32] Global column.
     * @param[in] row [Type::uint32] Global row.
     * @param[in,out] out [T&] Receives the element value on success.
     * @param[in] matrix [size_t] Which chained matrix/group to read.
     * @return [bool] true on success, false when the point is out of range or the read failed.
     */
    bool extractPoint( Type::uint32 col, Type::uint32 row, T& out, size_t matrix = 0 );

    /**
     * @brief Extract many rows/columns from one matrix in ONE batched gather.
     * @param[in] slices [const std::vector<std::pair<int, int>>&] (axis,index) pairs: axis 0 = fixed column, axis 1 = fixed row.
     * @param[in,out] out [std::vector<Type::host_vector<T>>&] one host vector per slice, in increasing index order.
     * @param[in] matrix [size_t] Which chained matrix/group to read.
     * @return [bool] false when any slice is out of range (nothing is written).
     */
    bool extractLines( const std::vector<std::pair<int, int>>& slices,
                       std::vector<Type::host_vector<T>>& out, size_t matrix = 0 );

    /**
     * @brief Extract one row/column (axis 0 = fixed column, axis 1 = fixed row).
     * @param[in] axis [int] 0 for a fixed column, 1 for a fixed row.
     * @param[in] index [Type::uint32] Column (axis 0) or row (axis 1) index.
     * @param[in] matrix [size_t] Which chained matrix/group to read.
     * @return [Type::host_vector<T>] host vector in increasing row (axis 0) / column (axis 1) order.
     */
    Type::host_vector<T> extractLine( int axis, Type::uint32 index, size_t matrix = 0 );
};

}

#include "solver/detail/device_matrix_mirror.inl"
#include "solver/detail/device_matrix_convert.inl"
#include "solver/detail/device_matrix_halo.inl"
#include "solver/detail/device_matrix_reduce.inl"
#include "solver/detail/device_matrix_extract.inl"
