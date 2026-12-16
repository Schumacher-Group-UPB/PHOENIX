/**
 * @file test_device.cpp
 * @brief CUDA and Vulkan implementations of the parser tests' TestDevice.
 */

#include "test_device.hpp"

#ifdef PHOENIX_BACKEND_VULKAN
    #include "backend/kernel_runtime.hpp"
    #include "backend/launch_types.hpp"
    #include "backend/vulkan/buffer_vulkan.hpp"
    #include "backend/vulkan/vk_capabilities.hpp"
    #include "backend/vulkan/vk_context.hpp"
    #include "backend/vulkan/vk_kernel_program.hpp"
#endif

namespace {

#ifdef PHOENIX_BACKEND_CUDA

/**
 * @brief cudaMalloc-backed Buffer.
 * @note The test cannot link the main binary's BufferCUDA, so this reimplements the
 * slice of it the round-trips need.
 */
class CudaTestBuffer : public PHOENIX::Buffer {
   public:
    CudaTestBuffer( size_t bytes, PHOENIX::BufferPersistence flags, const std::string& name )
        : bytes_( bytes ), flags_( flags ), name_( name ) {}

    ~CudaTestBuffer() override {
        freeDevice();
        freeHost();
    }

    void* devicePtr() override {
        if ( !dev_ && bytes_ ) cudaCheck( cudaMalloc( &dev_, bytes_ ), "cudaMalloc (test buffer)" );
        return dev_;
    }
    void* hostPtr() override {
        if ( !host_ && bytes_ ) host_ = std::malloc( bytes_ );
        return host_;
    }
    void get() override {
        if ( !bytes_ || !dev_ || !host_ ) return;
        cudaCheck( cudaMemcpy( host_, dev_, bytes_, cudaMemcpyDeviceToHost ), "cudaMemcpy D2H (test buffer)" );
    }
    void set() override {
        if ( !bytes_ || !host_ ) return;
        cudaCheck( cudaMemcpy( devicePtr(), host_, bytes_, cudaMemcpyHostToDevice ), "cudaMemcpy H2D (test buffer)" );
    }
    PHOENIX::DeviceAddress deviceAddress() override { return reinterpret_cast<PHOENIX::DeviceAddress>( devicePtr() ); }
    void copyIn( size_t offset, size_t bytes, const void* src ) override {
        if ( !bytes ) return;
        cudaCheck( cudaMemcpy( static_cast<unsigned char*>( devicePtr() ) + offset, src, bytes, cudaMemcpyHostToDevice ),
                   "cudaMemcpy H2D (Buffer::copyIn)" );
    }
    void copyOut( size_t offset, size_t bytes, void* dst ) override {
        if ( !bytes || !dev_ ) return;
        cudaCheck( cudaMemcpy( dst, static_cast<const unsigned char*>( dev_ ) + offset, bytes, cudaMemcpyDeviceToHost ),
                   "cudaMemcpy D2H (Buffer::copyOut)" );
    }
    void zeroDevice() override {
        if ( !bytes_ || !dev_ ) return;
        cudaCheck( cudaMemset( dev_, 0, bytes_ ), "cudaMemset (Buffer::zeroDevice)" );
    }
    bool persistentHost() const override { return flags_ == PHOENIX::BufferPersistence::PersistentHost || flags_ == PHOENIX::BufferPersistence::PersistentBoth; }
    bool persistentDevice() const override { return flags_ == PHOENIX::BufferPersistence::PersistentDevice || flags_ == PHOENIX::BufferPersistence::PersistentBoth; }
    size_t sizeBytes() const override { return bytes_; }
    void freeDevice() override {
        if ( dev_ ) {
            cudaFree( dev_ );
            dev_ = nullptr;
        }
    }
    void freeHost() override {
        std::free( host_ );
        host_ = nullptr;
    }

   private:
    size_t bytes_;
    PHOENIX::BufferPersistence flags_;
    std::string name_;
    void* dev_ = nullptr;
    void* host_ = nullptr;
};

/**
 * @brief A kernel compiled to a CUDA module, launched with 256-thread blocks.
 */
class CudaTestKernel final : public TestKernel {
   public:
    explicit CudaTestKernel( CompiledKernel compiled ) : compiled_( std::move( compiled ) ) {}

    void launch( int grid, PHOENIX::DSL::KernelArgList& args ) override {
        ::launch( compiled_.module, compiled_.entry.c_str(), grid, args.pointers() );
    }

   private:
    CompiledKernel compiled_; ///< the module and its entry point.
};

/**
 * @brief The CUDA TestDevice: slangc to CUDA C++, NVRTC, cudaMalloc buffers.
 */
class CudaDevice final : public CudaTestDevice {
   public:
    CudaDevice() {
        device_.init();
        cudaDeviceProp prop;
        cudaCheck( cudaGetDeviceProperties( &prop, device_.dev ), "cudaGetDeviceProperties" );
        name_ = prop.name;
    }

    std::string label() const override { return "CUDA: " + name_; }
    PHOENIX::DSL::DslTarget target() const override { return PHOENIX::DSL::DslTarget::CUDA; }
    PHOENIX::DSL::JitToolchain toolchain() const override { return makeToolchain( device_ ); }
    const Device& cuda() const override { return device_; }

    std::unique_ptr<PHOENIX::Buffer> allocate( size_t bytes, const std::string& name, PHOENIX::BufferPersistence flags ) override {
        return std::make_unique<CudaTestBuffer>( bytes, flags, name );
    }

    std::unique_ptr<TestKernel> compile( const PHOENIX::DSL::DslKernel& k, const std::string& tag ) override {
        return std::make_unique<CudaTestKernel>( compileKernel( device_, k, tag ) );
    }

   private:
    Device device_;    ///< device and primary context.
    std::string name_; ///< device name.
};

#endif

#ifdef PHOENIX_BACKEND_VULKAN

/**
 * @brief A kernel built into a Vulkan compute pipeline.
 */
class VulkanTestKernel final : public TestKernel {
   public:
    explicit VulkanTestKernel( std::unique_ptr<PHOENIX::KernelProgram> program ) : program_( std::move( program ) ) {}

    void launch( int grid, PHOENIX::DSL::KernelArgList& args ) override {
        PHOENIX::LaunchShape shape;
        shape.gx = std::uint32_t( grid );
        shape.bx = 256;
        program_->launch( shape, args, nullptr );
    }

   private:
    std::unique_ptr<PHOENIX::KernelProgram> program_; ///< the pipeline.
};

/**
 * @brief The Vulkan TestDevice: slangc to SPIR-V, compute pipeline, buffer-device-address buffers.
 */
class VulkanDevice final : public TestDevice {
   public:
    std::string label() const override { return "Vulkan: " + context_.capabilities().name; }
    PHOENIX::DSL::DslTarget target() const override { return PHOENIX::DSL::DslTarget::Vulkan; }

    PHOENIX::DSL::JitToolchain toolchain() const override {
        PHOENIX::DSL::JitToolchain t;
        t.slangc = unquote( PHOENIX_SLANGC );
        t.work_dir = unquote( PHOENIX_TEST_DIR );
        t.quiet = true;
        fs::create_directories( t.work_dir );
        return t;
    }

    std::unique_ptr<PHOENIX::Buffer> allocate( size_t bytes, const std::string& name, PHOENIX::BufferPersistence flags ) override {
        return std::make_unique<PHOENIX::BufferVulkan>( context_, bytes, flags, name );
    }

    std::unique_ptr<TestKernel> compile( const PHOENIX::DSL::DslKernel& k, const std::string& ) override {
        return std::make_unique<VulkanTestKernel>( PHOENIX::compileVulkanKernel( context_, k, toolchain() ) );
    }

   private:
    PHOENIX::VK::Context context_; ///< declared first: buffers and kernels created from it must be destroyed before it.
};

#endif

}

/**
 * @brief Creates the CUDA test device, or nothing when the build or the machine has no CUDA device.
 * @return [std::unique_ptr<TestDevice>] The device, or nullptr.
 */
std::unique_ptr<TestDevice> makeCudaTestDevice() {
#ifdef PHOENIX_BACKEND_CUDA
    int count = 0;
    if ( cudaGetDeviceCount( &count ) != cudaSuccess || count == 0 ) return nullptr;
    return std::make_unique<CudaDevice>();
#else
    return nullptr;
#endif
}

/**
 * @brief Creates the Vulkan test device, or nothing when the build or the machine has no usable Vulkan device.
 * @return [std::unique_ptr<TestDevice>] The device, or nullptr.
 */
std::unique_ptr<TestDevice> makeVulkanTestDevice() {
#ifdef PHOENIX_BACKEND_VULKAN
    if ( PHOENIX::VK::selectDevice() < 0 ) return nullptr;
    return std::make_unique<VulkanDevice>();
#else
    return nullptr;
#endif
}
