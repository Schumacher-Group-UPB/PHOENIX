#pragma once

// VulkanContext — owns the device, and nothing else.
//
// Headless compute only: no surface, no swapchain, no presentation queue. The
// object graph is instance -> physical device -> logical device + compute queue
// -> command pool -> VMA allocator, all RAII, destroyed in reverse declaration
// order. Memory ownership lives in BufferVulkan; pipelines and shader modules
// will live in the kernel runtime. Nothing but the device belongs here.

#include <functional>
#include <mutex>
#include <string>

#include "backend/vulkan/vk_capabilities.hpp"
#include "backend/vulkan/vk_common.hpp"

namespace PHOENIX::VK {

struct ContextCreateInfo {
    // Case-insensitive substring of the device name ("NVIDIA", "RTX 3070").
    // Empty picks the best device (see selectDevice).
    std::string device_hint;

    // Explicit device index from `--gpu N`; -1 means "choose automatically".
    // Takes priority over device_hint when it names a usable device.
    int device_index = -1;

    // Validation layer + debug messenger. Both are strictly optional: a machine
    // without the Khronos validation layer installed (the common case outside
    // an SDK install) must still run, so a missing layer downgrades to "off"
    // rather than failing device creation. Ignored in release builds.
    bool enable_validation = true;
};

class Context {
   public:
    // Throws std::runtime_error when no usable device exists — including the
    // bufferDeviceAddress refusal, which is a hard requirement (see
    // DeviceInfo::buffer_device_address).
    explicit Context( const ContextCreateInfo& create_info = {} );
    ~Context();

    // Non-copyable and non-movable: BufferVulkan holds a Context& for the
    // lifetime of its allocation, so the context must not change address.
    Context( const Context& ) = delete;
    Context& operator=( const Context& ) = delete;
    Context( Context&& ) = delete;
    Context& operator=( Context&& ) = delete;

    const vk::raii::Instance& instance() const { return instance_; }
    const vk::raii::PhysicalDevice& physicalDevice() const { return physical_device_; }
    const vk::raii::Device& device() const { return device_; }
    const vk::raii::Queue& computeQueue() const { return compute_queue_; }
    uint32_t computeQueueFamily() const { return compute_queue_family_; }
    vma::Allocator& allocator() { return allocator_; }

    // What the selected device actually reports. The values a caller may act on
    // (shaderFloat64 in particular) are probe results, not requests.
    const DeviceInfo& capabilities() const { return capabilities_; }

    // Record `record` into the context's persistent immediate command buffer,
    // submit it to the compute queue and block until it retires. This is the
    // only submission primitive the context offers, and it is deliberately
    // blocking: every current caller (buffer staging copies, fills, FFT, the
    // immediate kernel launch path) has host-visible semantics that require the
    // work to be complete on return. Asynchronous submission belongs to the
    // dispatcher's plan, not here.
    //
    // One buffer is reused rather than one allocated per call. Before it is
    // re-recorded the context waits on its fence (a buffer still in flight may
    // not be reset). There is deliberately no plan-fence wait here: the
    // dispatcher submits its plan through a BLOCKING replayPlan(), so the plan
    // has retired before any immediate work runs, and every plan-fence wait
    // stays on the solver thread.
    void oneTimeSubmit( const std::function<void( const vk::raii::CommandBuffer& )>& record );

    // Register the fence the dispatcher's plan signals when its recorded command
    // buffer retires. Pass nullptr to clear it. Set/cleared and waited on by the
    // dispatcher only (the solver thread); plan_mutex_ guards it defensively.
    void setPlanFence( vk::Fence fence ) {
        const std::lock_guard lock( plan_mutex_ );
        plan_fence_ = fence;
    }

    // Block until the registered plan fence has retired (no-op when none is
    // registered).
    void waitForPlan();

    // Reset the registered plan fence and submit `command` with it. The reset
    // and submit are atomic with respect to each other, so the fence is never
    // left reset-and-unsubmitted once this returns.
    void submitPlan( vk::CommandBuffer command );

    // A small device-local buffer used as the descriptor for bindings the kernel
    // declares but never reads.
    //
    // The DSL kernels declare every matrix their family might use and switch on
    // baked feature flags, so a scalar (non-TE/TM) run legitimately has null
    // `*_minus` matrices. CUDA binds a null pointer and the kernel never touches
    // it. Vulkan has no such freedom: a descriptor set must be complete, and a
    // VK_NULL_HANDLE descriptor needs VK_EXT_robustness2's nullDescriptor, which
    // is not universally available. Binding this placeholder instead is portable
    // and equally safe — the shader cannot read it, because the code that would
    // is compiled out.
    vk::Buffer placeholderBuffer();

   private:
    vk::raii::Instance createInstance( const ContextCreateInfo& create_info );
    // Runs from the constructor BODY: debug_messenger_ is declared after
    // instance_, so it does not exist yet while createInstance runs.
    void createDebugMessenger();
    vk::raii::PhysicalDevice pickPhysicalDevice( const ContextCreateInfo& create_info );
    vk::raii::Device createDevice();
    vk::raii::CommandPool createCommandPool();
    vma::Allocator createAllocator();

    // Lazily allocate the persistent immediate command buffer and its fence
    // (created signalled so the first wait returns immediately).
    void ensureImmediateResources();

    DeviceInfo capabilities_;
    uint32_t compute_queue_family_ = 0;
    bool debug_utils_enabled_ = false;

    // Declaration order IS destruction order (reversed), so everything that
    // depends on the device is declared after it.
    vk::raii::Context loader_;
    vk::raii::Instance instance_;
    vk::raii::DebugUtilsMessengerEXT debug_messenger_ = nullptr;
    vk::raii::PhysicalDevice physical_device_;
    vk::raii::Device device_;
    vk::raii::Queue compute_queue_;
    vk::raii::CommandPool command_pool_;

    // Persistent immediate-submission resources; see oneTimeSubmit(). Declared
    // after command_pool_ (they are allocated from it) and therefore destroyed
    // before it.
    vk::raii::CommandBuffer immediate_command_ = nullptr;
    vk::raii::Fence immediate_fence_ = nullptr;
    // Serializes oneTimeSubmit(): buffer copies may be triggered lazily from a
    // thread other than the solver's (the GUI), and there is one shared buffer.
    std::mutex immediate_mutex_;
    // Guards the plan fence handle itself; see waitForPlan()/submitPlan(). The
    // fence is owned by the dispatcher, not the context; null until a plan exists.
    std::mutex plan_mutex_;
    vk::Fence plan_fence_ = nullptr;

    // Lazily created; see placeholderBuffer().
    vk::Buffer placeholder_buffer_ = nullptr;
    vma::Allocation placeholder_allocation_ = nullptr;

    // VMA is not RAII-wrapped by VMA-Hpp; destroyed explicitly in ~Context, and
    // therefore the LAST member so it outlives nothing that allocates from it.
    vma::Allocator allocator_ = nullptr;
};

} // namespace PHOENIX::VK
