#pragma once

/**
 * @file vk_context.hpp
 * @brief Owns the Vulkan device and nothing else.
 *
 * Headless compute only: no surface, swapchain or presentation queue. Memory ownership lives in
 * BufferVulkan and pipelines in the kernel runtime.
 */

#include <functional>
#include <mutex>
#include <string>

#include "backend/vulkan/vk_capabilities.hpp"
#include "backend/vulkan/vk_common.hpp"

namespace PHOENIX::VK {

/**
 * @brief Parameters for Context construction.
 */
struct ContextCreateInfo {
    std::string device_hint; ///< Case-insensitive substring of the device name; empty picks the best device.

    int device_index = -1; ///< Explicit `--gpu N` index, which wins over the hint; -1 chooses automatically.

    bool enable_validation = true; ///< Validation layer and debug messenger. @note Optional by design: a missing Khronos layer downgrades to off rather than failing device creation. Ignored in release builds.
};

/**
 * @brief Owns the Vulkan instance, device, compute queue, command pool and allocator.
 */
class Context {
   public:
    /**
     * @brief Creates the device described by @p create_info.
     * The debug messenger is created in the constructor body, not the member list: it is
     * declared after `instance_` and does not exist while `instance_` initialises, so
     * assigning to it there would destroy a garbage handle.
     * @param[in] create_info [const ContextCreateInfo&] Device selection hints and validation setting.
     * @throws std::runtime_error when no usable device exists, including the bufferDeviceAddress
     * refusal.
     */
    explicit Context( const ContextCreateInfo& create_info = {} );
    /**
     * @brief Destroys the allocator, then the RAII Vulkan objects in reverse order.
     * VMA-Hpp hands out a plain handle, so the allocator is the one member that does not
     * clean itself up; it must be destroyed before the device, which is why it happens here
     * rather than through a member destructor.
     */
    ~Context();

    /**
     * @brief Non-copyable and non-movable: BufferVulkan holds a Context& for its lifetime.
     */
    Context( const Context& ) = delete;
    /**
     * @brief Non-copyable and non-movable: BufferVulkan holds a Context& for its lifetime.
     * @return [Context&] Never returns; the operator is deleted.
     */
    Context& operator=( const Context& ) = delete;
    /**
     * @brief Non-copyable and non-movable: BufferVulkan holds a Context& for its lifetime.
     */
    Context( Context&& ) = delete;
    /**
     * @brief Non-copyable and non-movable: BufferVulkan holds a Context& for its lifetime.
     * @return [Context&] Never returns; the operator is deleted.
     */
    Context& operator=( Context&& ) = delete;

    /**
     * @brief The Vulkan instance.
     * @return [const vk::raii::Instance&] The instance.
     */
    const vk::raii::Instance& instance() const { return instance_; }
    /**
     * @brief The selected physical device.
     * @return [const vk::raii::PhysicalDevice&] The physical device.
     */
    const vk::raii::PhysicalDevice& physicalDevice() const { return physical_device_; }
    /**
     * @brief The logical device.
     * @return [const vk::raii::Device&] The logical device.
     */
    const vk::raii::Device& device() const { return device_; }
    /**
     * @brief The compute queue.
     * @return [const vk::raii::Queue&] The compute queue.
     */
    const vk::raii::Queue& computeQueue() const { return compute_queue_; }
    /**
     * @brief The compute queue's family index.
     * @return [uint32_t] Queue family index.
     */
    uint32_t computeQueueFamily() const { return compute_queue_family_; }
    /**
     * @brief The VMA allocator.
     * @return [vma::Allocator&] The allocator.
     */
    vma::Allocator& allocator() { return allocator_; }

    /**
     * @brief What the selected device actually reports; probe results, not requests.
     * @return [const DeviceInfo&] Probed device capabilities.
     */
    const DeviceInfo& capabilities() const { return capabilities_; }

    /**
     * @brief Records @p record into the persistent immediate command buffer, submits it and blocks
     * until it retires.
     * One shared buffer serialises submissions under `immediate_mutex_`; the critical
     * section is host-side recording plus a fence wait and the callers are effectively
     * serialised already. The plan fence is never waited on here: the dispatcher's plan is
     * submitted by a blocking replayPlan(), so by the time immediate work runs the plan has
     * retired. That keeps every plan-fence wait and reset on the solver thread, where
     * Vulkan's external-synchronisation requirement is trivially met. The wait before the
     * reset targets this buffer's own fence, not the whole queue.
     * @param[in] record [const std::function<void( const vk::raii::CommandBuffer& )>&] Callback that records commands into the buffer.
     * @note Blocking by contract: every caller has host-visible semantics. The buffer is reused,
     * and the plan fence is never waited on here, since replayPlan() already blocks.
     */
    void oneTimeSubmit( const std::function<void( const vk::raii::CommandBuffer& )>& record );

    /**
     * @brief Registers the fence the dispatcher's plan signals; pass nullptr to clear it.
     * @param[in] fence [vk::Fence] Fence signalled by the plan submission, or null to clear.
     */
    void setPlanFence( vk::Fence fence ) {
        const std::lock_guard lock( plan_mutex_ );
        plan_fence_ = fence;
    }

    /**
     * @brief Blocks until the registered plan fence retires; a no-op when none is registered.
     */
    void waitForPlan();

    /**
     * @brief Resets the registered plan fence and submits @p command with it.
     * @param[in] command [vk::CommandBuffer] Recorded plan command buffer to submit.
     * @note The reset and the submit are atomic with respect to each other.
     * @note The reset and the submit happen under the same lock, so the fence is never
     *       observed reset-but-unsubmitted.
     */
    void submitPlan( vk::CommandBuffer command );

    /**
     * @brief A small device-local buffer for descriptors the kernel declares but never reads.
     * Deliberately tiny and device-local, since nothing accesses it, but its usage flags
     * mirror a real matrix buffer so it satisfies any descriptor a binding expects. It is a
     * portable substitute for a null descriptor, which needs VK_EXT_robustness2.
     * @return [vk::Buffer] Placeholder buffer handle, created on first use.
     * @note Vulkan requires a complete descriptor set, and a null descriptor needs
     * VK_EXT_robustness2, which is not universal. Binding this placeholder is portable and safe
     * because the code that would read it is compiled out.
     */
    vk::Buffer placeholderBuffer();

   private:
    /**
     * @brief Creates the Vulkan instance, enabling validation when requested.
     * Both the debug-utils extension and the validation layer are enabled only when the
     * loader reports them, because the layer ships with the Vulkan SDK, which this build
     * does not require.
     * @param[in] create_info [const ContextCreateInfo&] Whether to enable validation.
     * @return [vk::raii::Instance] The created instance.
     */
    vk::raii::Instance createInstance( const ContextCreateInfo& create_info );
    /**
     * @brief Creates the debug messenger when the debug-utils extension is enabled.
     * @note Runs from the constructor body: debug_messenger_ is declared after instance_ and does
     * not exist while createInstance runs.
     */
    void createDebugMessenger();
    /**
     * @brief Picks the physical device from the create info's hint and index.
     * @param[in] create_info [const ContextCreateInfo&] Device selection hints.
     * @throws std::runtime_error when no device qualifies.
     * @return [vk::raii::PhysicalDevice] The physical device handle.
     * @note `capabilities_` decided which device; this only resolves the handle by the
     *       enumeration index the probe recorded.
     */
    vk::raii::PhysicalDevice pickPhysicalDevice( const ContextCreateInfo& create_info );
    /**
     * @brief Creates the logical device and its single compute queue.
     * The first family reporting `eCompute` is used: headless compute needs nothing else,
     * and transfers are recorded on the same queue, which every compute family supports.
     * Only `bufferDeviceAddress` and `synchronization2` are required; fp64, fp16 and 16-bit
     * storage are enabled when present so the JIT can use them. `synchronization2` is
     * mandatory because the dispatcher separates consecutive plan dispatches with
     * `vkCmdPipelineBarrier2`; without it the barrier does nothing and a release run
     * silently produces wrong physics.
     * @throws std::runtime_error when no queue family reports compute; a feature the driver rejects surfaces as vk::SystemError.
     * @return [vk::raii::Device] The created device.
     */
    vk::raii::Device createDevice();
    /**
     * @brief Creates the command pool the immediate buffer is allocated from.
     * @return [vk::raii::CommandPool] The created pool.
     * @note `eResetCommandBuffer` is required because oneTimeSubmit() re-records its
     *       persistent buffer in place and the dispatcher re-records its plan buffer.
     */
    vk::raii::CommandPool createCommandPool();
    /**
     * @brief Creates the VMA allocator.
     * With `VK_NO_PROTOTYPES` there are no linked `vk*` symbols for VMA to call, so it is
     * given the two loader entry points explicitly. `eBufferDeviceAddress` is required:
     * without it VMA allocates memory that cannot back a `vkGetBufferDeviceAddress` query,
     * which every PHOENIX buffer needs.
     * @return [vma::Allocator] The created allocator.
     */
    vma::Allocator createAllocator();

    /**
     * @brief Lazily creates the immediate command buffer and its fence, created signalled.
     * @note The fence starts signalled so the first wait returns immediately.
     */
    void ensureImmediateResources();

    DeviceInfo capabilities_; ///< probe results of the selected device
    uint32_t compute_queue_family_ = 0; ///< the compute queue's family index
    bool debug_utils_enabled_ = false; ///< whether the debug messenger is active

    vk::raii::Context loader_; ///< Declaration order is destruction order, so dependants follow their dependencies.
    vk::raii::Instance instance_; ///< the Vulkan instance
    vk::raii::DebugUtilsMessengerEXT debug_messenger_ = nullptr; ///< validation debug messenger
    vk::raii::PhysicalDevice physical_device_; ///< the selected physical device
    vk::raii::Device device_; ///< the logical device
    vk::raii::Queue compute_queue_; ///< the compute queue
    vk::raii::CommandPool command_pool_; ///< the immediate command buffer's pool

    vk::raii::CommandBuffer immediate_command_ = nullptr; ///< Persistent immediate-submission resources; see oneTimeSubmit().
    vk::raii::Fence immediate_fence_ = nullptr; ///< signals the immediate submit's completion
    std::mutex immediate_mutex_; ///< serialises oneTimeSubmit, which the GUI may call off-thread
    std::mutex plan_mutex_; ///< guards the plan fence handle; the fence belongs to the dispatcher
    vk::Fence plan_fence_ = nullptr; ///< the dispatcher's plan-completion fence

    vk::Buffer placeholder_buffer_ = nullptr; ///< the placeholder descriptor's buffer
    vma::Allocation placeholder_allocation_ = nullptr; ///< its VMA allocation

    vma::Allocator allocator_ = nullptr; ///< not RAII-wrapped, so declared last and destroyed first
};

}
