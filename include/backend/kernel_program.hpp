#pragma once

/**
 * @file kernel_program.hpp
 * @brief One compiled, launchable kernel: the backend seam for the module/launch tail.
 */

#include "backend/launch_types.hpp"
#include "dsl/kernel_args.hpp"

namespace PHOENIX {

/**
 * @brief One compiled, launchable kernel: the backend seam for the module/launch tail.
 * @note It takes the whole KernelArgList rather than its void** array, because CUDA passes the
 * positional block to cuLaunchKernel while a descriptor-based backend must place each buffer in
 * the slot reflection assigned to its name.
 */
class KernelProgram {
   public:
    /**
     * @brief Virtual destructor; unloads the backend module or pipeline.
     */
    virtual ~KernelProgram() = default;

    /**
     * @brief Launch the compiled kernel.
     * @param[in] shape [const LaunchShape&] the launch geometry.
     * @param[in,out] args [DSL::KernelArgList&] the resolved argument bindings (positional and named views).
     * @param[in] stream [StreamHandle] the submission context to launch onto.
     */
    virtual void launch( const LaunchShape& shape, DSL::KernelArgList& args, StreamHandle stream ) = 0;
};

}
