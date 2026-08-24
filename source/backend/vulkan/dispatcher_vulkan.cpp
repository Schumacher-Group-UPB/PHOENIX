// DispatcherVulkan — placeholder bodies (see the header for why this exists).
//
// Every verb throws the same sentence, naming itself, so a premature
// `--backend vulkan` run reports which capability is missing rather than
// crashing or silently producing zeros.

#include "backend/vulkan/dispatcher_vulkan.hpp"

#include <stdexcept>

namespace PHOENIX {

namespace {

[[noreturn]] void notImplemented( const char* verb ) {
    throw std::runtime_error( std::string( "DispatcherVulkan::" ) + verb +
                              ": the Vulkan compute backend is not implemented yet (B234 subplan 21 phase B is in progress; "
                              "only the device context and buffers exist). Run with --backend cuda." );
}

} // namespace

void DispatcherVulkan::invalidate() {
    notImplemented( "invalidate" );
}

std::unique_ptr<Buffer> DispatcherVulkan::getBuffer( size_t, BufferPersistence, const std::string& ) {
    notImplemented( "getBuffer" );
}

std::unique_ptr<Compute::Device::FFT> DispatcherVulkan::getFFT() {
    notImplemented( "getFFT" );
}

std::unique_ptr<Compute::Device::RNG> DispatcherVulkan::getRNG() {
    notImplemented( "getRNG" );
}

Type::real DispatcherVulkan::reduceNorm( Buffer&, Type::uint32, DSL::VectorType, Type::uint32 ) {
    notImplemented( "reduceNorm" );
}

std::pair<Type::real, Type::real> DispatcherVulkan::reduceExtrema( Buffer&, Type::uint32, DSL::VectorType, Type::uint32 ) {
    notImplemented( "reduceExtrema" );
}

Type::complex DispatcherVulkan::reduceSum( Buffer&, Type::uint32, DSL::VectorType, Type::uint32 ) {
    notImplemented( "reduceSum" );
}

void DispatcherVulkan::haloToFullGrid( void*, void*, DSL::VectorType, const HaloTransferGeometry&, StreamHandle ) {
    notImplemented( "haloToFullGrid" );
}

void DispatcherVulkan::fullGridToHalos( void*, void*, DSL::VectorType, const HaloTransferGeometry&, StreamHandle ) {
    notImplemented( "fullGridToHalos" );
}

void DispatcherVulkan::beginPlanRecord() {
    notImplemented( "beginPlanRecord" );
}

void DispatcherVulkan::endPlanRecord() {
    notImplemented( "endPlanRecord" );
}

void DispatcherVulkan::replayPlan() {
    notImplemented( "replayPlan" );
}

void DispatcherVulkan::teardownPlan() {
    notImplemented( "teardownPlan" );
}

StreamHandle DispatcherVulkan::planStream() {
    return nullptr;
}

bool DispatcherVulkan::planRecorded() const {
    return false;
}

} // namespace PHOENIX
