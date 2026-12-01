#pragma once

/**
 * @file parser_tests.hpp
 * @brief Entry points of the DSL parser test groups, called in order from parser_test_main.cpp.
 */

#include "test_device.hpp"

/** @brief Parses valid sources and refuses the malformed ones. */
void unitParser();
void unitPrecision();
void unitBakeLiterals();
void unitSubstitution();
void unitFlagDefines();
void unitBackendSections();
void unitSummation();
void unitSummationHook();
void unitDeviceArguments();
void unitJitCache();
void unitStencilEmitter();
void unitStencilHalo();
void unitStencilBinding();
void unitSsfmAuto();
void unitDocumentKernel();
void unitFusedEmitter();

void unitHaloMapSpans();

void roundTripGpScalarHost( TestDevice& dev, int n, int halo );
void roundTripSummationStageOffset( TestDevice& dev, int n );
void roundTripSummation( TestDevice& dev, int n );
void roundTripSummationVectorized( TestDevice& dev, int n );
void roundTripDatatypeSmoke( TestDevice& dev );
void roundTripDeviceArguments( TestDevice& dev );
void emitCompileUtilityKernels( TestDevice& dev );
void roundTripStridedReduce( TestDevice& dev );
void roundTripFusedStats( TestDevice& dev );
void roundTripHalo( TestDevice& dev );
void roundTripHaloWalls( TestDevice& dev );
void roundTripSpectralExtend( TestDevice& dev );
void compileDocumentKernels( TestDevice& dev );
void compileFusedKernels( TestDevice& dev );
void roundTripStencils( TestDevice& dev );
void devicePreludeComplex( TestDevice& dev );
void devicePreludeSpectral( TestDevice& dev );
void devicePreludeMath( TestDevice& dev );
void devicePreludeRng( TestDevice& dev );
void deviceEnvelopeChain( TestDevice& dev );

#ifdef PHOENIX_BACKEND_CUDA
void roundTripGpScalar( CudaTestDevice& dev, const PHOENIX::DSL::DslKernel& k_unbaked,
                        const PHOENIX::DSL::DslKernel& k_baked, int n );
void roundTripGpScalarCh( CudaTestDevice& dev, int n, int halo );
void roundTripSummationAot( CudaTestDevice& dev, int n, int halo );
#endif
