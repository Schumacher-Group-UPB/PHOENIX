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

#ifdef PHOENIX_BACKEND_CUDA
void roundTripGpScalar( const Device& dev, const PHOENIX::DSL::DslKernel& k_unbaked,
                        const PHOENIX::DSL::DslKernel& k_baked, int n );
void roundTripGpScalarCh( const Device& dev, int n, int halo );
void roundTripSummationAot( const Device& dev, int n, int halo );
void roundTripSummationStageOffset( const Device& dev, int n );
void roundTripSummation( const Device& dev, int n );
void roundTripSummationVectorized( const Device& dev, int n );
void roundTripDatatypeSmoke( const Device& dev );
void roundTripDeviceArguments( const Device& dev );
void emitCompileUtilityKernels( const Device& dev );
void roundTripStridedReduce( const Device& dev );
void roundTripFusedStats( const Device& dev );
void unitHaloMapSpans();
void roundTripHalo( const Device& dev );
void compileDocumentKernels( const Device& dev );
void compileFusedKernels( const Device& dev );
void roundTripStencils( const Device& dev );
#endif
