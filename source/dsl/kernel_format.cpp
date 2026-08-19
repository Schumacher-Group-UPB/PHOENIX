// B234 subplan 13: datatype-catalog helpers for the DSL data model
// (include/dsl/kernel_format.hpp).

#include "dsl/kernel_format.hpp"

#include <cstdint>

namespace PHOENIX::DSL {

const char* vectorTypeName( VectorType t ) {
    switch ( t ) {
        case VectorType::Int32: return "int32";
        case VectorType::Int64: return "int64";
        case VectorType::Float16: return "float16";
        case VectorType::Float32: return "float32";
        case VectorType::Float64: return "float64";
        case VectorType::Complex32: return "complex32";
        case VectorType::Complex64: return "complex64";
    }
    return "?";
}

std::string slangElementType( VectorType t ) {
    switch ( t ) {
        case VectorType::Int32: return "int";
        case VectorType::Int64: return "int64_t";
        case VectorType::Float16: return "half";
        case VectorType::Float32: return "float";
        case VectorType::Float64: return "double";
        case VectorType::Complex32: return "complex<float>";
        case VectorType::Complex64: return "complex<double>";
    }
    return "?";
}

const char* vectorMemberName( VectorType t ) {
    return vectorTypeName( t ); // members are named after the catalog type
}

bool vectorTypeFromString( const std::string& s, VectorType& out ) {
    for ( VectorType t : kCanonicalVectorOrder )
        if ( s == vectorTypeName( t ) ) {
            out = t;
            return true;
        }
    return false;
}

int vectorRank( VectorType t ) {
    // A single rank scale shared by real, int and complex (rank is comparable
    // within a family; int precision is not subject to the fp ceiling).
    switch ( t ) {
        case VectorType::Int32: return 0;
        case VectorType::Int64: return 1;
        case VectorType::Float16: return 0;
        case VectorType::Float32: return 1;
        case VectorType::Float64: return 2;
        case VectorType::Complex32: return 1;
        case VectorType::Complex64: return 2;
    }
    return -1;
}

bool sameFamily( VectorType a, VectorType b ) {
    const auto fam = []( VectorType t ) -> int {
        switch ( t ) {
            case VectorType::Int32:
            case VectorType::Int64: return 0;
            case VectorType::Float16:
            case VectorType::Float32:
            case VectorType::Float64: return 1;
            case VectorType::Complex32:
            case VectorType::Complex64: return 2;
        }
        return -1;
    };
    return fam( a ) == fam( b );
}

const char* precisionCeilingName( PrecisionCeiling c ) {
    switch ( c ) {
        case PrecisionCeiling::FP16: return "fp16";
        case PrecisionCeiling::FP32: return "fp32";
        case PrecisionCeiling::FP64: return "fp64";
    }
    return "?";
}

} // namespace PHOENIX::DSL
