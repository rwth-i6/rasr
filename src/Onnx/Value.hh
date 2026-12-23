/*
 * Copyright 2022 AppTek LLC. All rights reserved.
 */
#ifndef _ONNX_TENSOR_HH
#define _ONNX_TENSOR_HH

#include <onnxruntime_cxx_api.h>

#include <Math/FastMatrix.hh>
#include <Math/FastVector.hh>

#include "Device.hh"

namespace Onnx {

class DeviceCachedValue;
class Session;

enum class ValueType : int {
    EMPTY = -1,

    UNKNOWN      = ONNX_TYPE_UNKNOWN,
    TENSOR       = ONNX_TYPE_TENSOR,
    SEQUENCE     = ONNX_TYPE_SEQUENCE,
    MAP          = ONNX_TYPE_MAP,
    OPAQUE       = ONNX_TYPE_OPAQUE,
    SPARSETENSOR = ONNX_TYPE_SPARSETENSOR,
    OPTIONAL     = ONNX_TYPE_OPTIONAL,
};

enum class ValueDataType : int {
    EMPTY = -1,

    FLOAT      = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
    UINT8      = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
    INT8       = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8,
    UINT16     = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16,
    INT16      = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16,
    INT32      = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,
    INT64      = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
    STRING     = ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING,
    BOOL       = ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL,
    FLOAT16    = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
    DOUBLE     = ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE,
    UINT32     = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32,
    UINT64     = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64,
    COMPLEX64  = ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX64,
    COMPLEX128 = ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX128,
    BFLOAT16   = ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16,
};

// Where the data of a tensor is (or should be) stored
enum class MemoryLocation : int {
    DEFAULT,  // decided by the callee, see `Session::run`
    HOST,
    DEVICE,  // CUDA device memory
};

class Value {
public:
    friend DeviceCachedValue;
    friend Session;

    template<typename... Args>
    static Value create(Args... value);

    template<typename T>
    static Value createEmpty(std::initializer_list<int64_t> dim);

    template<typename T>
    static Value createEmpty(std::vector<int64_t> const& dim);

    template<typename T>
    static Value zeros(std::initializer_list<int64_t> dim);

    template<typename T>
    static Value zeros(std::vector<int64_t> const& dim);

    static Value concat(Value const& a, Value const& b, int axis);
    static Value concat(std::vector<Value const*> const& values, int axis);

    Value();
    Value(Value const& other);
    Value(Value&& value) noexcept;
    ~Value() = default;

    bool empty() const;

    Value& operator=(Value&& other) noexcept;

    /* -------------------- Getters -------------------- */

    int           numDims() const;
    int64_t       dimSize(int d) const;
    std::string   dimInfo() const;  // usefull for debugging, format: Shape<dim0, dim1, ...>
    ValueType     type() const;
    std::string   typeName() const;
    ValueDataType dataType() const;
    std::string   dataTypeName() const;

    template<typename T>
    void get(Math::FastMatrix<T>& mat, bool transpose = false) const;

    template<typename T>
    void get(std::vector<Math::FastMatrix<T>>& batches, bool transpose = false) const;

    template<typename T>
    void get(Math::FastVector<T>& vec) const;

    template<typename T>
    void get(std::vector<T>& vec) const;

    template<typename T>
    void get(T& val) const;

    // getters for a subset of the data (1-dim subset)

    template<typename T>
    void get(size_t dim0_idx, Math::FastMatrix<T>& mat, bool transpose = false) const;

    template<typename T>
    void get(size_t dim0_idx, Math::FastVector<T>& vec) const;

    template<typename T>
    void get(size_t dim0_idx, std::vector<T>& vec) const;

    template<typename T>
    void get(size_t dim0_idx, T& val) const;

    // getters for a subset of the data (2-dim subset)

    template<typename T>
    void get(size_t dim0_idx, size_t dim1_idx, Math::FastVector<T>& vec) const;

    template<typename T>
    void get(size_t dim0_idx, size_t dim1_idx, std::vector<T>& vec) const;

    template<typename T>
    void get(size_t dim0_idx, size_t dim1_idx, T& val) const;

    // raw data access

    template<typename T>
    T* data();

    template<typename T>
    T const* data() const;

    template<typename T>
    T* data(size_t dim0_idx);

    template<typename T>
    T const* data(size_t dim0_idx) const;

    template<typename T>
    T* data(size_t dim0_idx, size_t dim1_idx);

    template<typename T>
    T const* data(size_t dim0_idx, size_t dim1_idx) const;

    template<typename T>
    T* data(size_t dim0_idx, size_t dim1_idx, size_t dim2_idx);

    template<typename T>
    T const* data(size_t dim0_idx, size_t dim1_idx, size_t dim2_idx) const;

    Value slice(int64_t start, int64_t end, int axis);

    Value slice(std::vector<int64_t> const& start, std::vector<int64_t> const& end);

    /* -------------------- Setters -------------------- */

    template<typename T>
    void set(Math::FastMatrix<T> const& mat, bool transpose = false);

    template<typename T>
    void set(std::vector<Math::FastMatrix<T>> const& batches, bool transpose = false);

    template<typename T>
    void set(Math::FastVector<T> const& vec);

    template<typename T>
    void set(std::vector<T> const& vec);

    template<typename T>
    void set(T const* data, std::vector<int64_t> const& shape);

    template<typename T>
    void set(T const& val);

    template<typename T>
    void save(std::string const& path) const;

    /* -------------------- Memory location -------------------- */

    // Whether the tensor data is in device memory (of any device other than the host)
    bool isOnDevice() const;

    // Device of the tensor data
    DeviceType deviceType() const;
    int        deviceIndex() const;

    // Whether the tensor data is in memory of the given device (for CPU: in host memory)
    bool isOnDevice(DeviceType deviceType, int deviceIndex = 0) const;

    // Copy of the tensor in host memory (a plain copy for host tensors)
    Value toHost() const;

    // Tensor over the same data (host or device memory) without copying it and without taking ownership
    // This value must stay alive and unchanged as long as the view is used
    Value view() const;

    // Raw data pointer regardless of the memory location, i.e. a device pointer for tensors on the device
    template<typename T>
    T* rawData();

    template<typename T>
    T const* rawData() const;

    /*
     * Wrap existing memory of the given device as a tensor, without taking ownership.
     * The memory must stay valid as long as the returned value is used (including session runs with it).
     * To use it as a session input, pass the session's device (`Session::deviceType()` and `Session::deviceIndex()`).
     */
    template<typename T>
    static Value wrapDeviceMemory(T* data, std::vector<int64_t> const& dim, DeviceType deviceType, int deviceIndex = 0);

protected:
    Ort::Value value_;

    Value(Ort::Value&& value);

    template<typename T>
    void copyFrom(Ort::Value const& v);

    // Aborts with a clear message if the tensor data is in device memory
    void requireOnHost() const;

    Ort::Value const* rawValue() const;
};

// Implementations for some of Values functions (which likely can be inlined)

template<typename... Args>
inline Value Value::create(Args... value) {
    Value res;
    res.set(std::forward<Args>(value)...);
    return res;
}

inline Value::Value()
        : value_(nullptr) {
}

inline Value::Value(Value&& value) noexcept
        : value_(std::move(value.value_)) {
}

inline bool Value::empty() const {
    return value_ == nullptr or not value_.HasValue();
}

inline Value& Value::operator=(Value&& other) noexcept {
    value_ = std::move(other.value_);
    return *this;
}

inline int Value::numDims() const {
    if (empty() or not value_.IsTensor()) {
        return -1;
    }
    Ort::TensorTypeAndShapeInfo info = value_.GetTensorTypeAndShapeInfo();

    return static_cast<int>(info.GetDimensionsCount());
}

inline int64_t Value::dimSize(int d) const {
    if (not value_.IsTensor()) {
        return -1;
    }

    Ort::TensorTypeAndShapeInfo info = value_.GetTensorTypeAndShapeInfo();
    std::vector<int64_t>        dims = info.GetShape();
    if (d >= 0 and d <= static_cast<int64_t>(info.GetDimensionsCount())) {
        return dims[d];
    }

    return -1;
}

inline Value::Value(Ort::Value&& value)
        : value_(nullptr) {
    value_ = std::move(value);
}

}  // namespace Onnx

#endif  // _ONNX_TENSOR_HH
