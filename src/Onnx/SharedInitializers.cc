/** Copyright 2026 RWTH Aachen University. All rights reserved.
 *
 *  Licensed under the RWTH ASR License (the "License");
 *  you may not use this file except in compliance with the License.
 *  You may obtain a copy of the License at
 *
 *      http://www.hltpr.rwth-aachen.de/rwth-asr/rwth-asr-license.html
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 */

#include "SharedInitializers.hh"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef MODULE_CUDA
#include <cuda_runtime.h>
#endif

#include <Core/Protobuf.hh>

namespace {

std::unexpected<Core::Status> makeError(Core::StatusCode code, std::string message) {
    return std::unexpected(Core::Status(code, std::move(message)));
}

struct MappedData {
    uint8_t const* data = nullptr;
    size_t         size = 0;

    virtual ~MappedData() = default;

    // Hint that the data will be read sequentially soon, to get large read-ahead from (network) file systems
    virtual void willNeed() const {}
    // Drop the resident pages, they are read again from the file (or page cache) on the next access
    virtual void dontNeed() const {}
};

// Identifies a file independently of the path by which it is opened
struct FileId {
    dev_t device;
    ino_t inode;

    auto operator<=>(FileId const&) const = default;
};

struct OpenFile {
    int      fd;
    FileId   id;
    uint64_t size;

    static Core::Expected<std::unique_ptr<OpenFile>> open(std::filesystem::path const& path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            return makeError(Core::StatusCode::NotFound, "failed to open ONNX data file " + path.string() + ": " + std::strerror(errno));
        }
        std::unique_ptr<OpenFile> file(new OpenFile(fd));  // closes the file also on errors

        struct stat statBuffer;
        if (fstat(fd, &statBuffer) != 0 or statBuffer.st_size < 0) {
            return makeError(Core::StatusCode::Internal, "failed to determine size of ONNX data file " + path.string());
        }
        file->id   = {statBuffer.st_dev, statBuffer.st_ino};
        file->size = static_cast<uint64_t>(statBuffer.st_size);
        return file;
    }

    OpenFile(OpenFile const&)            = delete;
    OpenFile& operator=(OpenFile const&) = delete;

    ~OpenFile() {
        close(fd);
    }

private:
    explicit OpenFile(int fd)
            : fd(fd), id(), size(0ul) {}
};

struct MappedFileData : MappedData {
    void*  mapping;
    size_t mappingLength;

    // The mapping keeps its own reference to the file, so the file may be closed afterwards
    static Core::Expected<std::unique_ptr<MappedFileData>> map(OpenFile const& file, std::filesystem::path const& path, uint64_t offset, uint64_t length) {
        if (offset > file.size or length > file.size - offset) {
            return makeError(Core::StatusCode::OutOfRange, "data at offset " + std::to_string(offset) + " with length " + std::to_string(length) +
                                                                   " exceeds ONNX data file " + path.string());
        }

        long pageSize = sysconf(_SC_PAGESIZE);
        if (pageSize <= 0) {
            return makeError(Core::StatusCode::Internal, "failed to determine page size for mmap");
        }

        uint64_t pageOffset    = offset % static_cast<uint64_t>(pageSize);
        uint64_t mapOffset     = offset - pageOffset;
        size_t   mappingLength = static_cast<size_t>(length + pageOffset);
        void*    mapping       = mmap(nullptr, mappingLength, PROT_READ, MAP_PRIVATE, file.fd, static_cast<off_t>(mapOffset));
        if (mapping == MAP_FAILED) {
            return makeError(Core::StatusCode::Internal, "failed to mmap ONNX data file " + path.string() + ": " + std::strerror(errno));
        }
        return std::unique_ptr<MappedFileData>(new MappedFileData(mapping, mappingLength, pageOffset, static_cast<size_t>(length)));
    }

    MappedFileData(MappedFileData const&)            = delete;
    MappedFileData& operator=(MappedFileData const&) = delete;

    void willNeed() const override {
        madvise(mapping, mappingLength, MADV_SEQUENTIAL);
        madvise(mapping, mappingLength, MADV_WILLNEED);
    }

    void dontNeed() const override {
        madvise(mapping, mappingLength, MADV_NORMAL);  // later accesses by ONNX Runtime are not necessarily sequential
        madvise(mapping, mappingLength, MADV_DONTNEED);
    }

    ~MappedFileData() override {
        munmap(mapping, mappingLength);
    }

private:
    MappedFileData(void* mapping, size_t mappingLength, size_t dataOffset, size_t dataSize)
            : mapping(mapping), mappingLength(mappingLength) {
        data = static_cast<uint8_t const*>(mapping) + dataOffset;
        size = dataSize;
    }
};

// Initializer whose data is stored in an external data file
struct ExternalInitializer {
    std::string               name;
    ONNXTensorElementDataType dataType = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    std::vector<int64_t>      shape;
    std::filesystem::path     location;
    uint64_t                  offset = 0ul;
    size_t                    bytes  = 0ul;
};

size_t elementSize(ONNXTensorElementDataType type) {
    switch (type) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
            return 4;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
            return 1;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
            return 2;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX64:
            return 8;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX128:
            return 16;
        default:
            return 0;
    }
}

Core::Expected<size_t> tensorByteSize(ExternalInitializer const& initializer) {
    size_t elems = 1;
    for (int64_t dim : initializer.shape) {
        if (dim < 0) {
            return makeError(Core::StatusCode::InvalidFileFormat, "initializer " + initializer.name + " has a negative dimension");
        }
        elems *= static_cast<size_t>(dim);
    }
    return elems * elementSize(initializer.dataType);
}

// Entry of the external data description of a tensor, e.g. ("offset", "4096")
Core::Expected<std::pair<std::string, std::string>> parseExternalDataEntry(std::string_view message) {
    std::pair<std::string, std::string> entry;
    TRY(Core::forEachProtobufField(message, [&](Core::ProtobufField const& field) {
        if (field.number == 1 and field.wireType == 2) {
            entry.first = field.bytes;
        }
        else if (field.number == 2 and field.wireType == 2) {
            entry.second = field.bytes;
        }
        return Core::Status();
    }));
    return entry;
}

// Number stored as text in the external data description of an initializer
Core::Expected<uint64_t> parseNumber(ExternalInitializer const& initializer, std::string const& text) {
    uint64_t number        = 0ul;
    auto const [end, code] = std::from_chars(text.data(), text.data() + text.size(), number);
    if (code != std::errc() or end != text.data() + text.size()) {
        return makeError(Core::StatusCode::InvalidFileFormat, "initializer " + initializer.name + " has an invalid external offset or length '" + text + "'");
    }
    return number;
}

// Returns no initializer if the tensor is not stored in an external data file or can't be shared
Core::Expected<std::optional<ExternalInitializer>> parseTensor(std::string_view message, std::filesystem::path const& modelDir) {
    ExternalInitializer                          initializer;
    std::unordered_map<std::string, std::string> externalData;
    bool                                         isExternal = false;

    TRY(Core::forEachProtobufField(message, [&](Core::ProtobufField const& field) -> Core::Status {
        if (field.number == 1 and field.wireType == 0) {
            initializer.shape.push_back(static_cast<int64_t>(field.varint));
        }
        else if (field.number == 1 and field.wireType == 2) {
            size_t position = 0ul;
            while (position < field.bytes.size()) {
                u64 dim;
                if (not Core::readProtobufVarint(field.bytes, position, dim)) {
                    return Core::Status(Core::StatusCode::InvalidFileFormat, "malformed tensor shape");
                }
                initializer.shape.push_back(static_cast<int64_t>(dim));
            }
        }
        else if (field.number == 2 and field.wireType == 0) {
            initializer.dataType = static_cast<ONNXTensorElementDataType>(field.varint);
        }
        else if (field.number == 8 and field.wireType == 2) {
            initializer.name = field.bytes;
        }
        else if (field.number == 13 and field.wireType == 2) {
            externalData.insert(TRY(parseExternalDataEntry(field.bytes)));
        }
        else if (field.number == 14 and field.wireType == 0) {
            isExternal = field.varint == 1;  // data_location == EXTERNAL
        }
        return {};
    }));

    auto locationIter = externalData.find("location");
    if (not isExternal or locationIter == externalData.end() or initializer.name.empty() or initializer.dataType == ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED) {
        return std::nullopt;
    }

    initializer.bytes = TRY(tensorByteSize(initializer));
    if (initializer.bytes == 0) {
        return std::nullopt;
    }

    initializer.location = modelDir / locationIter->second;
    if (auto iter = externalData.find("offset"); iter != externalData.end()) {
        initializer.offset = TRY(parseNumber(initializer, iter->second));
    }
    if (auto iter = externalData.find("length"); iter != externalData.end() and TRY(parseNumber(initializer, iter->second)) != initializer.bytes) {
        return makeError(Core::StatusCode::InvalidFileFormat, "initializer " + initializer.name + " has " + iter->second +
                                                                      " bytes but shape and dtype imply " + std::to_string(initializer.bytes));
    }

    return initializer;
}

Core::Expected<std::vector<ExternalInitializer>> parseExternalInitializers(std::filesystem::path const& modelPath) {
    auto             modelFile = TRY(OpenFile::open(modelPath));
    auto             modelData = TRY(MappedFileData::map(*modelFile, modelPath, 0ul, modelFile->size));
    std::string_view model(reinterpret_cast<char const*>(modelData->data), modelData->size);

    std::vector<ExternalInitializer> initializers;

    // Models in ORT format are flatbuffers with this file identifier, they are left to ONNX Runtime
    if (model.substr(0ul, 8ul).ends_with("ORTM")) {
        return initializers;
    }

    auto visitGraph = [&](Core::ProtobufField const& field) -> Core::Status {
        if (field.number == 5 and field.wireType == 2) {
            auto initializer = TRY(parseTensor(field.bytes, modelPath.parent_path()));
            if (initializer) {
                initializers.push_back(std::move(*initializer));
            }
        }
        return {};
    };
    TRY(Core::forEachProtobufField(model, [&](Core::ProtobufField const& field) -> Core::Status {
        if (field.number == 7 and field.wireType == 2) {
            return Core::forEachProtobufField(field.bytes, visitGraph);
        }
        return {};
    }));
    return initializers;
}

/*
 * ONNX Runtime allocates initializers with this alignment and its CPU kernels may rely on it. Large tensors in external
 * data files usually start at a page boundary, but exporters do not align all of them.
 */
constexpr size_t initializerAlignment = 64ul;

// Aligned copy of tensor data, used on CPU for data which cannot be used in place
struct AlignedCopyData : MappedData {
    static Core::Expected<std::unique_ptr<AlignedCopyData>> copy(MappedData const& source) {
        size_t allocationSize = (source.size + initializerAlignment - 1ul) / initializerAlignment * initializerAlignment;
        void*  buffer         = std::aligned_alloc(initializerAlignment, allocationSize);
        if (buffer == nullptr) {
            return makeError(Core::StatusCode::ResourceExhausted, "failed to allocate " + std::to_string(allocationSize) + " bytes for shared initializer");
        }
        std::memcpy(buffer, source.data, source.size);
        return std::unique_ptr<AlignedCopyData>(new AlignedCopyData(static_cast<uint8_t const*>(buffer), source.size));
    }

    AlignedCopyData(AlignedCopyData const&)            = delete;
    AlignedCopyData& operator=(AlignedCopyData const&) = delete;

    ~AlignedCopyData() override {
        std::free(const_cast<uint8_t*>(data));
    }

private:
    AlignedCopyData(uint8_t const* buffer, size_t bufferSize) {
        data = buffer;
        size = bufferSize;
    }
};

#ifdef MODULE_CUDA
struct CudaBuffer {
    void* ptr;

    // Allocates the buffer on the current device and copies the data to it
    static Core::Expected<std::unique_ptr<CudaBuffer>> copy(void const* hostData, size_t size) {
        void* ptr = nullptr;
        if (cudaMalloc(&ptr, size) != cudaSuccess) {
            return makeError(Core::StatusCode::ResourceExhausted, "failed to allocate " + std::to_string(size) + " bytes of CUDA memory for shared initializer");
        }
        std::unique_ptr<CudaBuffer> buffer(new CudaBuffer(ptr));  // frees the memory also on errors
        if (cudaMemcpy(ptr, hostData, size, cudaMemcpyHostToDevice) != cudaSuccess) {
            return makeError(Core::StatusCode::Internal, "failed to copy shared initializer to CUDA device");
        }
        return buffer;
    }

    CudaBuffer(CudaBuffer const&)            = delete;
    CudaBuffer& operator=(CudaBuffer const&) = delete;

    ~CudaBuffer() {
        cudaFree(ptr);
    }

private:
    explicit CudaBuffer(void* ptr)
            : ptr(ptr) {}
};
#endif

bool isCuda(Onnx::ExecutionProviderType provider) {
    return provider == Onnx::ExecutionProviderType::cuda;
}

Core::Status ortError(Ort::Exception const& e) {
    return Core::Status(Core::StatusCode::Internal, std::string("ONNX Runtime error: ") + e.what());
}

// Tensor using `buffer`, which is in the memory of the execution provider's device
Core::Expected<Ort::Value> createTensor(ExternalInitializer const& initializer, void* buffer, Onnx::ExecutionProviderType provider, int cudaDevice) {
    try {
        auto memoryInfo = isCuda(provider) ? Ort::MemoryInfo("Cuda", OrtDeviceAllocator, cudaDevice, OrtMemTypeDefault)
                                           : Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
        return Ort::Value::CreateTensor(memoryInfo, buffer, initializer.bytes, initializer.shape.data(), initializer.shape.size(), initializer.dataType);
    }
    catch (Ort::Exception const& e) {
        return std::unexpected(ortError(e));
    }
}

/*
 * One shared initializer tensor. On CPU the tensor points directly into the memory-mapped external data file
 * (data which is not aligned is copied), on CUDA it owns a device copy.
 */
struct SharedInitializer {
    size_t                      bytes = 0ul;
    std::shared_ptr<MappedData> hostData;  // only on CPU
#ifdef MODULE_CUDA
    std::unique_ptr<CudaBuffer> deviceData;
#endif
    Ort::Value value{nullptr};  // declared last so it is released before the buffer it refers to

    // On CUDA, the buffer is allocated on the current device, which must be `cudaDevice`
    static Core::Expected<std::shared_ptr<SharedInitializer>> load(ExternalInitializer const& initializer, OpenFile const& file, Onnx::ExecutionProviderType provider, int cudaDevice) {
        auto result      = std::make_shared<SharedInitializer>();
        result->bytes    = initializer.bytes;
        result->hostData = TRY(MappedFileData::map(file, initializer.location, initializer.offset, initializer.bytes));

        void* buffer = nullptr;
        if (isCuda(provider)) {
#ifdef MODULE_CUDA
            result->hostData->willNeed();
            result->deviceData = TRY(CudaBuffer::copy(result->hostData->data, result->bytes));
            buffer             = result->deviceData->ptr;
            result->hostData.reset();
#else
            return makeError(Core::StatusCode::FailedPrecondition, "CUDA shared initializers require RASR to be compiled with MODULE_CUDA");
#endif
        }
        else {
            if (reinterpret_cast<uintptr_t>(result->hostData->data) % initializerAlignment != 0ul) {
                result->hostData = TRY(AlignedCopyData::copy(*result->hostData));
            }
            buffer = const_cast<uint8_t*>(result->hostData->data);
        }
        result->value = TRY(createTensor(initializer, buffer, provider, cudaDevice));
        return result;
    }
};

/*
 * With the CUDA execution provider small integer tensors are typically shape information consumed on the CPU,
 * so a CUDA copy would not be used by ONNX Runtime anyway.
 */
bool isShareable(ExternalInitializer const& initializer, Onnx::ExecutionProviderType provider) {
    if (isCuda(provider)) {
        switch (initializer.dataType) {
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
                return false;
            default:
                break;
        }
    }
    return true;
}

struct InitializerKey {
    Onnx::ExecutionProviderType provider;
    int                         cudaDevice;
    FileId                      file;
    uint64_t                    offset;
    ONNXTensorElementDataType   dataType;
    std::vector<int64_t>        shape;

    auto operator<=>(InitializerKey const&) const = default;
};

// Process-wide registry of the shared initializers and pre-packed weights containers alive
struct Registry {
    std::mutex                                                 mutex;
    std::map<InitializerKey, std::weak_ptr<SharedInitializer>> initializers;
    std::map<std::tuple<Onnx::ExecutionProviderType, int, std::vector<FileId>>,
             std::weak_ptr<Ort::PrepackedWeightsContainer>>
            prepackedWeightsContainers;
};

Registry& registry() {
    static Registry instance;
    return instance;
}

template<typename Map>
void removeExpired(Map& map) {
    std::erase_if(map, [](auto const& entry) { return entry.second.expired(); });
}

}  // namespace

namespace Onnx {

struct SharedInitializers::Impl {
    Statistics                                      statistics;
    std::vector<std::shared_ptr<SharedInitializer>> initializers;
    std::shared_ptr<Ort::PrepackedWeightsContainer> prepackedWeightsContainer;
};

SharedInitializers::SharedInitializers()
        : impl_(std::make_unique<Impl>()) {}

SharedInitializers::~SharedInitializers() = default;

Core::Expected<std::unique_ptr<SharedInitializers>> SharedInitializers::create(std::string const& modelFile, ExecutionProviderType provider, int cudaDevice, Ort::SessionOptions& sessionOptions) {
    auto externalInitializers = TRY(parseExternalInitializers(modelFile));
    if (not isCuda(provider)) {
        cudaDevice = 0;
    }

    std::unique_ptr<SharedInitializers>                        result(new SharedInitializers());
    Impl&                                                      impl = *result->impl_;
    std::vector<std::string const*>                            names;
    std::unordered_set<std::string>                            addedNames;
    std::vector<FileId>                                        files;
    std::map<std::filesystem::path, std::unique_ptr<OpenFile>> openFiles;

    Registry&                   reg = registry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    removeExpired(reg.initializers);
    removeExpired(reg.prepackedWeightsContainers);

    for (auto const& initializer : externalInitializers) {
        if (not isShareable(initializer, provider) or not addedNames.insert(initializer.name).second) {
            continue;
        }

        auto& file = openFiles[initializer.location];
        if (not file) {
            file = TRY(OpenFile::open(initializer.location));
        }

        auto& entry  = reg.initializers[{provider, cudaDevice, file->id, initializer.offset, initializer.dataType, initializer.shape}];
        auto  shared = entry.lock();
        if (shared) {
            impl.statistics.sharedInitializers += 1ul;
            impl.statistics.sharedBytes += shared->bytes;
        }
        else {
            shared = TRY(SharedInitializer::load(initializer, *file, provider, cudaDevice));
            entry  = shared;
            impl.statistics.newInitializers += 1ul;
            impl.statistics.newBytes += shared->bytes;
        }
        impl.initializers.push_back(shared);
        names.push_back(&initializer.name);
        files.push_back(file->id);
    }

    if (impl.initializers.empty()) {
        return nullptr;
    }

    std::sort(files.begin(), files.end());
    files.erase(std::unique(files.begin(), files.end()), files.end());
    auto& container = reg.prepackedWeightsContainers[{provider, cudaDevice, std::move(files)}];

    // Register the initializers only once all of them were loaded, so a failure to load one leaves the session options unchanged
    try {
        for (size_t i = 0ul; i < names.size(); ++i) {
            sessionOptions.AddInitializer(names[i]->c_str(), impl.initializers[i]->value);
        }

        impl.prepackedWeightsContainer = container.lock();
        if (not impl.prepackedWeightsContainer) {
            impl.prepackedWeightsContainer = std::make_shared<Ort::PrepackedWeightsContainer>();
            container                      = impl.prepackedWeightsContainer;
        }
    }
    catch (Ort::Exception const& e) {
        return std::unexpected(ortError(e));
    }

    return result;
}

SharedInitializers::Statistics const& SharedInitializers::statistics() const {
    return impl_->statistics;
}

OrtPrepackedWeightsContainer* SharedInitializers::prepackedWeightsContainer() const {
    return *impl_->prepackedWeightsContainer;
}

void SharedInitializers::releaseHostPages() {
    for (auto const& initializer : impl_->initializers) {
        if (initializer->hostData) {
            initializer->hostData->dontNeed();
        }
    }
}

}  // namespace Onnx
