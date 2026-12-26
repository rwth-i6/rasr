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
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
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

namespace {

using ByteView = std::pair<uint8_t const*, size_t>;

struct ProtoReader {
    uint8_t const* cur;
    uint8_t const* end;

    explicit ProtoReader(ByteView view)
            : cur(view.first), end(view.first + view.second) {}

    bool eof() const {
        return cur == end;
    }

    uint64_t readVarint() {
        uint64_t value = 0;
        for (int shift = 0; shift < 64; shift += 7) {
            if (cur == end) {
                throw std::runtime_error("unexpected end of protobuf varint");
            }
            uint8_t byte = *cur++;
            value |= uint64_t(byte & 0x7f) << shift;
            if ((byte & 0x80) == 0) {
                return value;
            }
        }
        throw std::runtime_error("invalid protobuf varint");
    }

    ByteView readBytes() {
        uint64_t length = readVarint();
        if (static_cast<uint64_t>(end - cur) < length) {
            throw std::runtime_error("unexpected end of protobuf bytes field");
        }
        ByteView view(cur, static_cast<size_t>(length));
        cur += length;
        return view;
    }

    void skip(uint32_t wireType) {
        switch (wireType) {
            case 0:
                readVarint();
                break;
            case 1:
                requireBytes(8);
                cur += 8;
                break;
            case 2:
                readBytes();
                break;
            case 5:
                requireBytes(4);
                cur += 4;
                break;
            default:
                throw std::runtime_error("unsupported protobuf wire type");
        }
    }

    void requireBytes(size_t n) const {
        if (static_cast<size_t>(end - cur) < n) {
            throw std::runtime_error("unexpected end of protobuf fixed field");
        }
    }
};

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
    int      fd = -1;
    FileId   id;
    uint64_t size = 0ul;

    explicit OpenFile(std::filesystem::path const& path)
            : fd(open(path.c_str(), O_RDONLY)) {
        if (fd < 0) {
            throw std::runtime_error("failed to open ONNX data file " + path.string());
        }
        struct stat statBuffer;
        if (fstat(fd, &statBuffer) != 0 or statBuffer.st_size < 0) {
            close(fd);
            throw std::runtime_error("failed to determine size of ONNX data file " + path.string());
        }
        id   = {statBuffer.st_dev, statBuffer.st_ino};
        size = static_cast<uint64_t>(statBuffer.st_size);
    }

    OpenFile(OpenFile const&)            = delete;
    OpenFile& operator=(OpenFile const&) = delete;

    ~OpenFile() {
        close(fd);
    }
};

struct MappedFileData : MappedData {
    void*  mapping       = MAP_FAILED;
    size_t mappingLength = 0;

    // The mapping keeps its own reference to the file, so the file may be closed afterwards
    MappedFileData(OpenFile const& file, std::filesystem::path const& path, uint64_t offset, uint64_t length) {
        if (offset > file.size or length > file.size - offset) {
            throw std::runtime_error("data at offset " + std::to_string(offset) + " with length " + std::to_string(length) +
                                     " exceeds ONNX data file " + path.string());
        }

        long pageSize = sysconf(_SC_PAGESIZE);
        if (pageSize <= 0) {
            throw std::runtime_error("failed to determine page size for mmap");
        }

        uint64_t pageOffset = offset % static_cast<uint64_t>(pageSize);
        uint64_t mapOffset  = offset - pageOffset;
        mappingLength       = static_cast<size_t>(length + pageOffset);
        mapping             = mmap(nullptr, mappingLength, PROT_READ, MAP_PRIVATE, file.fd, static_cast<off_t>(mapOffset));
        if (mapping == MAP_FAILED) {
            throw std::runtime_error("failed to mmap ONNX data file " + path.string());
        }

        data = static_cast<uint8_t const*>(mapping) + pageOffset;
        size = static_cast<size_t>(length);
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
        if (mapping != MAP_FAILED) {
            munmap(mapping, mappingLength);
        }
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

std::string bytesToString(ByteView view) {
    return std::string(reinterpret_cast<char const*>(view.first), view.second);
}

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

size_t tensorByteSize(ExternalInitializer const& initializer) {
    size_t elems = 1;
    for (int64_t dim : initializer.shape) {
        if (dim < 0) {
            throw std::runtime_error("initializer " + initializer.name + " has a negative dimension");
        }
        elems *= static_cast<size_t>(dim);
    }
    return elems * elementSize(initializer.dataType);
}

std::unordered_map<std::string, std::string> parseExternalData(ByteView view) {
    std::unordered_map<std::string, std::string> result;
    ProtoReader                                  reader(view);
    std::string                                  key;
    std::string                                  value;

    while (not reader.eof()) {
        uint64_t tag      = reader.readVarint();
        uint32_t field    = static_cast<uint32_t>(tag >> 3);
        uint32_t wireType = static_cast<uint32_t>(tag & 0x7);
        if (wireType == 2 and field == 1) {
            key = bytesToString(reader.readBytes());
        }
        else if (wireType == 2 and field == 2) {
            value = bytesToString(reader.readBytes());
        }
        else {
            reader.skip(wireType);
        }
    }

    if (not key.empty()) {
        result.emplace(std::move(key), std::move(value));
    }
    return result;
}

std::optional<ExternalInitializer> parseTensor(ByteView view, std::filesystem::path const& modelDir) {
    ProtoReader                                  reader(view);
    ExternalInitializer                          initializer;
    std::unordered_map<std::string, std::string> externalData;
    bool                                         isExternal = false;

    while (not reader.eof()) {
        uint64_t tag      = reader.readVarint();
        uint32_t field    = static_cast<uint32_t>(tag >> 3);
        uint32_t wireType = static_cast<uint32_t>(tag & 0x7);

        if (field == 1 and wireType == 0) {
            initializer.shape.push_back(static_cast<int64_t>(reader.readVarint()));
        }
        else if (field == 1 and wireType == 2) {
            ProtoReader packed(reader.readBytes());
            while (not packed.eof()) {
                initializer.shape.push_back(static_cast<int64_t>(packed.readVarint()));
            }
        }
        else if (field == 2 and wireType == 0) {
            initializer.dataType = static_cast<ONNXTensorElementDataType>(reader.readVarint());
        }
        else if (field == 8 and wireType == 2) {
            initializer.name = bytesToString(reader.readBytes());
        }
        else if (field == 13 and wireType == 2) {
            auto entry = parseExternalData(reader.readBytes());
            externalData.insert(entry.begin(), entry.end());
        }
        else if (field == 14 and wireType == 0) {
            isExternal = reader.readVarint() == 1;  // data_location == EXTERNAL
        }
        else {
            reader.skip(wireType);
        }
    }

    auto locationIter = externalData.find("location");
    if (not isExternal or locationIter == externalData.end() or initializer.name.empty() or initializer.dataType == ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED) {
        return std::nullopt;
    }

    initializer.bytes = tensorByteSize(initializer);
    if (initializer.bytes == 0) {
        return std::nullopt;
    }

    initializer.location = modelDir / locationIter->second;
    if (auto iter = externalData.find("offset"); iter != externalData.end()) {
        initializer.offset = std::stoull(iter->second);
    }
    if (auto iter = externalData.find("length"); iter != externalData.end() and std::stoull(iter->second) != initializer.bytes) {
        throw std::runtime_error("initializer " + initializer.name + " has " + iter->second + " bytes but shape and dtype imply " +
                                 std::to_string(initializer.bytes));
    }

    return initializer;
}

void parseGraph(ByteView view, std::filesystem::path const& modelDir, std::vector<ExternalInitializer>& initializers) {
    ProtoReader reader(view);
    while (not reader.eof()) {
        uint64_t tag      = reader.readVarint();
        uint32_t field    = static_cast<uint32_t>(tag >> 3);
        uint32_t wireType = static_cast<uint32_t>(tag & 0x7);
        if (field == 5 and wireType == 2) {
            auto initializer = parseTensor(reader.readBytes(), modelDir);
            if (initializer) {
                initializers.push_back(std::move(*initializer));
            }
        }
        else {
            reader.skip(wireType);
        }
    }
}

std::vector<ExternalInitializer> parseExternalInitializers(std::filesystem::path const& modelPath) {
    OpenFile       modelFile(modelPath);
    MappedFileData modelData(modelFile, modelPath, 0ul, modelFile.size);

    std::vector<ExternalInitializer> initializers;

    // Models in ORT format are flatbuffers with this file identifier, they are left to ONNX Runtime
    if (modelData.size >= 8ul and std::memcmp(modelData.data + 4, "ORTM", 4ul) == 0) {
        return initializers;
    }

    ProtoReader reader(ByteView(modelData.data, modelData.size));
    while (not reader.eof()) {
        uint64_t tag      = reader.readVarint();
        uint32_t field    = static_cast<uint32_t>(tag >> 3);
        uint32_t wireType = static_cast<uint32_t>(tag & 0x7);
        if (field == 7 and wireType == 2) {
            parseGraph(reader.readBytes(), modelPath.parent_path(), initializers);
        }
        else {
            reader.skip(wireType);
        }
    }
    return initializers;
}

/*
 * ONNX Runtime allocates initializers with this alignment and its CPU kernels may rely on it. Large tensors in external
 * data files usually start at a page boundary, but exporters do not align all of them.
 */
constexpr size_t initializerAlignment = 64ul;

// Aligned copy of tensor data, used on CPU for data which cannot be used in place
struct AlignedCopyData : MappedData {
    explicit AlignedCopyData(MappedData const& source) {
        size_t allocationSize = (source.size + initializerAlignment - 1ul) / initializerAlignment * initializerAlignment;
        void*  buffer         = std::aligned_alloc(initializerAlignment, allocationSize);
        if (buffer == nullptr) {
            throw std::runtime_error("failed to allocate " + std::to_string(allocationSize) + " bytes for shared initializer");
        }
        std::memcpy(buffer, source.data, source.size);
        data = static_cast<uint8_t const*>(buffer);
        size = source.size;
    }

    AlignedCopyData(AlignedCopyData const&)            = delete;
    AlignedCopyData& operator=(AlignedCopyData const&) = delete;

    ~AlignedCopyData() override {
        std::free(const_cast<uint8_t*>(data));
    }
};

#ifdef MODULE_CUDA
struct CudaBuffer {
    void* ptr = nullptr;

    CudaBuffer(void const* hostData, size_t size) {
        if (cudaMalloc(&ptr, size) != cudaSuccess) {
            ptr = nullptr;
            throw std::runtime_error("failed to allocate " + std::to_string(size) + " bytes of CUDA memory for shared initializer");
        }
        if (cudaMemcpy(ptr, hostData, size, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(ptr);
            ptr = nullptr;
            throw std::runtime_error("failed to copy shared initializer to CUDA device");
        }
    }

    CudaBuffer(CudaBuffer const&)            = delete;
    CudaBuffer& operator=(CudaBuffer const&) = delete;

    ~CudaBuffer() {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
    }
};
#endif

bool isCuda(Onnx::ExecutionProviderType provider) {
    return provider == Onnx::ExecutionProviderType::cuda;
}

Ort::MemoryInfo createMemoryInfo(Onnx::ExecutionProviderType provider, int cudaDevice) {
    if (isCuda(provider)) {
        return Ort::MemoryInfo("Cuda", OrtDeviceAllocator, cudaDevice, OrtMemTypeDefault);
    }
    return Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
}

/*
 * One shared initializer tensor. On CPU the tensor points directly into the memory-mapped external data file
 * (data which is not aligned is copied), on CUDA it owns a device copy.
 */
struct SharedInitializer {
    size_t                      bytes;
    std::shared_ptr<MappedData> hostData;  // only on CPU
#ifdef MODULE_CUDA
    std::unique_ptr<CudaBuffer> deviceData;
#endif
    Ort::Value value;  // declared last so it is released before the buffer it refers to

    // On CUDA, the buffer is allocated on the current device, which must be `cudaDevice`
    SharedInitializer(ExternalInitializer const& initializer, OpenFile const& file, Onnx::ExecutionProviderType provider, int cudaDevice)
            : bytes(initializer.bytes),
              hostData(std::make_shared<MappedFileData>(file, initializer.location, initializer.offset, initializer.bytes)),
              value(nullptr) {
        void* buffer = nullptr;
        if (isCuda(provider)) {
#ifdef MODULE_CUDA
            hostData->willNeed();
            deviceData = std::make_unique<CudaBuffer>(hostData->data, bytes);
            buffer     = deviceData->ptr;
            hostData.reset();
#else
            throw std::runtime_error("CUDA shared initializers require RASR to be compiled with MODULE_CUDA");
#endif
        }
        else {
            if (reinterpret_cast<uintptr_t>(hostData->data) % initializerAlignment != 0ul) {
                hostData = std::make_shared<AlignedCopyData>(*hostData);
            }
            buffer = const_cast<uint8_t*>(hostData->data);
        }
        value = Ort::Value::CreateTensor(createMemoryInfo(provider, cudaDevice), buffer, bytes, initializer.shape.data(), initializer.shape.size(), initializer.dataType);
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

std::unique_ptr<SharedInitializers> SharedInitializers::create(std::string const& modelFile, ExecutionProviderType provider, int cudaDevice, Ort::SessionOptions& sessionOptions) {
    auto externalInitializers = parseExternalInitializers(modelFile);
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
            file = std::make_unique<OpenFile>(initializer.location);
        }

        auto& entry  = reg.initializers[{provider, cudaDevice, file->id, initializer.offset, initializer.dataType, initializer.shape}];
        auto  shared = entry.lock();
        if (shared) {
            impl.statistics.sharedInitializers += 1ul;
            impl.statistics.sharedBytes += shared->bytes;
        }
        else {
            shared = std::make_shared<SharedInitializer>(initializer, *file, provider, cudaDevice);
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

    // Register the initializers only once all of them were loaded, so a failure to load one leaves the session options unchanged
    for (size_t i = 0ul; i < names.size(); ++i) {
        sessionOptions.AddInitializer(names[i]->c_str(), impl.initializers[i]->value);
    }

    std::sort(files.begin(), files.end());
    files.erase(std::unique(files.begin(), files.end()), files.end());
    auto& container                = reg.prepackedWeightsContainers[{provider, cudaDevice, std::move(files)}];
    impl.prepackedWeightsContainer = container.lock();
    if (not impl.prepackedWeightsContainer) {
        impl.prepackedWeightsContainer = std::make_shared<Ort::PrepackedWeightsContainer>();
        container                      = impl.prepackedWeightsContainer;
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
