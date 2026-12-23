target_sources(
    RasrSearch PRIVATE CudaSearch.cc CudaSearchKernelFactory.cc Safetensors.cc
)
if(${MODULE_CUDA})
    target_sources(
        RasrSearch
        PRIVATE Kernels/CudaData.cc
                Kernels/Granite5TurboCtcGreedyOfflineV1/Decoder.cu
                Kernels/Granite5TurboCtcGreedyOfflineV1/Kernel.cc
                Kernels/ParakeetTdtV2GreedyOfflineV1/Decoder.cu
                Kernels/ParakeetTdtV2GreedyOfflineV1/Kernel.cc
    )
endif()
if(${MODULE_TORCH})
    target_link_libraries(RasrSearch PUBLIC RasrTorch)
endif()
