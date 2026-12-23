target_sources(
    RasrSearch PRIVATE CudaSearch.cc CudaSearchKernelFactory.cc Safetensors.cc
)
if(${MODULE_CUDA})
    target_sources(
        RasrSearch
        PRIVATE Kernels/CohereTranscribe2GreedyEnOfflineV1/Decoder.cu
                Kernels/CohereTranscribe2GreedyEnOfflineV1/Kernel.cc
                Kernels/CudaData.cc
                Kernels/Granite5TurboCtcGreedyOfflineV1/Decoder.cu
                Kernels/Granite5TurboCtcGreedyOfflineV1/Kernel.cc
                Kernels/ParakeetTdtV2GreedyOfflineV1/Decoder.cu
                Kernels/ParakeetTdtV2GreedyOfflineV1/Kernel.cc
                Kernels/Qwen3Asr06BGreedyEnOfflineV1/Decoder.cu
                Kernels/Qwen3Asr06BGreedyEnOfflineV1/Kernel.cc
    )
endif()
if(${MODULE_TORCH})
    target_link_libraries(RasrSearch PUBLIC RasrTorch)
endif()
