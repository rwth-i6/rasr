add_executable(
    unit-test
    Bliss_Orthography.cc
    Bliss_ReturnnVocabulary.cc
    Bliss_SegmentOrdering.cc
    Bliss_VocabTextLexiconParser.cc
    Core_Configuration.cc
    Core_Expected.cc
    Core_Status.cc
    Core_StringUtilities.cc
    Core_Thread.cc
    Core_ThreadPool.cc
    File.cc
    Fsa_Sssp4SpecialSymbols.cc
    Lexicon.cc
    Lm_ArpaLm.cc
    Math_Blas.cc
    Math_CudaMatrix.cc
    Math_CudaVector.cc
    Math_FastMatrix.cc
    Math_FastVectorOperations.cc
    Math_LinearConjugateGradient.cc
    Math_Utilities.cc
    Registry.cc
    Search_CudaSearch.cc
    Search_Safetensors.cc
    Search_Traceback.cc
    Speech_AllophoneStateGraphBuilder.cc
    Test_File.cc
    Test_Lexicon.cc
    Tokenizer_BpeTokenizer.cc
    Tokenizer_TokenizerFactory.cc
    UnitTester.cc
)
add_install_executable(unit-test)

if(${MODULE_NN})
    target_sources(
        unit-test
        PRIVATE Nn_NetworkTopology.cc
                Nn_DataView.cc
                Nn_BufferedFeatureExtractor.cc
                Nn_BufferedAlignedFeatureProcessor.cc
                Nn_ClassLabelWrapper.cc
                Nn_FeedForwardCrossEntropyTrainer.cc
                Nn_LinearAndActivationLayer.cc
                Nn_LinearLayer.cc
                Nn_NeuralNetwork.cc
                Nn_NeuralNetworkLayer.cc
                Nn_NeuralNetworkTrainer.cc
                Nn_PreprocessingLayer.cc
                Nn_ScoreAccessor.cc
                Nn_Statistics.cc
    )
endif()

if(${MODULE_CUDA})
    target_sources(
        unit-test PRIVATE Search_CohereTranscribe2GreedyEnOfflineV1.cc
                          Search_Granite5TurboCtcGreedyOfflineV1.cc
                          Search_ParakeetTdtV2GreedyOfflineV1.cc
                          Search_Qwen3Asr06BGreedyEnOfflineV1.cc)
endif()

if(${MODULE_SENTENCEPIECE})
    target_sources(unit-test PRIVATE Tokenizer_SentencePieceTokenizer.cc)
endif()

if(${MODULE_PYTHON})
    target_sources(unit-test PRIVATE Tokenizer_HuggingFaceTokenizer.cc)
endif()

if(${MODULE_ONNX} AND ${MODULE_PYTHON})
    target_sources(
        unit-test PRIVATE Nn_DeviceFeatures.cc Onnx_ChunkedOnnxEncoder.cc
    )
    target_link_libraries(unit-test PRIVATE RasrOnnx RasrPython)
endif()

if(${MODULE_OPENMP})
    target_sources(unit-test PRIVATE Math_MultithreadingHelper.cc)
endif()

if(${MODULE_TBB})
    target_sources(unit-test PRIVATE Core_Tbb.cc)
endif()

target_link_libraries(
    unit-test
    PRIVATE RasrAm
            RasrBliss
            RasrCore
            RasrFsa
            RasrLm
            RasrMath
            RasrMm
            RasrNn
            RasrSearch
            RasrSpeech
            RasrTokenizer
            cppunit
)

if(${MODULE_NN})
    target_link_libraries(unit-test PRIVATE RasrNn)
endif()
