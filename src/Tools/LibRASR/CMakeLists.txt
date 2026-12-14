find_package(pybind11 3.0 REQUIRED)

pybind11_add_module(librasr LibRASR.cc)
add_install_library(librasr)

if(${MODULE_PYTHON})
    target_sources(
        librasr PRIVATE Configuration.cc Corpus.cc FeatureExtractor.cc Flow.cc LabelScorer.cc Lexicon.cc
                        Parameter.cc PybindModule.cc Search.cc Tokenizer.cc
    )
endif()

target_link_libraries(
    librasr
    PRIVATE RasrAm
            RasrAudio
            RasrBliss
            RasrCore
            RasrFlf
            RasrFlow
            RasrLm
            RasrMath
            RasrMm
            RasrSignal
            RasrSpeech
            RasrTokenizer
)

if(${MODULE_PYTHON})
    target_link_libraries(librasr PRIVATE RasrPython)
endif()

if(${MODULE_NN})
    target_link_libraries(librasr PRIVATE RasrNn)
endif()

if(${MODULE_ONNX})
    target_link_libraries(librasr PRIVATE RasrOnnx)
endif()

if(${MODULE_TENSORFLOW})
    target_link_libraries(librasr PRIVATE RasrTensorflow)
endif()
