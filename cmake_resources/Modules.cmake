function(add_module_option module_name default_value)
    option(${module_name} "Enable module ${module_name}" ${default_value})
    if(${module_name})
        add_compile_definitions(${module_name})
        message(STATUS "Module ${module_name} is enabled")
    else()
        message(STATUS "Module ${module_name} disabled")
    endif()
endfunction()

set(TOOLS "")

function(add_tool_option tool_name default_value)
    option(${tool_name} "Enable tool ${tool_name}" ${default_value})
    if(${tool_name})
        set(TOOLS
            ${TOOLS} ${tool_name}
            PARENT_SCOPE
        )
        message(STATUS "Tool ${tool_name} is enabled")
    else()
        message(STATUS "Tool ${tool_name} is disabled")
    endif()
endfunction()

# ****** Adaptation ******
add_module_option(MODULE_ADAPT_CMLLR ON)
add_module_option(MODULE_ADAPT_MLLR ON)
add_module_option(MODULE_ADAPT_ADVANCED ON)

# ****** Audio ******
add_module_option(MODULE_AUDIO_FFMPEG OFF)
add_module_option(MODULE_AUDIO_FLAC ON)
add_module_option(MODULE_AUDIO_OTK ON)
add_module_option(MODULE_AUDIO_OSS ON)
add_module_option(MODULE_AUDIO_RAW ON)
add_module_option(MODULE_AUDIO_WAV_SYSTEM ON)

# ****** Cache Manager integration ******
add_module_option(MODULE_CORE_CACHE_MANAGER ON)

# ****** Cart ******
add_module_option(MODULE_CART ON)

# ****** Flf ******
add_module_option(MODULE_FLF_CORE ON)
add_module_option(MODULE_FLF_EXT ON)
add_module_option(MODULE_FLF ON)

# ****** Lattice ******
add_module_option(MODULE_LATTICE_BASIC ON)
add_module_option(MODULE_LATTICE_HTK ON)
add_module_option(MODULE_LATTICE_DT ON)

# ****** Lm ******
add_module_option(MODULE_LM_ARPA ON)
add_module_option(MODULE_LM_FSA ON)
add_module_option(MODULE_LM_ZEROGRAM ON)
add_module_option(MODULE_LM_FFNN ON)
add_module_option(MODULE_LM_TFRNN OFF)
add_module_option(MODULE_LM_ONNX ON)

# ****** Math ******
add_module_option(MODULE_MATH_NR ON)

# ****** Mm ******
add_module_option(MODULE_MM_BATCH ON)
add_module_option(MODULE_MM_DT ON)

# ****** Neural Network ******
add_module_option(MODULE_NN ON)
add_module_option(MODULE_NN_SEQUENCE_TRAINING ON)
add_module_option(MODULE_PYTHON ON)

# ****** OpenFst ******
add_module_option(MODULE_OPENFST OFF)

# ****** Search ******
add_module_option(MODULE_SEARCH_MBR ON)
add_module_option(MODULE_SEARCH_WFST OFF)
add_module_option(MODULE_SEARCH_LINEAR ON)
add_module_option(MODULE_ADVANCED_TREE_SEARCH ON)

# ****** Tokenizer ******
add_module_option(MODULE_SENTENCEPIECE OFF)

# ****** Signal ******
add_module_option(MODULE_SIGNAL_GAMMATONE ON)
add_module_option(MODULE_SIGNAL_PLP ON)
add_module_option(MODULE_SIGNAL_VTLN ON)
add_module_option(MODULE_SIGNAL_VOICEDNESS ON)
add_module_option(MODULE_SIGNAL_ADVANCED ON)
add_module_option(MODULE_SIGNAL_ADVANCED_NR ON)

# ****** Speech ******
add_module_option(MODULE_SPEECH_DT ON)
add_module_option(MODULE_SPEECH_DT_ADVANCED ON)
add_module_option(MODULE_SPEECH_ALIGNMENT_FLOW_NODES ON)
add_module_option(MODULE_SPEECH_LATTICE_FLOW_NODES ON)
add_module_option(MODULE_SPEECH_LATTICE_ALIGNMENT ON)
add_module_option(MODULE_SPEECH_LATTICE_RESCORING ON)

# ****** Unit Tests ******
add_module_option(MODULE_TEST OFF)

# ****** Debugging for SearchV2 ******
add_module_option(SEARCHV2_DEBUG OFF)

# ****** Intel Threading Building Blocks ******
add_module_option(MODULE_TBB OFF)

# ****** OpenMP library ******
add_module_option(MODULE_OPENMP OFF)
# **** choose optimized blas library if available ******
add_module_option(MODULE_INTEL_MKL OFF)
add_module_option(MODULE_ACML OFF)
add_module_option(MODULE_CUDA ON)

# ****** Tensorflow integration ******
add_module_option(MODULE_TENSORFLOW OFF)

# ****** ONNX integration ******
add_module_option(MODULE_ONNX ON)

if(MODULE_LM_ONNX AND NOT MODULE_ONNX)
    message(
        FATAL_ERROR
            "MODULE_LM_ONNX requires MODULE_ONNX; also pass -DMODULE_LM_ONNX=OFF"
    )
endif()

# ****** Tools ******
add_tool_option(AcousticModelTrainer ON)
add_tool_option(Archiver ON)
add_tool_option(CorpusStatistics ON)
add_tool_option(FeatureExtraction ON)
add_tool_option(FeatureStatistics ON)
add_tool_option(Fsa ON)
add_tool_option(LibRASR ON)
add_tool_option(Lm ON)
add_tool_option(SpeechRecognizer ON)
add_tool_option(Xml ON)

if(${MODULE_CART})
    add_tool_option(Cart ON)
endif()

if(${MODULE_MM_DT}
   AND ${MODULE_LATTICE_DT}
   AND ${MODULE_SPEECH_DT}
)
    add_tool_option(LatticeProcessor ON)
endif()

if(${MODULE_FLF})
    add_tool_option(Flf ON)
endif()

if(${MODULE_NN})
    add_tool_option(NnTrainer ON)
endif()

# ****** Torch integration ******
add_module_option(MODULE_TORCH OFF)
if(${MODULE_TORCH} AND NOT ${MODULE_CUDA})
    message(FATAL_ERROR "MODULE_TORCH requires MODULE_CUDA")
endif()
