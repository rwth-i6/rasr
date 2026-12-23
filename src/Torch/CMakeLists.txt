add_library(RasrTorch STATIC GraphedBeamSearch.cc LoopCondition.cu)

target_link_libraries(RasrTorch PUBLIC LibTorch RasrCore RasrNn)
