# fluidSim-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME fluidSim
    MODEL acc
    SOURCES kernels.cpp main.cpp
    CATEGORIES algorithms
    COMPILE_OPTIONS -DVERIFY
)
