# degrid-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME degrid
    MODEL acc
    SOURCES main.cpp
    CATEGORIES algorithms
    COMPILE_OPTIONS -DPRECISION=double
)
