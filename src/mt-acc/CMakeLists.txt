# mt-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME mt
    MODEL acc
    SOURCES MT.cpp MT_gold.cpp genmtrand.cpp
    CATEGORIES algorithms
)
