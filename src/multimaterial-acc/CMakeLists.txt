# multimaterial-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME multimaterial
    MODEL acc
    SOURCES compact.cpp full_matrix.cpp multimat.cpp
    CATEGORIES simulation
)
