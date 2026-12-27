find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)

# Demande au Python du venv où nanobind est installé
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE nanobind_ROOT
)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(my_engine python.cpp)
target_link_libraries(my_engine PRIVATE engine)
