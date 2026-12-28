# CONFIGURATION (une seule fois par dossier)
cmake -S . -B build-debug -DCMAKE_BUILD_TYPE=Debug
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake -S . -B build-relwithdebinfo -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake -S . -B build-minsizerel -DCMAKE_BUILD_TYPE=MinSizeRel

# COMPILATION (après modification du code)
cmake --build build-debug -j
cmake --build build-release -j
cmake --build build-relwithdebinfo -j
cmake --build build-minsizerel -j

# TESTS
# Tests en Debug
ctest --test-dir build-debug --output-on-failure

# Tests en Release
ctest --test-dir build-release --output-on-failure

# PROFILAGE AVEC PERF
# Utiliser RelWithDebInfo
perf record -g ./build-relwithdebinfo/tests/tests
perf report

# VERIFICATION DES FLAGS
cmake --build build-release --verbose