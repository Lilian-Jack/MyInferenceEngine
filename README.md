# Commandes pour configurer, build et test
cmake -S . -B build
cmake --build build
ctest --test-dir build
ctest --test-dir build --rerun-failed --output-on-failure

