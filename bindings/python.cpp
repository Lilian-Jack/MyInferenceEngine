#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <new>
#include <string>
#include <algorithm>
#include <vector>
#include <filesystem>
#include <numeric>
#include <functional>
#include <memory>
#include "engine/engine.h"
#include "engine/tensor.h"
#include "engine/graph.h"
#include "engine/onnx_loader.h"

namespace nb = nanobind;

NB_MODULE(my_engine, m) {

    using InputArray = nb::ndarray<
        const float,
        nb::c_contig,
        nb::device::cpu
    >;

    nb::class_<engine::Engine>(m, "MyInferenceEngine")

        .def("__init__", [](engine::Engine* self, const std::string& path) {
            new (self) engine::Engine(
                engine::Graph(engine::load_onnx(path))
            );
        })

        .def("run", [](engine::Engine& self, InputArray input) {

            //1.Vérification de la forme
            const auto& expected_shapes = self.get_input_shape();

            if (expected_shapes.size() != 1) {
                throw std::runtime_error("Le modèle attend plusieurs inputs");
            }

            const auto& expected_shape = expected_shapes[0];

            const size_t expected_size = std::accumulate(
                expected_shape.begin(),
                expected_shape.end(),
                size_t{1},
                std::multiplies<>()
            );

            if (input.size() != expected_size) {
                throw std::runtime_error("Nombre de valeurs de l'input invalide");
            }

            //2.Construction du Tensor d'entrée
            engine::Tensor tensor(expected_shape);

            std::copy_n(
                input.data(),
                input.size(),
                tensor.data()
            );

            //3.Inférence
            const engine::Tensor& output = self.run(tensor);

            //4.Copie du résultat dans une allocation indépendante
            const auto output_shape = output.shape();
            const size_t output_size = output.getSize();

            float* data = new float[output_size];

            std::copy_n(
                output.data(),
                output_size,
                data
            );

            //5.Transfert de la gestion mémoire à Python
            nb::capsule owner(data, [](void* ptr) noexcept {
                delete[] static_cast<float*>(ptr);
            });

            return nb::ndarray<nb::numpy, float>(
                data,
                output_shape.size(),
                output_shape.data(),
                owner
            );

        }, nb::arg("input").noconvert(),
            "Execute une inference sur une entree unique.\n\n"
            "Parametres :\n"
            "   input : Tableau NumPy de type float32 contenant les valeurs d'entree. "
            "Sa forme peut etre quelconque, a condition que son nombre total "
            "d'elements corresponde a la taille attendue par le modele.\n\n"
            "    Les conversions implicites de type sont desactivees : "
            "les tableaux float64 sont refuses.\n\n"
            "Retour :\n"
            "    Tableau NumPy de type float32 contenant les resultats de l'inference.");
}