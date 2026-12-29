# MyInferenceEngine v0.1

Moteur d'inférence pour réseaux de neurones, écrit **de zéro en C++** : il lit un modèle au format ONNX, prépare son exécution, puis calcule ses sorties sur CPU avec ses propres noyaux de calcul.

La version 0.1 exécute une politique PPO, entraînée avec Stable-Baselines3 (PyTorch) puis exportée en ONNX, qui pilote un module lunaire dans l'environnement LunarLander de Gymnasium. **Chaque décision de l'atterrissage ci-dessous est calculée par MyInferenceEngine.**

![Atterrissage piloté par MyInferenceEngine](docs/my_engine_lunar_lander.gif)

## Résultats

### Validation : le moteur est-il juste ?

Le moteur a été comparé à ONNX Runtime, la référence, à deux niveaux :

| Test | Résultat |
|---|---|
| Scores du réseau sur 1 240 observations réelles (4 scores chacune) | Écart maximal de **1,4 × 10⁻⁶** avec ONNX Runtime |
| Action choisie (argmax) sur ces 1 240 observations | **100 %** d'accord |
| 100 épisodes complets (graines 41 à 140) | Récompense moyenne de **272,30**, **identique au dernier chiffre** à PyTorch et ONNX Runtime |

Les scores ne sont pas identiques au bit près : un `float32` arrondit chaque opération,
et les deux moteurs n'additionnent pas dans le même ordre. L'écart maximal correspond
à 3 pas de précision d'un `float32`, ce qui est le minimum attendu dans ce cas.

L'environnement étant déterministe, des récompenses identiques sur 100 épisodes signifient que les **52 028 décisions** prises sont toutes identiques à celles du modèle d'origine : une seule action différente aurait fait diverger la trajectoire.
### Performance

Temps d'un appel à `run()` mesuré **depuis Python** (le coût du passage Python ↔ C++ est donc inclus), une observation à la fois, build Release, sur AMD Ryzen 7 5800X 8-Core Processor.

| Métrique | MyInferenceEngine | ONNX Runtime |
|---|---:|---:|
| Nombre d'inférences | 52 028 | 52 028 |
| Temps moyen | 9,2 µs | 12,2 µs |
| Temps minimum | 8,6 µs | 11,0 µs |
| Temps maximum | 27,2 µs | 109,5 µs |

Sur ce réseau très petit (environ 5 000 multiplications-additions par inférence), le temps est dominé par les coûts fixes de chaque appel plutôt que par le calcul. ONNX Runtime, moteur généraliste, paie davantage de frais par appel (dictionnaire d'entrées, recherche par nom, mécanismes génériques). Ce résultat ne signifie donc **pas** que les noyaux de calcul sont plus rapides que ceux d'ONNX Runtime.


## Opérateurs pris en charge

| Opérateur | Description |
|---|---|
| `Gemm` | Multiplication matricielle généralisée Y = α·A'·B' + β·C, avec transposition optionnelle de A et B, et biais C optionnel avec broadcasting (`{M, N}`, `{N}`, `{1, N}`, `{M, 1}`, scalaire) |
| `Tanh` | Tangente hyperbolique, élément par élément |

Tout modèle contenant un autre opérateur, une dimension dynamique ou un type autre que `float32` est **refusé au chargement avec un message d'erreur explicite**, plutôt que d'être exécuté de façon incorrecte.

## Architecture

```mermaid
flowchart TD
    A["Fichier ONNX"] --> B["Parser ONNX (protobuf)<br/>vérification des opérateurs, types et formes"]
    B --> C["Graph<br/>nœuds, attributs, poids"]
    C --> D["Préparation (une seule fois)<br/>tri topologique · inférence de forme · allocation"]
    D --> E["run() (à chaque inférence)<br/>exécution des noyaux dans l'ordre"]
    E --> F["Tenseur de sortie"]

    style A fill:#e1f5fe,stroke:#0288d1,color:#000
    style F fill:#e8f5e9,stroke:#388e3c,color:#000
```

Principaux choix de conception :

- **Tout ce qui peut être décidé au chargement l'est.** Le constructeur du moteur ordonne les nœuds (tri topologique, algorithme de Kahn), calcule la forme de chaque tenseur intermédiaire, vérifie la cohérence du modèle, alloue tous les tenseurs une seule fois et résout chaque nom en pointeur. `run()` n'a plus qu'à appeler les noyaux dans l'ordre, sans recherche par nom.
- **Deux niveaux de vérification.** Les erreurs qui viennent du fichier (opérateur inconnu, dimensions incompatibles, cycle dans le graphe…) lèvent une exception au chargement, avec le nom du nœud concerné. Dans les noyaux, où ces cas sont devenus impossibles, les vérifications sont des `assert` qui disparaissent en Release.
- **Un moteur valide ou rien.** Si le chargement échoue, aucun moteur à moitié construit n'est produit.
- **Le cœur ne dépend pas de Python.** Le binding Python (nanobind) est un module séparé, pour que la bibliothèque reste compilable sur des cibles embarquées.

## Utilisation

### En C++

```cpp
#include "engine/engine.h"
#include "engine/onnx_loader.h"

engine::Engine moteur(engine::load_onnx("models/ppo_lunar_lander.onnx"));

engine::Tensor observation({1, 8}, valeurs);          // valeurs : std::vector<float> de taille 8
const engine::Tensor& scores = moteur.run(observation); // 4 scores, un par action
```

### En Python

```python
import sys
sys.path.append("build-release/bindings")
import numpy as np
import my_engine

moteur = my_engine.MyInferenceEngine("models/ppo_lunar_lander.onnx")
scores = moteur.run(observation)   # observation : tableau NumPy float32 de 8 valeurs
action = int(np.argmax(scores))
```

L'interface est proche de celle d'ONNX Runtime : remplacer l'un par l'autre dans une boucle de jeu ne demande que quelques lignes.

## Compilation

### Prérequis

- Compilateur C++20 (GCC ou Clang), CMake ≥ 3.20
- Protobuf (`protoc` et bibliothèque de développement)
- Catch2 v3 (tests)
- Python 3 avec un environnement virtuel contenant `nanobind` (binding), et pour les scripts : `gymnasium[box2d]`, `stable-baselines3`, `onnx`, `onnxruntime`

### Configuration et compilation

```bash
# Release : démo et mesures de performance
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=$(pwd)/.venv/bin/python
cmake --build build-release -j

# Debug : tests (assert actifs)
cmake -S . -B build-debug -DCMAKE_BUILD_TYPE=Debug -DPython_EXECUTABLE=$(pwd)/.venv/bin/python
cmake --build build-debug -j
```

### Tests

Les tests (Catch2) couvrent chaque composant : tenseurs, parser ONNX, noyaux `Gemm` et `Tanh` (transpositions, biais, coefficients α et β), moteur complet, et comparaison avec ONNX Runtime sur les 1 240 observations de référence.

```bash
ctest --test-dir build-debug --output-on-failure
```

Ils se lancent en **Debug**, pour que les `assert` des noyaux soient actifs.

## Reproduire les résultats
Les scripts pour reproduire les résultats :

1. Entraîner la politique PPO : `models/train.py`
2. Exporter l'acteur en ONNX : `models/exportOnnx.py`
3. Générer les observations et sorties de référence avec ONNX Runtime : `models/runOnnx.py`
4. Comparer les deux moteurs sur 100 épisodes et mesurer les temps : `models/testMyEngine.py`
5. Générer le GIF : `models/testMyEngine.py`

## Structure du dépôt

```
engine/      bibliothèque : tenseurs, parser ONNX, noyaux, moteur
bindings/    module Python (nanobind)
tests/       tests Catch2 et données de référence
tools/       inspect_onnx : affiche le contenu d'un fichier ONNX
models/      entraînement, export et modèle ONNX
docs/        GIF de démonstration
```

## Limites actuelles

- Deux opérateurs seulement : `Gemm` et `Tanh`.
- Formes fixes : les dimensions dynamiques (par exemple une taille de lot variable) ne sont pas prises en charge.
- Tenseurs en `float32` uniquement.
- Une seule entrée et une seule sortie par modèle.
- Noyaux naïfs, sans vectorisation (SIMD) ni multithreading, exécutés sur CPU.
- Le broadcasting du biais dans `Gemm` effectue encore des allocations pendant l'inférence.

## Feuille de route

### v1 : reconnaissance d'image (CNN)
- Opérateurs : `Conv`, `Relu`, `MaxPool`, `GlobalAveragePool`, `Add`, `Reshape`, `BatchNormalization`, `Softmax`
- Convolution par im2col + `Gemm`
- Optimisations : noyaux SIMD (AVX2 / NEON), multithreading, planificateur mémoire, fusion d'opérateurs (Conv + BatchNorm + ReLU)
- Quantification INT8
- Benchmarks en C++ (Google Benchmark)
- Déploiement sur Raspberry Pi 5
- Modèles cibles : LeNet (MNIST), puis MobileNetV2 / ResNet-18 (ImageNet)

### v2 : petits modèles de langage (transformers)
- Opérateurs : `MatMul`, `Softmax`, `LayerNormalization`, GELU / SiLU, `Gather`, `Transpose`, `Concat`, `Slice`
- Tenseurs de plusieurs types (`int64` pour les tokens)
- Formes dynamiques (longueur de séquence variable)
- Plusieurs entrées et sorties (cache KV)
- Chargement des poids externes (`.onnx.data`)
- Quantification des poids (INT8 / INT4)
- Modèles cibles : un petit transformer entraîné sur TinyStories, puis SmolLM-135M