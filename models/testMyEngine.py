import gymnasium as gym
import onnxruntime as ort
import numpy as np
from lunar_lander.evaluate import affichage
from pathlib import Path
import time
import sys
import imageio.v2 as imageio
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "build-release" / "bindings"))

import my_engine
print(my_engine.__file__)
def runInferenceComparaison(onnx_model: str, nb_episode: int):
    engine = my_engine.MyInferenceEngine(onnx_model)
    session = ort.InferenceSession(onnx_model)

    eval_env = gym.make("LunarLander-v3")


    my_engine_times = []
    onnxruntime_times = []

    rewards = []
    nb_inferences = 0
    for i in range(nb_episode):
        current_seed = 41 + i
        obs, _ = eval_env.reset(seed=current_seed)
        
        episode_reward = 0
        done = False

        while not done:
            obs_float = obs.astype(np.float32, copy=False)
            obs_batch = obs_float.reshape(1, -1)

            #Performance MyEngine
            start = time.perf_counter()
            my_outputs = engine.run(obs_float)
            my_engine_times.append(time.perf_counter() - start)

            #Performance onnxruntime
            start = time.perf_counter()
            ort_outputs = session.run(None, {"observations": obs_batch})[0]
            onnxruntime_times.append(time.perf_counter() - start)

            action_onnxruntime = int(np.argmax(ort_outputs[0]))
            action_myengine = int(np.argmax(my_outputs))

            if action_myengine != action_onnxruntime:
                print(f"Attention : actions différentes à l'inférence {nb_inferences}")

            obs, reward, terminated, truncated, _ = eval_env.step(action_myengine)

            episode_reward += reward
            done = terminated or truncated

            nb_inferences +=1

        rewards.append(episode_reward)

    eval_env.close()

    # Résultats
    my_avg = np.mean(my_engine_times) * 1000
    ort_avg = np.mean(onnxruntime_times) * 1000

    print("\n========== BENCHMARK ==========")
    print(f"Nombre d'inférences : {nb_inferences}")

    print(f"\nMyInferenceEngine :")
    print(f"  Moyenne : {my_avg:.6f} ms")
    print(f"  Min     : {np.min(my_engine_times) * 1000:.6f} ms")
    print(f"  Max     : {np.max(my_engine_times) * 1000:.6f} ms")

    print(f"\nONNX Runtime :")
    print(f"  Moyenne : {ort_avg:.6f} ms")
    print(f"  Min     : {np.min(onnxruntime_times) * 1000:.6f} ms")
    print(f"  Max     : {np.max(onnxruntime_times) * 1000:.6f} ms")

    print(f"\nRapport de performance : {ort_avg / my_avg:.2f}x")
    print("===============================\n")

    affichage(Path(onnx_model).name + " (MyInferenceEngine)", rewards)

def runBestEpisode(onnx_model: str, nb_episode: int, gif_path: str):
    engine = my_engine.MyInferenceEngine(onnx_model)

    # Render_mode permet de récupérer les images du jeu
    eval_env = gym.make("LunarLander-v3", render_mode="rgb_array")

    best_reward = float("-inf")
    best_frames = []

    rewards = []
    
    for i in range(nb_episode):
        current_seed = 42 + i
        obs, _ = eval_env.reset(seed=current_seed)

        episode_reward = 0
        done = False

        frames = [eval_env.render()]

        while not done:

            obs_float = obs.astype(np.float32, copy=False)

            # Inférence avec MyInferenceEngine
            my_outputs = engine.run(obs_float)

            # Sélection de l'action
            action = int(np.argmax(my_outputs))

            # Exécution de l'action
            obs, reward, terminated, truncated, _ = eval_env.step(action)

            episode_reward += reward
            done = terminated or truncated

            # Capture de l'image
            frames.append(eval_env.render())

        rewards.append(episode_reward)

        # Conservation du meilleur épisode
        if episode_reward > best_reward:
            best_reward = episode_reward
            best_frames = frames

    eval_env.close()

    # Génération du GIF
    imageio.mimsave(
        gif_path,
        best_frames,
        fps=30,
        loop=0
    )

    print("\n========== RÉSULTATS ==========")
    print(f"Nombre d'épisodes : {nb_episode}")
    print(f"Meilleur reward   : {best_reward:.2f}")
    print(f"Reward moyen      : {np.mean(rewards):.2f}")
    print(f"GIF sauvegardé    : {gif_path}")
    print("===============================\n")

    return best_reward, np.mean(rewards)
