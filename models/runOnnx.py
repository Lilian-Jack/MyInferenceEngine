import struct
import gymnasium as gym
import numpy as np
import onnxruntime as ort
from stable_baselines3 import PPO
from lunar_lander.evaluate import affichage

def evaluate_onnx(onnx_model: str, nb_episode: int):
    ort_sess = ort.InferenceSession(onnx_model + ".onnx")
    model = PPO.load(onnx_model)
    
    eval_env_onnx = gym.make("LunarLander-v3")
    eval_env_torch = gym.make("LunarLander-v3")
    
    rewards_onnx = []
    rewards_torch = []

    for i in range(nb_episode):
        #Même seed pour les deux environnements à chaque épisode
        current_seed = 41 + i
        obs_onnx, _ = eval_env_onnx.reset(seed=current_seed)
        obs_torch, _ = eval_env_torch.reset(seed=current_seed)

        episode_reward_onnx = 0
        episode_reward_torch = 0
        
        done_onnx = False
        done_torch = False

        #On continue tant qu'au moins un des deux modèles n'a pas fini sa partie
        while not (done_onnx and done_torch):

            if not done_onnx:
                obs_input = np.expand_dims(obs_onnx, axis=0).astype(np.float32)
                outputs = ort_sess.run(None, {'observations': obs_input})
                action_onnx = int(np.argmax(outputs[0], axis=1)[0])

                obs_onnx, r_onnx, term_onnx, trunc_onnx, _ = eval_env_onnx.step(action_onnx)
                episode_reward_onnx += r_onnx
                done_onnx = term_onnx or trunc_onnx

            if not done_torch:
                action_torch, _ = model.predict(obs_torch, deterministic=True)

                obs_torch, r_torch, term_torch, trunc_torch, _ = eval_env_torch.step(action_torch)
                episode_reward_torch += r_torch
                done_torch = term_torch or trunc_torch

        rewards_onnx.append(episode_reward_onnx)
        rewards_torch.append(episode_reward_torch)

    eval_env_onnx.close()
    eval_env_torch.close()

    affichage(onnx_model + ".onnx", rewards_onnx)
    affichage(onnx_model + " (PyTorch)", rewards_torch)


def evaluate_onnxruntime(onnx_model: str, nb_episode: int, output_file: str):
    ort_sess = ort.InferenceSession(onnx_model + ".onnx")
    eval_env_onnx = gym.make("LunarLander-v3")

    observations = []
    outputs_onnx = []

    for i in range(nb_episode):

        obs_onnx, _ = eval_env_onnx.reset(seed=42 + i)
        done_onnx = False

        while not done_onnx:

            obs_input = np.expand_dims(obs_onnx, axis=0).astype(np.float32)

            outputs = ort_sess.run(None, {'observations': obs_input})

            # Enregistrement de l'observation et de la sortie ONNX
            observations.append(obs_onnx.astype(np.float32).copy())
            outputs_onnx.append(outputs[0][0].astype(np.float32).copy())

            action_onnx = int(np.argmax(outputs[0], axis=1)[0])

            obs_onnx, reward, terminated, truncated, _ = eval_env_onnx.step(action_onnx)

            done_onnx = terminated or truncated

    eval_env_onnx.close()

    # Écriture du fichier binaire
    with open(output_file, "wb") as f:

        n = len(observations)

        # En-tête : nombre d'observations
        f.write(struct.pack("<I", n))

        # Observations : n x 8 float32
        np.asarray(observations, dtype=np.float32).tofile(f)

        # Outputs ONNX : n x 4 float32
        np.asarray(outputs_onnx, dtype=np.float32).tofile(f)

    print(f"{n} observations enregistrées dans {output_file}")