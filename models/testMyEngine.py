import gymnasium as gym
import numpy as np
from lunar_lander.evaluate import affichage
import my_engine
from pathlib import Path


def runInferenceMyEngine(onnx_model: str, nb_episode: int):
    engine = my_engine.MyInferenceEngine(onnx_model)

    eval_env = gym.make("LunarLander-v3")

    rewards = []

    for i in range(nb_episode):
        current_seed = 41 + i
        obs, _ = eval_env.reset(seed=current_seed)

        episode_reward = 0
        done = False

        while not done:
            outputs = engine.run(obs.astype(np.float32,copy=False))
            action = int(np.argmax(outputs))

            obs, reward, terminated, truncated, _ = eval_env.step(action)

            episode_reward += reward
            done = terminated or truncated

        rewards.append(episode_reward)

    eval_env.close()

    affichage(Path(onnx_model).name + " (MyInferenceEngine)", rewards)
