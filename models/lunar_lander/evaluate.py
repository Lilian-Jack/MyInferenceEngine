import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
NB_EPISODES =100

def affichage(modele : str, reward : np.array):

    rewards = np.array(reward)
    min_reward = np.min(rewards)
    max_reward = np.max(rewards)
    mean_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    under_200 = np.sum(rewards < 200)

    print(f"Récompense moyenne de l'agent {modele} = {mean_reward}")
    print(f"Ecart type de l'agent {modele} = {std_reward}")
    print(f"Récompense la plus petite de l'agent {modele} = {min_reward}")
    print(f"Récompense la plus grande de l'agent {modele} = {max_reward}")
    print(f"Nombre d'épisodes sous les 200 de l'agent {modele} = {under_200}/100")

def evaluate_my_lunarLander():
    model = PPO.load("ppo_lunar_lander")

    #Création d'un environnment d'évaluation
    eval_env = Monitor(gym.make("LunarLander-v3"))
    eval_env.reset(seed=41)
    mean_reward, std_reward = evaluate_policy(model,eval_env,n_eval_episodes=NB_EPISODES,deterministic=True)

    rewards = eval_env.get_episode_rewards()
    rewards = np.array(rewards)
    affichage("train",rewards)



def evaluate_random_lunarLander():
    #Création d'un environnment d'évaluation
    eval_env = Monitor(gym.make("LunarLander-v3"))
    eval_env.reset(seed=41)
    rewards = []
    for ep in range(NB_EPISODES):
        obs, _ = eval_env.reset()
        Done = False 
        episode_reward = 0.0
        while not Done:
            random_action = eval_env.action_space.sample()
            obs, reward, terminated, truncated, info = eval_env.step(random_action)
            episode_reward += reward
            Done = terminated or truncated

        rewards.append(episode_reward)

    affichage("random",rewards)

        
