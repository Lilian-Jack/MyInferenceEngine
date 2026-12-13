from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

def training_lunarLander():
    #Création des l'environnment
    vec_env = make_vec_env("LunarLander-v3",seed=42,n_envs=16)
    #Création du modèle
    model = PPO("MlpPolicy",vec_env,verbose=1,seed=100)
    #Phase d'apprentissage
    model.learn(total_timesteps=1000000,progress_bar=True)

    #sauvgarde
    model.save("ppo_lunar_lander")


        