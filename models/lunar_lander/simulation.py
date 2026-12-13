import gymnasium as gym
from stable_baselines3 import PPO

def simulation_lunarLander():
    #On recharge le modele
    model = PPO.load("ppo_lunar_lander")

    env = gym.make("LunarLander-v3",render_mode = "human")

    #remet l'environnement à 0 pour démarrer un essai
    obs, info = env.reset()

    #déroulement des actions dans l'environnement
    for i in range(1000):
        action, _ = model.predict(obs,deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        
        #reset en cas de fin de la partie
        if terminated or truncated:
            obs, info = env.reset()


    env.close()