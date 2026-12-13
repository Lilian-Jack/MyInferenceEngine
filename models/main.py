import os
from lunar_lander.train import training_lunarLander
from lunar_lander.evaluate import evaluate_my_lunarLander, evaluate_random_lunarLander
from stable_baselines3 import PPO
if(not os.path.exists("ppo_lunar_lander.zip")):
    training_lunarLander()
#evaluate_my_lunarLander()
#evaluate_random_lunarLander()


model = PPO.load("ppo_lunar_lander")
print(model.policy)