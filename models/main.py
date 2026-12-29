import os
from lunar_lander.train import training_lunarLander
from lunar_lander.evaluate import evaluate_my_lunarLander, evaluate_random_lunarLander
from exportOnnx import exportOnnx
from runOnnx import evaluate_onnx, evaluate_onnxruntime
from stable_baselines3 import PPO
from pathlib import Path
from testMyEngine import runInferenceComparaison, runBestEpisode
MODEL_DIR = Path(__file__).resolve().parent
BASE_DIR = Path(__file__).resolve().parents[1]
#if(not os.path.exists("ppo_lunar_lander.zip")):
    #training_lunarLander()
#evaluate_my_lunarLander()
#evaluate_random_lunarLander()
#model = PPO.load("ppo_lunar_lander")
#print(model.policy)

#exportOnnx("models/ppo_lunar_lander")
#evaluate_onnx(str(BASE_DIR / "ppo_lunar_lander"), 200)
#evaluate_onnxruntime(str(BASE_DIR / "ppo_lunar_lander"), 5,"resultatOnnxruntimeLunarLander")

runInferenceComparaison(str(MODEL_DIR / "ppo_lunar_lander.onnx"),200)
#runBestEpisode(str(MODEL_DIR / "ppo_lunar_lander.onnx"),200,str(BASE_DIR / "docs" / "my_engine_lunar_lander.gif"))