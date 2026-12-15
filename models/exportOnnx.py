import torch as th
from stable_baselines3 import PPO
import onnx
from pathlib import Path

class OnnxablePolicy(th.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, observation: th.Tensor) -> th.Tensor:
        #Extraction des caractéristiques
        features = self.policy.extract_features(observation)

        #Passage dans le réseau Actor
        latent_pi = self.policy.mlp_extractor.forward_actor(features)

        return self.policy.action_net(latent_pi)

def exportOnnx(modelName: str):
    temp_path = Path(modelName + "_temp.onnx")
    temp_data = Path(str(temp_path) + ".data")
    output_path = Path(modelName + ".onnx")

    # Chargement du modèle entraîné
    model = PPO.load(modelName, device="cpu")

    # Récupération de la politique
    onnxable_model = OnnxablePolicy(model.policy)
    onnxable_model.eval()

    # Préparation de l'entrée
    observation_size = model.observation_space.shape
    dummy_input = th.randn(1, *observation_size)

    # Export temporaire
    th.onnx.export(
        onnxable_model,
        dummy_input,
        str(temp_path),
        opset_version=17,
        input_names=["observations"],
        output_names=["scores"]
    )

    # Chargement avec les poids externes
    onnx_model = onnx.load(str(temp_path), load_external_data=True)

    # Sauvegarde dans un seul fichier
    onnx.save_model(
        onnx_model,
        str(output_path),
        save_as_external_data=False
    )

    # Suppression des fichiers temporaires
    temp_path.unlink(missing_ok=True)
    temp_data.unlink(missing_ok=True)
