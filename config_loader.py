import json
import os

_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")
if not os.path.exists(_CONFIG_PATH):
    raise FileNotFoundError("Copy config.example.json to config.json and set MODEL_ROOT, MODEL_NAME")
with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
    _config = json.load(f)

MODEL_ROOT = _config["MODEL_ROOT"]
MODEL_NAME = _config["MODEL_NAME"]
model_folder_path = MODEL_ROOT.rstrip("/") + "/"
model_file_name = model_folder_path + MODEL_NAME
folder_path = model_file_name + "_data"
class_data = os.path.join(folder_path, MODEL_NAME + "_data.plk")
history_dict = os.path.join(folder_path, MODEL_NAME + "_HistoryDict")

embed_dim = _config.get("embed_dim", 128)
num_heads = _config.get("num_heads", 2)
ff_dim = _config.get("ff_dim", 64)
maxlen = _config.get("maxlen", 128)
step = _config.get("step", 64)
batch_size = _config.get("batch_size", 128)
epochs = _config.get("epochs", 1)
repeat = _config.get("repeat", 0)
optimizer = _config.get("optimizer", "adam")
loss_function = _config.get("loss_function", "binary_crossentropy")
