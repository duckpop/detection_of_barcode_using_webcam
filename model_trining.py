import os
import torch
import shutil
import subprocess

# ===============================
# CONFIG
# ===============================
data_yaml = os.path.join(os.getcwd(), "data.yaml")  # ✅ full path is safest
weights = "yolov5s.pt"                              # pretrained checkpoint
epochs = 25
batch_size = 48
img_size = 320
project_name = "runs/barcode_train"
exp_name = "exp"
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"🚀 Training YOLOv5 on {device.upper()}")

# ===============================
# TRAIN
# ===============================
yolov5_dir = os.path.join(os.getcwd(), "yolov5")

# ✅ Make sure data.yaml exists before training
if not os.path.exists(data_yaml):
    raise FileNotFoundError(f"❌ data.yaml not found at: {data_yaml}")

# ✅ Run YOLOv5 training
python_exe = os.path.join(os.getcwd(), ".venv", "Scripts", "python.exe")  # <- your venv python

train_command = [
    python_exe,                                     # use venv python
    os.path.join(yolov5_dir, "train.py"),
    "--img", str(img_size),
    "--batch", str(batch_size),
    "--epochs", str(epochs),
    "--data", data_yaml,
    "--weights", weights,
    "--project", project_name,
    "--name", exp_name,
    "--workers", "8",
    "--device", "0" if device == "cuda" else "cpu",
]

print("\n🧠 Starting YOLOv5 training...\n")
subprocess.run(train_command, check=True)
print("\n✅ Training process finished!\n")

# ===============================
# SAVE MODEL AS model.pt
# ===============================
best_model_path = os.path.join(project_name, exp_name, "weights", "best.pt")
if os.path.exists(best_model_path):
    shutil.copy(best_model_path, "model.pt")
    print("✅ Training complete! Model saved as model.pt")
else:
    print("⚠️ Could not find best.pt — check your runs folder.")
