import torch
import subprocess

print("CUDA available:", torch.cuda.is_available())
print("CUDA version:", torch.version.cuda)
print("GPU name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU")
print("cuda:0" if torch.cuda.is_available() else "cpu")

# Дополнительная проверка через системные команды
result = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
if result.returncode == 0:
    print("nvidia-smi работает корректно")
else:
    print("nvidia-smi не работает:", result.stderr)