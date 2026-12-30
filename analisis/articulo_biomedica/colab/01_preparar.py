# CELDA 1. Preparar: Drive, nnU-Net y el modelo definitivo (septiembre)
from google.colab import drive; drive.mount('/content/drive')
!pip install -q nnunetv2
import os, shutil, glob, torch, nnunetv2
BASE = '/content/drive/MyDrive/TFG_CORAZON'; D2 = f'{BASE}/nnUNet_Data_2'; TR = 'nnUNetTrainer_250epochs_ckpt20'
assert torch.cuda.is_available(), 'Pon el entorno con GPU: Entorno de ejecucion > Cambiar tipo > T4'
for v in ('nnUNet_raw', 'nnUNet_preprocessed', 'nnUNet_results'):
    os.environ[v] = f'/content/{v}'; os.makedirs(os.environ[v], exist_ok=True)
os.environ['nnUNet_compile'] = 'false'
shutil.copy(f'{D2}/scripts/{TR}.py', os.path.join(os.path.dirname(nnunetv2.__file__), 'training', 'nnUNetTrainer', 'variants', 'training_length'))
org = f'{D2}/nnUNet_results_2/Dataset001_Corazon/{TR}__nnUNetPlans__2d'; loc = f'/content/nnUNet_results/Dataset001_Corazon/{TR}__nnUNetPlans__2d'
os.makedirs(f'{loc}/fold_0', exist_ok=True)
for f in ('plans.json', 'dataset.json', 'fold_0/checkpoint_final.pth'): shutil.copy(f'{org}/{f}', f'{loc}/{f}')
print('GPU:', torch.cuda.get_device_name(0), '| modelo copiado:', sorted(os.listdir(f'{loc}/fold_0')))
