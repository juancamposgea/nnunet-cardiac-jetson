"""
Pipeline de inferencia standalone para la Jetson (sin dependencia de nnunetv2).
Remuestrea, aplica sliding window 2D con solapamiento gaussiano, ejecuta el
engine TensorRT, y reconvierte la segmentacion al espacio original del paciente.

Uso:
    python3 inferencia_jetson.py <ruta_nifti_entrada> <ruta_engine> <ruta_salida_nifti>

Ejemplo:
    python3 inferencia_jetson.py /home/pablo/paciente_prueba.nii.gz model_fp32.engine salida.nii.gz
"""

import sys
import numpy as np
import nibabel as nib
import torch
import tensorrt as trt
from scipy.ndimage import zoom, gaussian_filter

TARGET_SPACING_INPLANE = 1.25  # mm, igual que en el entrenamiento
PATCH_SIZE = (320, 320)
TILE_STEP_SIZE = 0.5


# =========================================================================
# 1) UTILIDADES DE VENTANA DESLIZANTE (reimplementadas sin nnunetv2)
# =========================================================================
def compute_steps_for_sliding_window(image_size, tile_size, step_size=0.5):
    steps = []
    for dim in range(len(image_size)):
        if image_size[dim] <= tile_size[dim]:
            steps.append([0])
            continue
        step_px = tile_size[dim] * step_size
        num_steps = int(np.ceil((image_size[dim] - tile_size[dim]) / step_px)) + 1
        if num_steps > 1:
            actual_step = (image_size[dim] - tile_size[dim]) / (num_steps - 1)
        else:
            actual_step = 0
        steps.append([int(round(actual_step * i)) for i in range(num_steps)])
    return steps


def compute_gaussian(tile_size, sigma_scale=1.0 / 8):
    tmp = np.zeros(tile_size, dtype=np.float32)
    center = tuple(s // 2 for s in tile_size)
    tmp[center] = 1.0
    sigmas = [s * sigma_scale for s in tile_size]
    gaussian_map = gaussian_filter(tmp, sigmas, mode="constant", cval=0)
    gaussian_map = gaussian_map / gaussian_map.max()
    gaussian_map = np.clip(gaussian_map, a_min=1e-4, a_max=None)  # evitar ceros exactos
    return gaussian_map


# =========================================================================
# 2) PREPROCESADO: deteccion de eje anisotropico + remuestreo + normalizacion
# =========================================================================
def cargar_y_preprocesar(ruta_nifti):
    img = nib.load(ruta_nifti)
    data = img.get_fdata().astype(np.float32)
    shape = data.shape
    zooms = img.header.get_zooms()[:3]

    # Eje anisotropico = el de MENOR numero de cortes (criterio robusto, ya validado)
    eje_z = int(np.argmin(shape))
    ejes_inplane = [i for i in range(3) if i != eje_z]

    spacing_inplane_actual = [zooms[i] for i in ejes_inplane]
    factores_zoom = [spacing_inplane_actual[k] / TARGET_SPACING_INPLANE for k in range(2)]

    # Movemos el eje Z a la posicion 0 para trabajar siempre en (Z, Y, X)
    data_zyx = np.moveaxis(data, eje_z, 0)

    # Remuestreo SOLO en el plano (Y, X), orden 3 (cubico), igual que nnU-Net para imagenes
    zoom_factors_3d = [1.0, factores_zoom[0], factores_zoom[1]]
    data_remuestreada = zoom(data_zyx, zoom_factors_3d, order=3, mode="nearest")

    # Normalizacion Z-score (ZScoreNormalization), igual que en entrenamiento
    media = data_remuestreada.mean()
    std = data_remuestreada.std()
    data_norm = (data_remuestreada - media) / (std + 1e-8)

    propiedades = {
        "shape_original": shape,
        "eje_z_original": eje_z,
        "zooms_originales": zooms,
        "shape_remuestreada": data_norm.shape,
    }
    return data_norm, propiedades


# =========================================================================
# 3) MOTOR TensorRT
# =========================================================================
class MotorTensorRT:
    def __init__(self, ruta_engine):
        logger = trt.Logger(trt.Logger.WARNING)
        # TensorRT 8.5 implementa InstanceNormalization como plugin: hay que
        # inicializar el registro antes de deserializar el engine.
        trt.init_libnvinfer_plugins(logger, "")
        runtime = trt.Runtime(logger)
        with open(ruta_engine, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()

        # Identificar nombres de tensores de entrada/salida (API TensorRT 10.x)
        self.input_name = None
        self.output_name = None
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                self.input_name = name
            else:
                self.output_name = name

        self.stream = torch.cuda.Stream()

        # Buffers reutilizables en GPU (patch fijo 1x1x320x320 -> salida 1x4x320x320)
        self.input_buffer = torch.empty((1, 1, PATCH_SIZE[0], PATCH_SIZE[1]), dtype=torch.float32, device="cuda")
        self.output_buffer = torch.empty((1, 4, PATCH_SIZE[0], PATCH_SIZE[1]), dtype=torch.float32, device="cuda")

        self.context.set_tensor_address(self.input_name, self.input_buffer.data_ptr())
        self.context.set_tensor_address(self.output_name, self.output_buffer.data_ptr())

    def inferir_parche(self, parche_np):
        """parche_np: numpy array (320, 320) -> devuelve logits numpy (4, 320, 320)"""
        self.input_buffer.copy_(torch.from_numpy(parche_np).unsqueeze(0).unsqueeze(0))
        self.context.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return self.output_buffer[0].clone().cpu().numpy()


# =========================================================================
# 4) INFERENCIA POR SLICE CON SLIDING WINDOW
# =========================================================================
def segmentar_volumen(data_norm, motor):
    Z, H, W = data_norm.shape
    patch_h, patch_w = PATCH_SIZE
    gaussian_map = compute_gaussian(PATCH_SIZE)

    logits_volumen = np.zeros((4, Z, H, W), dtype=np.float32)

    for z in range(Z):
        slice_2d = data_norm[z]
        h, w = slice_2d.shape

        # Padding minimo si es mas pequeno que el patch
        pad_h = max(0, patch_h - h)
        pad_w = max(0, patch_w - w)
        top, bottom = pad_h // 2, pad_h - pad_h // 2
        left, right = pad_w // 2, pad_w - pad_w // 2
        slice_padded = np.pad(slice_2d, ((top, bottom), (left, right)), mode="constant", constant_values=0)
        H_p, W_p = slice_padded.shape

        steps = compute_steps_for_sliding_window((H_p, W_p), PATCH_SIZE, TILE_STEP_SIZE)

        logits_sum = np.zeros((4, H_p, W_p), dtype=np.float32)
        weight_sum = np.zeros((H_p, W_p), dtype=np.float32)

        for sx in steps[0]:
            for sy in steps[1]:
                parche = slice_padded[sx:sx + patch_h, sy:sy + patch_w].astype(np.float32)
                logits_parche = motor.inferir_parche(parche)
                logits_sum[:, sx:sx + patch_h, sy:sy + patch_w] += logits_parche * gaussian_map
                weight_sum[sx:sx + patch_h, sy:sy + patch_w] += gaussian_map

        logits_promedio = logits_sum / np.clip(weight_sum, 1e-8, None)
        # Deshacer el padding minimo
        logits_final = logits_promedio[:, top:top + h, left:left + w]
        logits_volumen[:, z, :, :] = logits_final

    return logits_volumen


# =========================================================================
# 5) RECONVERSION AL ESPACIO ORIGINAL
# =========================================================================
def reconvertir_a_espacio_original(logits_volumen, propiedades):
    segmentacion_remuestreada = np.argmax(logits_volumen, axis=0).astype(np.uint8)  # (Z, Y, X)

    shape_original = propiedades["shape_original"]
    eje_z = propiedades["eje_z_original"]
    Z_orig = shape_original[eje_z]
    ejes_inplane = [i for i in range(3) if i != eje_z]
    H_orig, W_orig = shape_original[ejes_inplane[0]], shape_original[ejes_inplane[1]]

    # Remuestreo inverso SOLO del plano, con orden 0 (nearest) para no inventar clases nuevas
    factor_h = H_orig / segmentacion_remuestreada.shape[1]
    factor_w = W_orig / segmentacion_remuestreada.shape[2]
    seg_zyx_original = zoom(segmentacion_remuestreada, (1.0, factor_h, factor_w), order=0, mode="nearest")

    # Devolver el eje Z a su posicion original
    seg_final = np.moveaxis(seg_zyx_original, 0, eje_z)
    return seg_final.astype(np.uint8)


# =========================================================================
# MAIN
# =========================================================================
def main():
    if len(sys.argv) != 4:
        print("Uso: python3 inferencia_jetson.py <entrada.nii.gz> <engine> <salida.nii.gz>")
        sys.exit(1)

    ruta_entrada, ruta_engine, ruta_salida = sys.argv[1], sys.argv[2], sys.argv[3]

    print(f"Cargando y preprocesando {ruta_entrada} ...")
    data_norm, propiedades = cargar_y_preprocesar(ruta_entrada)
    print(f"Shape original: {propiedades['shape_original']}, "
          f"shape remuestreada: {propiedades['shape_remuestreada']}")

    print(f"Cargando engine {ruta_engine} ...")
    motor = MotorTensorRT(ruta_engine)

    print("Segmentando (sliding window)...")
    logits_volumen = segmentar_volumen(data_norm, motor)

    print("Reconvirtiendo al espacio original del paciente...")
    seg_final = reconvertir_a_espacio_original(logits_volumen, propiedades)

    img_original = nib.load(ruta_entrada)
    seg_nifti = nib.Nifti1Image(seg_final, img_original.affine, img_original.header)
    nib.save(seg_nifti, ruta_salida)
    print(f"Segmentacion guardada en: {ruta_salida}")
    print(f"Voxeles por clase: {[int((seg_final == c).sum()) for c in range(4)]}")


if __name__ == "__main__":
    main()