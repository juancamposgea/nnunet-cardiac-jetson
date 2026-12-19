"""
Compila model.onnx a INT8 usando un calibrador de entropia (IInt8EntropyCalibrator2),
igual que describe la metodologia del TFG de referencia (Seccion 3.4, Tabla 3).

Uso:
    python3 build_int8_engine.py
"""

import os
import glob
import numpy as np
import torch
import tensorrt as trt

TRT_LOGGER = trt.Logger(trt.Logger.INFO)

CALIB_DATA_DIR = "calibracion_int8_npy"
CACHE_FILE = "calibracion_int8.cache"
ONNX_PATH = "model.onnx"
ENGINE_OUT = "model_int8.engine"


class NnUNetEntropyCalibrator(trt.IInt8EntropyCalibrator2):
    """
    Calibrador de entropia (mismo algoritmo que usa TensorRT por defecto y que
    empleo el TFG de referencia): minimiza la divergencia KL entre la distribucion
    en punto flotante de cada tensor y su version cuantizada a 8 bits.
    """

    def __init__(self, calib_data_dir, cache_file, batch_size=1):
        super().__init__()
        self.cache_file = cache_file
        self.batch_size = batch_size
        self.files = sorted(glob.glob(os.path.join(calib_data_dir, "*.npy")))
        if not self.files:
            raise FileNotFoundError(f"No se encontraron .npy en {calib_data_dir}")
        print(f"Calibrador: {len(self.files)} muestras de calibracion encontradas.")

        self.current_index = 0
        sample = np.load(self.files[0])
        self.input_shape = sample.shape  # esperado: (1, 1, 320, 320)
        print(f"Shape de calibracion: {self.input_shape}")

        # Reservamos memoria en GPU UNA sola vez y la reutilizamos en cada batch
        self.device_input = torch.empty(self.input_shape, dtype=torch.float32, device="cuda")

    def get_batch_size(self):
        return self.batch_size

    def get_batch(self, names):
        if self.current_index >= len(self.files):
            return None

        ruta = self.files[self.current_index]
        data = np.load(ruta)
        if data.shape != self.input_shape:
            raise ValueError(f"Shape inesperado en {ruta}: {data.shape} (se esperaba {self.input_shape})")

        self.device_input.copy_(torch.from_numpy(data))
        self.current_index += 1

        if self.current_index % 50 == 0 or self.current_index == len(self.files):
            print(f"  Calibrando: {self.current_index}/{len(self.files)}")

        return [int(self.device_input.data_ptr())]

    def read_calibration_cache(self):
        if os.path.exists(self.cache_file):
            print(f"Reutilizando cache de calibracion existente: {self.cache_file}")
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        with open(self.cache_file, "wb") as f:
            f.write(cache)
        print(f"Cache de calibracion guardada en: {self.cache_file}")


def main():
    trt.init_libnvinfer_plugins(TRT_LOGGER, "")
    builder = trt.Builder(TRT_LOGGER)
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, TRT_LOGGER)

    print(f"Parseando {ONNX_PATH} ...")
    with open(ONNX_PATH, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            raise RuntimeError("Fallo al parsear el ONNX.")
    print("ONNX parseado correctamente.")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    config.set_flag(trt.BuilderFlag.INT8)
    # Verbosidad detallada, igual que en FP32/FP16, para poder inspeccionar
    # el reparto de precision por capa mas adelante (como en la Tabla 8 del TFG de referencia)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    calibrator = NnUNetEntropyCalibrator(CALIB_DATA_DIR, CACHE_FILE, batch_size=1)
    config.int8_calibrator = calibrator

    print("\nIniciando build del engine INT8 (calibracion + optimizacion)...")
    print("Esto puede tardar varios minutos (pasa por los 235 batches de calibracion "
          "ademas de la fase normal de autotuning).\n")

    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        raise RuntimeError("La construccion del engine INT8 fallo.")

    with open(ENGINE_OUT, "wb") as f:
        f.write(serialized_engine)

    print(f"\nEngine INT8 guardado en: {ENGINE_OUT}")
    print(f"Tamano: {os.path.getsize(ENGINE_OUT) / (1024*1024):.1f} MiB")


if __name__ == "__main__":
    main()
