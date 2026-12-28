"""
Compila model.onnx a INT8 con FP16 habilitado (27-12-2026).
Es 02_build_int8.py de diciembre con una sola linea nueva: BuilderFlag.FP16.

    entropy     IInt8EntropyCalibrator2 (el usado hasta ahora)
    minmax      IInt8MinMaxCalibrator   (rango completo, sin recorte)
    percentile  IInt8LegacyCalibrator   con cuantil 0.9999 (recorte al percentil 99.99)

Cada compilacion usa SU PROPIA cache (calib_<tag>.cache). Si ya existe, se aborta,
para no reutilizar por error una calibracion anterior.

Uso:
    python3 02_build_int8_fp16.py --algo entropy    --calib calib_v2_npy --tag v2_entropy
    python3 02_build_int8_fp16.py --algo minmax     --calib calib_v2_npy --tag v2_minmax
    python3 02_build_int8_fp16.py --algo percentile --calib calib_v2_npy --tag v2_percentil
Salida:
    model_int8_<tag>.engine, calib_<tag>.cache, logs/build_<tag>.txt (si se lanza con el .sh)
"""
import os, glob, argparse, time
import numpy as np
import torch
import tensorrt as trt

TRT_LOGGER = trt.Logger(trt.Logger.INFO)
ONNX_PATH = "model.onnx"


def hacer_calibrador(base):
    class Calibrador(base):
        def __init__(self, carpeta, cache):
            base.__init__(self)
            self.cache = cache
            self.files = sorted(glob.glob(os.path.join(carpeta, "*.npy")))
            if not self.files:
                raise FileNotFoundError(f"No hay .npy en {carpeta}")
            self.i = 0
            self.shape = np.load(self.files[0]).shape
            self.buf = torch.empty(self.shape, dtype=torch.float32, device="cuda")
            print(f"Calibrador {base.__name__}: {len(self.files)} parches, shape {self.shape}")

        def get_batch_size(self):
            return 1

        def get_batch(self, names):
            if self.i >= len(self.files):
                return None
            self.buf.copy_(torch.from_numpy(np.load(self.files[self.i])))
            self.i += 1
            if self.i % 100 == 0 or self.i == len(self.files):
                print(f"  calibrando {self.i}/{len(self.files)}")
            return [int(self.buf.data_ptr())]

        def read_calibration_cache(self):
            return None  # nunca reutilizar: siempre se calibra de cero

        def write_calibration_cache(self, cache):
            with open(self.cache, "wb") as f:
                f.write(cache)
            print(f"Cache guardada en {self.cache}")

        # solo para el calibrador legacy (percentil)
        def get_quantile(self):
            return 0.9999

        def get_regression_cutoff(self):
            return 1.0

        def read_histogram_cache(self, length):
            return None

        def write_histogram_cache(self, data, length):
            return None
    return Calibrador


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["entropy", "minmax", "percentile"], required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()

    cache = f"calib_{a.tag}.cache"
    engine_out = f"model_int8_{a.tag}.engine"
    for f in (cache, engine_out):
        if os.path.exists(f):
            raise SystemExit(f"{f} ya existe: no se sobrescribe. Cambia el --tag o borralo a mano.")

    base = {"entropy": trt.IInt8EntropyCalibrator2,
            "minmax": trt.IInt8MinMaxCalibrator,
            "percentile": trt.IInt8LegacyCalibrator}[a.algo]

    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)
    with open(ONNX_PATH, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            raise RuntimeError("Fallo al parsear el ONNX")

    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.INT8)
    config.set_flag(trt.BuilderFlag.FP16)   # UNICO cambio: lo que no vaya en INT8 puede ir en FP16
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.int8_calibrator = hacer_calibrador(base)(a.calib, cache)

    t0 = time.time()
    print(f"INT8+FP16 | TensorRT {trt.__version__} | algoritmo {a.algo} | tag {a.tag}")
    serial = builder.build_serialized_network(network, config)
    if serial is None:
        raise RuntimeError("Fallo la construccion del engine")
    with open(engine_out, "wb") as f:
        f.write(serial)
    print(f"Engine guardado: {engine_out} ({os.path.getsize(engine_out)/2**20:.1f} MiB) en {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
