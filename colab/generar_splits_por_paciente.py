"""
Genera splits_final.json para nnU-Net v2 garantizando que NINGUN paciente
aparezca simultaneamente en train y en val (split a nivel de PACIENTE,
no a nivel de volumen/instante).

Uso (en Colab, con las variables de entorno nnUNet_raw / nnUNet_preprocessed
ya apuntando a las carpetas *_2):

    python generar_splits_por_paciente.py \
        --imagesTr /content/.../nnUNet_raw_2/Dataset001_Corazon/imagesTr \
        --preprocessed_dataset_dir /content/.../nnUNet_preprocessed_2/Dataset001_Corazon \
        --n_val_patients 30 \
        --seed 42

Requisitos del patron de nombres: {PacienteID}_t{instante}_0000.nii.gz
"""

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

CASE_PATTERN = re.compile(r"^(?P<patient>.+?)_t(?P<time>\d+)_0000\.nii\.gz$")


def collect_cases_by_patient(images_dir: Path):
    patient_to_cases = defaultdict(list)
    unmatched = []

    for f in sorted(images_dir.iterdir()):
        if not f.name.endswith(".nii.gz"):
            continue
        m = CASE_PATTERN.match(f.name)
        if not m:
            unmatched.append(f.name)
            continue
        patient_id = m.group("patient")
        # case_identifier tal como lo espera nnU-Net: SIN el sufijo de canal _0000
        case_identifier = f.name[: -len("_0000.nii.gz")]
        patient_to_cases[patient_id].append(case_identifier)

    if unmatched:
        print(f"[AVISO] {len(unmatched)} ficheros no encajan con el patron esperado:")
        for u in unmatched[:10]:
            print(f"   - {u}")
        if len(unmatched) > 10:
            print(f"   ... y {len(unmatched) - 10} mas")

    return patient_to_cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imagesTr", required=True, type=Path)
    ap.add_argument("--preprocessed_dataset_dir", required=True, type=Path,
                     help="Carpeta nnUNet_preprocessed_2/DatasetXXX_Nombre")
    ap.add_argument("--n_val_patients", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true",
                     help="Sobreescribir splits_final.json si ya existe")
    args = ap.parse_args()

    if not args.imagesTr.is_dir():
        sys.exit(f"ERROR: no existe {args.imagesTr}")

    out_path = args.preprocessed_dataset_dir / "splits_final.json"
    if out_path.exists() and not args.overwrite:
        sys.exit(f"ERROR: {out_path} ya existe. Usa --overwrite si quieres regenerarlo.")

    patient_to_cases = collect_cases_by_patient(args.imagesTr)
    patients = sorted(patient_to_cases.keys())

    total_volumenes = sum(len(v) for v in patient_to_cases.values())
    print(f"Pacientes detectados: {len(patients)}")
    print(f"Volumenes (imagenes) detectados: {total_volumenes}")

    # Aviso si algun paciente no tiene exactamente 2 instantes
    raros = {p: len(c) for p, c in patient_to_cases.items() if len(c) != 2}
    if raros:
        print(f"[AVISO] {len(raros)} pacientes NO tienen exactamente 2 instantes: {raros}")

    if args.n_val_patients >= len(patients):
        sys.exit("ERROR: n_val_patients >= numero total de pacientes")

    rng = random.Random(args.seed)
    patients_shuffled = patients[:]
    rng.shuffle(patients_shuffled)

    val_patients = sorted(patients_shuffled[: args.n_val_patients])
    train_patients = sorted(patients_shuffled[args.n_val_patients:])

    # Verificacion de integridad: interseccion vacia
    assert not (set(val_patients) & set(train_patients)), "FUGA DETECTADA entre train y val"

    train_cases = sorted(c for p in train_patients for c in patient_to_cases[p])
    val_cases = sorted(c for p in val_patients for c in patient_to_cases[p])

    # Doble verificacion a nivel de caso: ningun prefijo de paciente compartido
    train_prefixes = {c.rsplit("_t", 1)[0] for c in train_cases}
    val_prefixes = {c.rsplit("_t", 1)[0] for c in val_cases}
    assert not (train_prefixes & val_prefixes), "FUGA DETECTADA a nivel de caso"

    # nnU-Net v2 espera una LISTA de folds; generamos solo el fold 0
    # (si quieres 5-fold CV agrupado por paciente, dimelo y lo ampliamos con GroupKFold)
    splits = [{"train": train_cases, "val": val_cases}]

    args.preprocessed_dataset_dir.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(splits, f, indent=2)

    print("\n--- RESUMEN ---")
    print(f"Train: {len(train_patients)} pacientes -> {len(train_cases)} volumenes")
    print(f"Val:   {len(val_patients)} pacientes -> {len(val_cases)} volumenes")
    print(f"Escrito en: {out_path}")
    print("Verificado: sin interseccion de pacientes entre train y val.")


if __name__ == "__main__":
    main()
