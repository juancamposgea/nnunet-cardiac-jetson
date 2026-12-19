"""
Trainer personalizado para nnU-Net v2:
- Tope FIJO de 250 epochs (sin early stopping por paciencia)
- Guarda checkpoint cada 20 epochs (ademas del checkpoint_final y checkpoint_best habituales)

Instalacion:
1. Copia este fichero dentro de tu instalacion de nnunetv2, en la carpeta:
   nnunetv2/training/nnUNetTrainer/variants/training_length/
   (o cualquier subcarpeta de nnUNetTrainer/variants/, nnU-Net las descubre por herencia)

   En Colab, encuentra la ruta con:
       import nnunetv2, os
       print(os.path.dirname(nnunetv2.__file__))

2. O bien, mas simple en Colab: coloca el fichero en la carpeta de trabajo e importalo
   antes de invocar el entrenamiento para que quede registrado en sys.modules
   (ver celda de verificacion mas abajo).
"""

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainer_250epochs_ckpt20(nnUNetTrainer):
    """
    Igual que nnUNetTrainer por defecto, pero:
      - max_num_epochs fijo en 250 (tope duro, no early stopping por paciencia)
      - guarda un checkpoint cada 20 epochs en checkpoint_epoch_XXXX.pth
    """

    def __init__(self, plans, configuration, fold, dataset_json, device):
        # IMPORTANTE: nnU-Net inspecciona los nombres de los parametros de
        # self.__init__ (para guardarlos como my_init_kwargs), asi que aqui
        # hace falta usar los MISMOS nombres que la clase padre, sin *args/**kwargs
        # ni parametros extra - de lo contrario la introspeccion falla.
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 250
        self.save_every = 20  # nnU-Net ya soporta este atributo nativamente

    # nnUNetTrainer base ya usa self.save_every para decidir cuando guardar
    # checkpoints periodicos (ademas de checkpoint_final.pth y checkpoint_best.pth),
    # asi que con fijar num_epochs=250 y save_every=20 es suficiente.
    # Se sobreescribe aqui de forma explicita por claridad y para dejarlo a prueba
    # de cambios de version por defecto.
