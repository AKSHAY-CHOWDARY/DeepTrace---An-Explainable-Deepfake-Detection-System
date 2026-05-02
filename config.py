import torch
import os
import random
import numpy as np

class Config:
    # ------------------------------------------------------------------ #
    #  Dataset paths — adjust to your actual folder structure             #
    # ------------------------------------------------------------------ #
    DATASET_ROOT      = 'dataset'
    CELEBDF_PATH      = os.path.join(DATASET_ROOT, 'celebdf')
    FACEFORENSICS_PATH = os.path.join(DATASET_ROOT, 'faceforensics')

    # ------------------------------------------------------------------ #
    #  Model parameters                                                   #
    # ------------------------------------------------------------------ #
    NUM_FRAMES    = 8           # frames extracted per video
    IMAGE_SIZE    = (224, 224)
    BATCH_SIZE    = 4           # increase to 8 if you have >8 GB VRAM
    NUM_WORKERS   = 0
    PIN_MEMORY    = False

    # ------------------------------------------------------------------ #
    #  Model architecture                                                 #
    # ------------------------------------------------------------------ #
    CNN_FEATURE_SIZE  = 2048
    LSTM_HIDDEN_SIZE  = 512
    LSTM_NUM_LAYERS   = 1
    DROPOUT           = 0.5

    # ------------------------------------------------------------------ #
    #  Training phases                                                    #
    # ------------------------------------------------------------------ #
    EPOCHS             = 30
    UNFREEZE_LAYER4_EP = 3      # epoch to run partial_fine_tune()
    UNFREEZE_ALL_EP    = 10     # epoch to unfreeze whole CNN

    # ------------------------------------------------------------------ #
    #  Learning rates (differential for fine-tuning)                      #
    # ------------------------------------------------------------------ #
    LR_HEAD       = 1e-4        # LSTM + classifier (always)
    LR_LAYER4     = 5e-5        # layer4 after epoch 3
    LR_BACKBONE   = 1e-5        # early CNN layers after epoch 10
    WEIGHT_DECAY  = 1e-4

    # ------------------------------------------------------------------ #
    #  Loss                                                               #
    # ------------------------------------------------------------------ #
    POS_WEIGHT    = 1.5         # handles class imbalance

    # ------------------------------------------------------------------ #
    #  Compression augmentation range                                     #
    # ------------------------------------------------------------------ #
    # FF++ uses heavy H.264 compression (quality ~23).
    # Widening the range forces the model to generalise across codecs.
    COMPRESS_MIN  = 23
    COMPRESS_MAX  = 100

    # ------------------------------------------------------------------ #
    #  Device / paths                                                     #
    # ------------------------------------------------------------------ #
    DEVICE          = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    MODEL_SAVE_PATH = 'checkpoints'
    LOGS_PATH       = 'logs'
    TARGET_LAYER    = 'layer4'

    SEED = 42

    @staticmethod
    def set_seed():
        random.seed(Config.SEED)
        np.random.seed(Config.SEED)
        torch.manual_seed(Config.SEED)
        torch.cuda.manual_seed(Config.SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False