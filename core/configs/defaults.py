from yacs.config import CfgNode as CN


_C = CN()
cfg = _C
cfg.MULTI_GPU = False
cfg.LARGE = 32


# ----------------------------- Model options ------------------------------- #
_C.MODEL = CN()

_C.MODEL.ARCH = 'Standard'

_C.MODEL.NUM_CLASSES = 10

_C.MODEL.EPISODIC = False

_C.MODEL.PROJECTION = CN()

_C.MODEL.PROJECTION.HEAD = "linear"
_C.MODEL.PROJECTION.EMB_DIM = 2048
_C.MODEL.PROJECTION.FEA_DIM = 128

# ----------------------------- Corruption options -------------------------- #
_C.CORRUPTION = CN()

_C.CORRUPTION.DATASET = 'cifar10'
_C.CORRUPTION.SOURCE = ''
_C.CORRUPTION.TYPE = ['gaussian_noise', 'shot_noise', 'impulse_noise',
                      'defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur',
                      'snow', 'frost', 'fog', 'brightness', 'contrast',
                      'elastic_transform', 'pixelate', 'jpeg_compression']
_C.CORRUPTION.SEVERITY = [5, 4, 3, 2, 1]
_C.CORRUPTION.NUM_EX = 10000
_C.CORRUPTION.NUM_CLASS = -1

# ----------------------------- Input options -------------------------- #
_C.INPUT = CN()

_C.INPUT.SIZE = (32, 32)
_C.INPUT.INTERPOLATION = "bilinear"
_C.INPUT.PIXEL_MEAN = [0.485, 0.456, 0.406]
_C.INPUT.PIXEL_STD = [0.229, 0.224, 0.225]
_C.INPUT.TRANSFORMS = ("normalize", )

# ----------------------------- loader options -------------------------- #
_C.LOADER = CN()

_C.LOADER.SAMPLER = CN()
_C.LOADER.SAMPLER.TYPE = "sequence"
_C.LOADER.SAMPLER.GAMMA = 0.1

_C.LOADER.NUM_WORKS = 2


# ------------------------------- Batch norm options ------------------------ #
_C.BN = CN()
_C.BN.EPS = 1e-5
_C.BN.MOM = 0.1

# ------------------------------- Optimizer options ------------------------- #
_C.OPTIM = CN()
_C.OPTIM.STEPS = 1
_C.OPTIM.LR = 1e-3

_C.OPTIM.METHOD = 'Adam'
_C.OPTIM.BETA = 0.9
_C.OPTIM.MOMENTUM = 0.9
_C.OPTIM.DAMPENING = 0.0
_C.OPTIM.NESTEROV = True
_C.OPTIM.WD = 0.0
_C.OPTIM.BATCH_SIZE = 32

# ------------------------------- Testing options --------------------------- #
_C.TEST = CN()
_C.TEST.BATCH_SIZE = 32

# --------------------------------- CUDNN options --------------------------- #
_C.CUDNN = CN()
_C.CUDNN.BENCHMARK = True

# ---------------------------------- Misc options --------------------------- #

_C.DESC = ""
_C.SEED = -1
_C.OUTPUT_DIR = "./output"
_C.DATA_DIR =  "./datasets"
_C.CKPT_DIR = "./ckpt"
_C.LOG_DEST = "log.txt"

_C.LOG_TIME = ''
_C.DEBUG = 0

# tta method specific
_C.ADAPTER = CN()

_C.ADAPTER.NAME = ""

_C.ADAPTER.RoTTA = CN()
_C.ADAPTER.RoTTA.MEMORY_SIZE = 64
_C.ADAPTER.RoTTA.UPDATE_FREQUENCY = 64
_C.ADAPTER.RoTTA.NU = 0.001
_C.ADAPTER.RoTTA.ALPHA = 0.05
_C.ADAPTER.RoTTA.LAMBDA_T = 1.0
_C.ADAPTER.RoTTA.LAMBDA_U = 1.0

_C.ADAPTER.DATTA = CN()
_C.ADAPTER.DATTA.ALPHA = 0.5  # Equation 6,7
_C.ADAPTER.DATTA.THETA = 0.8  # Equation 8
_C.ADAPTER.DATTA.WINDOW_SHORT = 3  # containing around 3*40 = 120 samples
_C.ADAPTER.DATTA.WINDOW_LONG = 15  # containing around 15*40 = 600 samples
_C.ADAPTER.DATTA.TAU = 1.1

_C.ADAPTER.EATA = CN()
_C.ADAPTER.EATA.FISHER_ALPHA = 2000
_C.ADAPTER.EATA.D_MARGIN = 0.05
_C.ADAPTER.EATA.NUM_SAMPLES = 2000

_C.ADAPTER.CoTTA = CN()
_C.ADAPTER.CoTTA.RST_M = 0.01 
_C.ADAPTER.CoTTA.AP = 0.92  
_C.ADAPTER.CoTTA.STEPS = 1
_C.ADAPTER.CoTTA.EPISODIC = False
_C.ADAPTER.CoTTA.MT_ALPHA = 0.999

_C.ADAPTER.LAME = CN()
_C.ADAPTER.LAME.AFFINITY = "rbf"
_C.ADAPTER.LAME.KNN = 5
_C.ADAPTER.LAME.SIGMA = 1.0
_C.ADAPTER.LAME.FORCE_SYMMETRY = False

_C.ADAPTER.SAR = CN()
_C.ADAPTER.SAR.RESET_CONSTANT_EM = 0.2

_C.ADAPTER.TENT = CN()
_C.ADAPTER.TENT.UPDATE_STEPS = 1

_C.ADAPTER.NOTE = CN()
_C.ADAPTER.NOTE.MEMORY_SIZE = 64
_C.ADAPTER.NOTE.UPDATE_EVERY_X = 64       # Update model every X samples
_C.ADAPTER.NOTE.EPOCHS = 1                # Training epochs per update
_C.ADAPTER.NOTE.TEMPERATURE = 1.0         # Temperature for entropy loss
_C.ADAPTER.NOTE.USE_LEARNED_STATS = False # Use running stats (true) or batch stats (false)
_C.ADAPTER.NOTE.BN_MOMENTUM = 0.1   
_C.ADAPTER.NOTE.MEMORY_TYPE = "PBRS"
_C.ADAPTER.NOTE.USE_IABN = True
_C.ADAPTER.NOTE.IABN_K = 4.0          
_C.ADAPTER.NOTE.THRESH = 0.0
_C.ADAPTER.NOTE.TRAIN_STEPS = 3  
_C.ADAPTER.NOTE.TEMP = 1.0
_C.ADAPTER.NOTE.NO_ADAPT = False
_C.ADAPTER.NOTE.NO_OPTIM = False

_C.ADAPTER.TRIBE = CN()
_C.ADAPTER.TRIBE.ETA = 0.005
_C.ADAPTER.TRIBE.GAMMA = 0.0
_C.ADAPTER.TRIBE.LAMBDA = 0.5
_C.ADAPTER.TRIBE.H0 = 0.05

_C.ADAPTER.PALM = CN()
_C.ADAPTER.PALM.BETA3 = 0.5
_C.ADAPTER.PALM.TEMP = 50.0
_C.ADAPTER.PALM.THRESH = 1.0
_C.ADAPTER.PALM.LAMBDA = 0.01

_C.ADAPTER.DAS = CN()
_C.ADAPTER.DAS.TAU = 1.0
_C.ADAPTER.DAS.BN_ONLY = True

_C.ADAPTER.BPTTA = CN()
_C.ADAPTER.BPTTA.UPDATE_FREQUENCY = 64 
_C.ADAPTER.BPTTA.NU = 0.001 
_C.ADAPTER.BPTTA.ALPHA = 0.05
_C.ADAPTER.BPTTA.BATCH_SIZE_PER_CLASS = 1
_C.ADAPTER.BPTTA.LAMBDA = 1.0 
_C.ADAPTER.BPTTA.MEMORY_SIZE = 64 
_C.ADAPTER.BPTTA.MEMORY_PER_CLASS = 1
_C.ADAPTER.BPTTA.CONF_THRESH = 0.8
_C.ADAPTER.BPTTA.LAMBDA_PROTO = 0.5

cfg.ADAPTER.CLIP_GRAD_NORM = 1.0

# --------------------------------- Default config -------------------------- #
_CFG_DEFAULT = _C.clone()
_CFG_DEFAULT.freeze()

