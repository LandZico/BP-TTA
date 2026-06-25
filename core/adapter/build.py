from .base_adapter import BaseAdapter
from .rotta import RoTTA
from .tent import Tent
from .source import Source
from .note import NOTE
from .datta import DATTA
from .eata import EATA
from .cotta import CoTTA
from .lame import LAME
from .sar import SAR
from .bptta import BPTTA
from .palm import PALM
from .das import DAS


def build_adapter(cfg) -> type[BaseAdapter]:
    if cfg.ADAPTER.NAME == "rotta":
        return RoTTA
    elif cfg.ADAPTER.NAME == "tent":  
        return Tent
    elif cfg.ADAPTER.NAME == "source":  
        return Source
    elif cfg.ADAPTER.NAME == "note":  
        return NOTE
    elif cfg.ADAPTER.NAME == "datta":
        return DATTA
    elif cfg.ADAPTER.NAME == "bptta":
        return BPTTA
    elif cfg.ADAPTER.NAME == "eata":
        return EATA
    elif cfg.ADAPTER.NAME == "cotta":
        return CoTTA
    elif cfg.ADAPTER.NAME == "lame":
        return LAME
    elif cfg.ADAPTER.NAME == "sar":
        return SAR
    elif cfg.ADAPTER.NAME == "palm":
        return PALM
    elif cfg.ADAPTER.NAME == "das":
        return DAS
    else:
        raise NotImplementedError("Implement your own adapter")

