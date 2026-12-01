# packages
import time
import h5py
from pathlib import Path
from typing import Optional, Literal

# Local classes
from core.mesh import Mesh
from core.fields import FlowField, FaceField
from core.settings import SolveSettings, PlotSettings




class DataSaver:

    def __init__(resultFolder: str, fileName: str):
        self.path = Path(filename)
        # path.parent.mkdir(parents=True, exist_ok=True)
        # mesh = fields.mesh
        self.file = h5py.File(resultFolder+fileName)



    def save_width_field():

        pass

    def save_depth_field():

        pass

    def save_mesh():
        
        pass

    pass
