
from models.network import MultiModalSRNet
from config import config
model = MultiModalSRNet(config)
print(sum(p.numel() for p in model.parameters()) / 1e6, "M")