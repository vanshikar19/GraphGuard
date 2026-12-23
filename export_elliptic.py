'''Bundle the residual checkpoint and its training-only scaler for the worker.'''
import json
from pathlib import Path
import torch

out = Path(__file__).parent/'results'
state = torch.load(out/'residual.pt', map_location='cpu', weights_only=True)
model = dict(mean=state['mean'].tolist(), scale=state['scale'].tolist(),
             threshold=state['threshold'], **{k:v.tolist() for k,v in state['weights'].items()})
(out/'elliptic_model.json').write_text(json.dumps(model))
