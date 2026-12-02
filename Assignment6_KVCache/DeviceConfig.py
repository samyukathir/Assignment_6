import torch

# The handout code assumes CUDA; pick the best available device so it also runs on Apple Silicon (MPS) or CPU.
if torch.cuda.is_available():
    DEVICE = torch.device('cuda')
elif torch.backends.mps.is_available():
    DEVICE = torch.device('mps')
else:
    DEVICE = torch.device('cpu')
