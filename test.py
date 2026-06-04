import torch
import torch.nn as nn
from net.network import *

B=2
L=10         # x(B,L,d_model)-->(B,heads,L,dk) -->(B,L,d_model)
d_model = 32  # x(2,5,32)  -->  attn(2,4, 5, 8) --> postX(2,5,32)

x = torch.randn(B, L, d_model)
pe = PositionEncoder(d_model)

out = pe(x)



print(out[1,1])
print(out[1,2])


