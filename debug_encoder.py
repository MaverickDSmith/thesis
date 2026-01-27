import torch
import sys
import os
sys.path.append('encoders')
from binary_encoder import float_to_binary32_torch

# Test what float_to_binary32_torch returns
test_tensor = torch.tensor([-0.5, 0.3, 0.1])
result = float_to_binary32_torch(test_tensor)

print("Testing float_to_binary32_torch:")
print(f"Input: {test_tensor}")
print(f"Output type: {type(result)}")
print(f"Output: {result}")
print()
for i, val in enumerate(result):
    print(f"  [{i}] type={type(val)}, value='{val}'")
    print(f"       First 10 chars: '{val[:10]}'")
