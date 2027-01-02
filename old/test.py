# import pickle

# with open("models/metadata_encoders.pkl", "rb") as f:
#     data = pickle.load(f)

# print(type(data))
# print(data)


import torch

ckpt = torch.load("models/dermassist_multimodal_convnext_small_final.pt", map_location="cpu")

print(ckpt.keys())              # see all saved keys
print(ckpt["temperature"])      # the temperature value