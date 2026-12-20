"""Model architecture - copied verbatim from Section 8 of the training notebook
(multimodal-aggregated-skin-kaggle.ipynb).

Do NOT change layer names, sizes or order: the saved state_dict must load with strict key matching.
(Classifier head is Dropout -> Linear -> ReLU -> Linear, i.e. keys classifier.1.* and classifier.3.*)
"""
import timm
import torch
import torch.nn as nn


class MetadataEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim=64, out_dim=64, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim), nn.BatchNorm1d(out_dim), nn.ReLU(inplace=True), nn.Dropout(dropout),
        )

    def forward(self, m):
        return self.net(m)


class MultimodalClassifier(nn.Module):
    def __init__(self, num_classes, metadata_dim, meta_embed_dim=64, backbone="convnext_small", pretrained=True,
                 mode="multimodal", meta_dropout=0.3, modality_dropout=0.0, fusion_dropout=0.0):
        super().__init__()
        assert mode in ("multimodal", "image", "meta")
        self.mode = mode
        self.modality_dropout = modality_dropout
        img_dim, meta_dim_out = 0, 0
        if mode in ("multimodal", "image"):
            self.image_encoder = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
            img_dim = self.image_encoder.num_features
        if mode in ("multimodal", "meta"):
            self.metadata_encoder = MetadataEncoder(metadata_dim, 64, meta_embed_dim, meta_dropout)
            meta_dim_out = meta_embed_dim
        self.classifier = nn.Sequential(
            nn.Dropout(fusion_dropout), nn.Linear(img_dim + meta_dim_out, 256), nn.ReLU(inplace=True),
            nn.Linear(256, num_classes),
        )
        self.img_embed_dim, self.meta_embed_dim = img_dim, meta_dim_out

    def forward(self, image, metadata):
        feats = []
        if self.mode in ("multimodal", "image"):
            feats.append(self.image_encoder(image))
        if self.mode in ("multimodal", "meta"):
            z_meta = self.metadata_encoder(metadata)
            if self.training and self.modality_dropout > 0 and self.mode == "multimodal":
                keep = (torch.rand(z_meta.size(0), 1, device=z_meta.device) >= self.modality_dropout).to(z_meta.dtype)
                z_meta = z_meta * keep
            feats.append(z_meta)
        z = torch.cat(feats, dim=1) if len(feats) > 1 else feats[0]
        return self.classifier(z)
