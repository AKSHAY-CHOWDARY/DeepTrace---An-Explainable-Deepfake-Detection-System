import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights


# ------------------------------------------------------------------ #
#  Temporal attention: learns one scalar weight per frame             #
# ------------------------------------------------------------------ #
class TemporalAttention(nn.Module):
    def __init__(self, feature_size):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(feature_size, feature_size // 8),
            nn.ReLU(),
            nn.Linear(feature_size // 8, 1),   # scalar per timestep
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: (B, T, F)
        weights = self.attention(x)            # (B, T, 1)
        return x * weights                     # broadcast over F


# ------------------------------------------------------------------ #
#  Channel attention (SE-style): re-weights feature dimensions       #
#  Added on top of temporal attention for richer representation      #
# ------------------------------------------------------------------ #
class ChannelAttention(nn.Module):
    def __init__(self, feature_size, reduction=8):
        super().__init__()
        self.se = nn.Sequential(
            nn.Linear(feature_size, feature_size // reduction),
            nn.ReLU(),
            nn.Linear(feature_size // reduction, feature_size),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: (B, T, F) — apply SE over the feature dimension
        se_weights = self.se(x)                # (B, T, F)
        return x * se_weights


# ------------------------------------------------------------------ #
#  Main model                                                         #
# ------------------------------------------------------------------ #
class DeepfakeModel(nn.Module):
    def __init__(self, num_frames=8, feature_size=2048,
                 hidden_size=512, dropout=0.5):
        super().__init__()

        # ── CNN backbone ──────────────────────────────────────────── #
        backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        # strip the global pool and FC; keep spatial features
        self.cnn = nn.Sequential(*list(backbone.children())[:-1])
        # output: (B*T, 2048, 1, 1)

        # freeze entire CNN at init — warm-up strategy
        self.freeze_cnn()

        # ── Attention ─────────────────────────────────────────────── #
        self.temporal_attn = TemporalAttention(feature_size)
        self.channel_attn  = ChannelAttention(feature_size)

        # ── Temporal module: BiLSTM ───────────────────────────────── #
        self.lstm = nn.LSTM(
            input_size=feature_size,
            hidden_size=hidden_size,
            num_layers=2,               # 2 layers for deeper temporal modelling
            batch_first=True,
            bidirectional=True,
            dropout=dropout             # inter-layer dropout
        )

        # ── Temporal pooling attention ────────────────────────────── #
        self.pool_attn = nn.Sequential(
            nn.Linear(hidden_size * 2, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

        # ── Classifier head ──────────────────────────────────────── #
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(64, 1)
        )

    # ---------------------------------------------------------------- #
    def forward(self, x):
        """
        x : (B, T, C, H, W)
        returns logits : (B, 1)
        """
        B, T, C, H, W = x.shape

        # ── CNN features ─────────────────────────────────────────── #
        x = x.view(B * T, C, H, W)
        features = self.cnn(x)                  # (B*T, 2048, 1, 1)
        features = features.view(B * T, -1)     # (B*T, 2048)
        features = features.view(B, T, -1)      # (B,   T,   2048)

        # ── Dual attention ───────────────────────────────────────── #
        features = self.temporal_attn(features) # (B, T, 2048)
        features = self.channel_attn(features)  # (B, T, 2048)

        # ── BiLSTM ───────────────────────────────────────────────── #
        lstm_out, _ = self.lstm(features)       # (B, T, 1024)

        # ── Attention pooling over time ───────────────────────────── #
        attn_w = self.pool_attn(lstm_out)       # (B, T, 1)
        attn_w = torch.softmax(attn_w, dim=1)
        pooled = torch.sum(lstm_out * attn_w, dim=1)  # (B, 1024)

        # ── Classification ───────────────────────────────────────── #
        return self.classifier(pooled)          # (B, 1)

    # ---------------------------------------------------------------- #
    #  Fine-tuning helpers                                              #
    # ---------------------------------------------------------------- #
    def freeze_cnn(self):
        for p in self.cnn.parameters():
            p.requires_grad = False

    def unfreeze_cnn(self):
        for p in self.cnn.parameters():
            p.requires_grad = True

    def partial_fine_tune(self):
        """Freeze everything except layer4 (index 7 in nn.Sequential)."""
        self.freeze_cnn()
        for p in self.cnn[7].parameters():     # layer4
            p.requires_grad = True

    def get_param_groups(self, lr_head, lr_layer4, lr_backbone):
        """
        Return parameter groups with differential learning rates.
        Call this AFTER the desired unfreeze method.
        """
        return [
            {'params': list(self.cnn[:7].parameters()),  'lr': lr_backbone},
            {'params': list(self.cnn[7].parameters()),   'lr': lr_layer4},
            {'params': (list(self.temporal_attn.parameters()) +
                        list(self.channel_attn.parameters()) +
                        list(self.lstm.parameters()) +
                        list(self.pool_attn.parameters()) +
                        list(self.classifier.parameters())),
             'lr': lr_head},
        ]