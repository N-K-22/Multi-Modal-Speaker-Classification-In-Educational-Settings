import torch.nn as nn
import torch

class MultiModalClassifier(nn.Module):
    def __init__(self,text_dim, audio_dim, number_of_speakers,hidden_dim):
        super().__init__()
        self.fusion_dim = audio_dim + text_dim
        self.fusion_layer = nn.Sequential(
            nn.Linear(self.fusion_dim, hidden_dim),
            nn.LayerNorm(hidden_dim), 
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, number_of_speakers)
        )
        
        self.cross_attention = nn.MultiheadAttention(hidden_dim, num_heads=8, batch_first=True)
        self.classifier = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(hidden_dim, number_of_speakers)
            )
    def forward(self, audio_embedding, text_embedding):
        self.fused = torch.cat([audio_embedding,text_embedding],dim=-1)
        logits_output = self.fusion_layer(self.fused)
        return logits_output
