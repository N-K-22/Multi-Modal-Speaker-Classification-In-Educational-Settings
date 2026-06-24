import torch.nn as nn
import torch
from transformers import AutoTokenizer, AutoModel, AutoFeatureExtractor



class TransformerMultiModal(nn.Module):
    def __init__(self, audio_encoder, audio_tokenizer, text_encoder, text_tokenizer,
                 audio_dim, text_dim, fusion_dim, num_classes=2):
        super(TransformerMultiModal, self).__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.audio_tokenizer = AutoFeatureExtractor.from_pretrained(audio_tokenizer)
        self.text_tokenizer = AutoTokenizer.from_pretrained(text_tokenizer)
        self.text_encoder = AutoModel.from_pretrained(pretrained_model_name_or_path=text_encoder,config=f"{text_encoder}/config.json")
        self.audio_encoder = AutoModel.from_pretrained(pretrained_model_name_or_path=audio_encoder,config=f"{audio_encoder}/config.json")
        for param in self.audio_encoder.parameters():
            param.requires_grad = False
        for param in self.text_encoder.parameters():
            param.requires_grad = False
        for param in self.audio_encoder.encoder.layers[-2:].parameters():
            param.requires_grad = True
        for param in self.text_encoder.encoder.layer[-2:].parameters():
            param.requires_grad = True
        for i, layer in enumerate(self.audio_encoder.encoder.layers):
            if i < len(self.audio_encoder.encoder.layers) - 2:
                layer.eval()
        for i, layer in enumerate(self.text_encoder.encoder.layer):
            if i < len(self.text_encoder.encoder.layer) - 2:
                layer.eval()
        self.fusion_classifier = nn.Sequential(
            nn.Linear(audio_dim + text_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(fusion_dim, num_classes)
        )

    def forward(self, audio, text, sr):
        with torch.no_grad():
            audio_tokens = self.audio_tokenizer([audio], return_tensors='pt', sampling_rate=sr,padding=False, truncation=True, max_length=sr * 5)
            audio_tokens = {k: v.to(next(self.parameters()).device) for k, v in audio_tokens.items()}
            text_tokens = self.text_tokenizer(text, return_tensors='pt', padding=True, truncation=True)
            text_tokens = {k: v.to(self.device) for k, v in text_tokens.items()}

        audio_encoding = self.audio_encoder(**audio_tokens).last_hidden_state
        text_encoding = self.text_encoder(**text_tokens).last_hidden_state

        audio_encoding = torch.max(audio_encoding, dim=1).values
        text_encoding = text_encoding[:, 0, :]

        intermediate_fusion_output = torch.cat((text_encoding, audio_encoding), dim=1)
        logits = self.fusion_classifier(intermediate_fusion_output)
        return logits