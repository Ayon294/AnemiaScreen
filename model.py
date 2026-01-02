import torch
import torch.nn as nn
import torchvision.models as models

class AnemiaScreen(nn.Module):
    def __init__(self, text_model, cbc_dim=9, emb_dim=512, dropout=0.2):
        super().__init__()

        # ResNet50 image encoder
        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.cnn_backbone = nn.Sequential(*list(resnet.children())[:-1])  # remove fc
        self.img_proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2048, emb_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Text encoder (BERT)
        self.text_model = text_model
        text_hidden = text_model.config.hidden_size
        self.txt_proj = nn.Sequential(
            nn.Linear(text_hidden, emb_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # CBC encoder
        self.cbc_mlp = nn.Sequential(
            nn.Linear(cbc_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, emb_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Clinical embedding = text + cbc
        self.clin_proj = nn.Sequential(
            nn.Linear(emb_dim * 2, emb_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Attention fusion (scalar alpha)
        self.alpha_fc = nn.Linear(emb_dim * 2, 1)

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(emb_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 2)
        )

    def forward(self, image, input_ids, attention_mask, cbc):
        f_img = self.cnn_backbone(image)     # [B, 2048, 1, 1]
        f_img = self.img_proj(f_img)         # [B, emb_dim]

        txt_out = self.text_model(input_ids=input_ids, attention_mask=attention_mask)
        cls = txt_out.last_hidden_state[:, 0, :]   # [B, hidden]
        f_txt = self.txt_proj(cls)                 # [B, emb_dim]

        f_cbc = self.cbc_mlp(cbc)                  # [B, emb_dim]
        f_clin = self.clin_proj(torch.cat([f_txt, f_cbc], dim=1))

        alpha = torch.sigmoid(self.alpha_fc(torch.cat([f_img, f_clin], dim=1)))  # [B,1]
        f_fused = alpha * f_img + (1 - alpha) * f_clin

        logits = self.classifier(f_fused)
        return logits, alpha
