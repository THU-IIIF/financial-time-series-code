# 第6章正文代码清单
class SimpleTransformer(nn.Module):
    def __init__(self, d, d_model=16, nhead=2, num_layers=1, dim_ff=32):
        super().__init__()
        self.input_proj = nn.Linear(d, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, 200, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_ff, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.fc = nn.Linear(d_model, 1)
    def forward(self, x):
        h = self.input_proj(x) + self.pos_embed[:, :x.shape[1], :]
        return self.fc(self.encoder(h)[:, -1, :]).squeeze(-1)
