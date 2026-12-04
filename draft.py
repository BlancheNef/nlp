import torch
import torch.nn as nn
import torch.nn.functional as F

class CBOW(nn.Module):
    def __init__(self, vocab_size, hidden_size):
        super().__init__()

        self.in_embed = nn.Embedding(vocab_size, hidden_size)
        self.out_embed = nn.Embedding(vocab_size, hidden_size)

        nn.init.normal_(self.in_embed.weight, std=0.01)
        nn.init.normal_(self.out_embed.weight, std=0.01)

    def forward(self, contexts, target, negative):
        # contexts: (B, 2W)
        # target:   (B,)
        # negative: (B, K)

        # 1. 上下文词向量取平均
        h = self.in_embed(contexts).mean(dim=1)

        # 2. 正样本得分
        target_vec = self.out_embed(target)
        pos_score = (h * target_vec).sum(dim=1)

        # 3. 负样本得分
        neg_vec = self.out_embed(negative)
        neg_score = (h.unsqueeze(1) * neg_vec).sum(dim=2)

        # 4. Negative Sampling Loss
        pos_loss = F.softplus(-pos_score).mean()
        neg_loss = F.softplus(neg_score).sum(dim=1).mean()

        return pos_loss + neg_loss