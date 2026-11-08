import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class GlobalAveragePooling(nn.Module):

    def __init__(self):
        super(GlobalAveragePooling, self).__init__()

    def forward(self, x):
        x = torch.mean(x, dim=(2, 3))
        return x

class MAL(nn.Module):

    def __init__(self):
        super(MAL, self).__init__()
        self.GAP1 = GlobalAveragePooling()
        self.GAP2 = GlobalAveragePooling()

    def forward(self, x, y):

        p = self.GAP1(x)
        q = self.GAP2(y)
        log_p = F.log_softmax(p, dim=1)
        log_q = F.log_softmax(q, dim=1)
        p = log_p.exp()
        q = log_q.exp()
        log_m = torch.logaddexp(log_p, log_q) - math.log(2.0)
        kl_pm = (p * (log_p - log_m)).sum(dim=1).mean()
        kl_qm = (q * (log_q - log_m)).sum(dim=1).mean()
        js_loss = 0.5 * (kl_pm + kl_qm)
        return js_loss
