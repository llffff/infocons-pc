
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np
from time import time


class AttentionBottleneck(nn.Module):
    def __init__(self, feat_dim, reduced_dim):
        super(AttentionBottleneck, self).__init__()

        C = feat_dim

        self.WQ = nn.Sequential(
            nn.Conv1d(C, reduced_dim[0], 1),
            nn.BatchNorm1d(reduced_dim[0]),
            nn.ReLU(),
            nn.Conv1d(reduced_dim[0], reduced_dim[-1], 1),
        )
        self.WV = nn.Sequential(
            nn.Conv1d(C, C, 1),
            nn.ELU(),
        )
        self.upscaler = nn.Sequential(
            nn.Conv1d(reduced_dim[-1], reduced_dim[0], 1),
            nn.BatchNorm1d(reduced_dim[0]),
            nn.ReLU(),
            nn.Conv1d(reduced_dim[0], C, 1),
            # nn.Flatten(),
            # nn.Softplus()
            nn.Sigmoid(),
        )
        
    def forward(self, z):
        m, m_c = self.get_mask(z)
        return m
    

    def get_mask(self, z):
        B, C, N = z.shape
        f_q = self.WQ(z) 
        f_k = z  
        att_map = torch.einsum("bcn,bdn->bcd", f_q, f_k)
        att_map = F.softmax(att_map / C, -1)  
        
        f_v = self.WV(z)  
        mask_c = torch.einsum("bcd,bda->bca", att_map, f_v)  # B,C//alpha,N
        
        mask = self.upscaler(mask_c).squeeze(-1)  
        return mask,mask_c


class Solver(nn.Module):
    def __init__(self, model, end_stage, feat_dim, reduced_dim):
        super(Solver, self).__init__()
        self.attention_bottleneck = AttentionBottleneck(feat_dim, reduced_dim)
        self.model = model
        self.end_stage = end_stage
        

    def forward(self, x, y=None, cal_loss=None):
        # preprocesser
        B,C,N=x.shape
        
        end_stage = self.end_stage
        model = self.model
        model.eval()
        
        with torch.no_grad():
            xyz_info, z = model.f_hook(x, 0, end_stage)
            
        mask_score = self.attention_bottleneck(z)
        
        sig_z = z.var(2).unsqueeze(-1).repeat(1, 1, z.shape[2]).sqrt()
        eps = torch.normal(z, sig_z) 
        hat_z = (1 - mask_score) * z + mask_score * eps
        global_feat = model.f_hook(
            (xyz_info, hat_z), end_stage, -1
        )[1]
        logits = model.g(global_feat)
        
        if y is not None and cal_loss is not None:
            loss_dict = cal_loss(z, hat_z, logits, y)
            return logits, loss_dict
        
        
        saliency_score = 1-mask_score 
        # B,C,N'->B,C,N
        saliency_score = propagate(x.cuda(), xyz_info.cuda(), saliency_score.cuda()) if xyz_info.shape[-1] < x.shape[-1] else saliency_score
        saliency_score = saliency_score.mean(dim=1)  
               
        return logits, saliency_score
    
def get_build_info(pc_model, batch_x, end_stage, alpha):
    
    with torch.no_grad():
        fp = pc_model.f_hook(batch_x, 0, end_stage)[-1]
    
    print("Building Attention BottleNeck on itermediate feature map:", fp.shape)
    
    C = feat_dim = fp.shape[1]
    reduced_dim = [C//max(alpha//2, 1), C//alpha]
    _ = AttentionBottleneck(feat_dim=C, reduced_dim=reduced_dim)
    print('Number of params: %.4f M' % (sum([param.nelement() for param in _.parameters()]) / 1e6))
    
    return feat_dim, reduced_dim

