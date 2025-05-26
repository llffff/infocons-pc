
import sys
import torch
import torch.nn as nn

class CurveNet2(nn.Module):
    def __init__(self, model):
        super(CurveNet2, self).__init__()
        
        self.model=model
        self.hookable_stage=[1,2,3,4,5] ## load weight
        self.debug = False

    def forward(self, x):
        self.model.eval()
        logits = self.model(x)
        
        if type(logits) is tuple:
            logits=logits[0]

        return logits
        
    def f(self, xyz):
        
        self = self.model
        l0_points = self.lpfa(xyz, xyz)
        # log_str(xyz.shape)#B,3,1024
        # log_str(l0_points.shape)#B,32,1024

        l1_xyz, l1_points,curves_index1,idx1 = self.cic11(xyz, l0_points)
        l1_xyz, l1_points,_,idx = self.cic12(l1_xyz, l1_points)
        
        # log_str(l1_xyz.shape)#16,3,1024
        # log_str(l1_points.shape)#16,64,1024
        
        l2_xyz, l2_points,curves_index2,idx2 = self.cic21(l1_xyz, l1_points)
        l2_xyz, l2_points,curves_index2,idx2 = self.cic22(l2_xyz, l2_points)

        # log_str(l2_xyz.shape)#16,3,1024
        # log_str(l2_points.shape)#16,128,1024


        l3_xyz, l3_points,curves_index3,idx3 = self.cic31(l2_xyz, l2_points)
        l3_xyz, l3_points,_,idx = self.cic32(l3_xyz, l3_points)
        
        l4_xyz, l4_points,curves_index4,idx4 = self.cic41(l3_xyz, l3_points)
        l4_xyz, l4_points,curves_index4,idx4= self.cic42(l4_xyz, l4_points)

        x = self.conv0(l4_points)
        
        
        points_feature = x
        # aggregate
        x_max = nn.functional.adaptive_max_pool1d(x, 1)
        x_avg = nn.functional.adaptive_avg_pool1d(x, 1)
        
        global_feature = torch.cat((x_max, x_avg), dim=1).squeeze(-1)
        
        return points_feature, global_feature
    
    def g(self, x, point_feature=None):
        self=self.model

        x = nn.functional.relu(self.bn1(self.conv1(x).unsqueeze(-1)), inplace=True).squeeze(-1)
        x = self.dp1(x)
        x = self.conv2(x)

        return x
        
    def f_hook(self, xyz, begin_stage, end_stage):
        
        debug = self.debug
        assert end_stage in [1,2,3,4,5, -1], f'end_stage invalid! {end_stage} not in {[1,2,3,4,5, -1]}'
        
        self.model.cuda()
        self = self.model
        
        ## embedding + block 1
        if begin_stage == 0:
            l0_points = self.lpfa(xyz, xyz)
            l1_xyz, l1_points,curves_index1,idx1 = self.cic11(xyz, l0_points)
            l1_xyz, l1_points,_,idx = self.cic12(l1_xyz, l1_points)
            if debug:
                print('stage1:', l1_xyz.shape, l1_points.shape)
        elif begin_stage == 1:
            l1_xyz, l1_points = xyz

        if end_stage == 1:
            return l1_xyz, l1_points
        
        ## embedding + block1 + block 2
        if begin_stage <= 1: # 0,1
        
            l2_xyz, l2_points,curves_index2,idx2 = self.cic21(l1_xyz, l1_points)
            l2_xyz, l2_points,curves_index2,idx2 = self.cic22(l2_xyz, l2_points)
            if debug:
                print('stage2:', l2_xyz.shape, l2_points.shape)
            
        elif begin_stage == 2:
            l2_xyz, l2_points = xyz

        if end_stage == 2:
            
            return l2_xyz, l2_points
        
        
        ## embedding + block1 + block 2 + block 3
        if begin_stage <= 2:
            l3_xyz, l3_points,curves_index3,idx3 = self.cic31(l2_xyz, l2_points)
            l3_xyz, l3_points,_,idx = self.cic32(l3_xyz, l3_points)
            if debug:
                print('stage3:', l3_xyz.shape, l3_points.shape)
            
        elif begin_stage == 3:
            l3_xyz, l3_points = xyz
        if end_stage == 3:
            
            return l3_xyz, l3_points
        
        if begin_stage <= 3:
            l4_xyz, l4_points,curves_index4,idx4 = self.cic41(l3_xyz, l3_points)
            l4_xyz, l4_points,curves_index4,idx4= self.cic42(l4_xyz, l4_points)
            if debug:
                print('stage4:', l4_xyz.shape, l4_points.shape)
            
        elif begin_stage == 4:
            l4_xyz, l4_points = xyz
        if end_stage == 4:
            return l4_xyz, l4_points
        
        if begin_stage <= 4:
            x = self.conv0(l4_points)
            if debug:
                print('stage5:', l4_xyz.shape, x.shape)
            
        elif begin_stage == 5:
            
            l4_xyz, x = xyz
        if end_stage == 5:
            return l4_xyz, x
        
        points_feature = x
        # aggregate
        x_max = nn.functional.adaptive_max_pool1d(x, 1)
        x_avg = nn.functional.adaptive_avg_pool1d(x, 1)
        
        global_feature = torch.cat((x_max, x_avg), dim=1).squeeze(-1)
        
        return points_feature, global_feature
        