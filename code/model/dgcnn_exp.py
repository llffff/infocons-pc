from copy import deepcopy
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from tqdm import tqdm
from model.dgcnn_cls import get_graph_feature

class DGCNN2(nn.Module):
    def __init__(self, model, ):
        super(DGCNN2, self).__init__()
        self.model = model
        
        self.hookable_stage = [1, 2, 3, 4, 5] 
        

    def f(self, x):
        batch_size = x.size(0)
        self=self.model

        x = get_graph_feature(x, k=self.k)
        x = self.conv1(x)
        x1 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x1, k=self.k)
        x = self.conv2(x)
        x2 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x2, k=self.k)
        x = self.conv3(x)
        x3 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x3, k=self.k)
        x = self.conv4(x)
        x4 = x.max(dim=-1, keepdim=False)[0]

        x = torch.cat((x1, x2, x3, x4), dim=1)

        x = self.conv5(x)

        x1 = F.adaptive_max_pool1d(x, 1).view(batch_size, -1)
        x2 = F.adaptive_avg_pool1d(x, 1).view(batch_size, -1)
     
        global_feature = torch.cat((x1, x2), 1) # BCN,BCN->B2CN
        return x, global_feature

    def f_hook(self, x, begin_stage, end_stage=-1):
        self=self.model
        if type(x) is not tuple:
            ori_x=x
            batch_size = x.size(0)
        else:
            batch_size = x[-1].size(0)
            ori_x=x[0]
            
            
        if begin_stage == 0:
            x = get_graph_feature(x, k=self.k)
            x = self.conv1(x)
            x1 = x.max(dim=-1, keepdim=False)[0]
            self.x1=x1
            
        elif begin_stage ==1:
            ori_x,x1=x
            
        
        if end_stage == 1:
            return ori_x,x1

        if begin_stage <= 1:
            x = get_graph_feature(x1, k=self.k)
            x = self.conv2(x)
            x2 = x.max(dim=-1, keepdim=False)[0]
            self.x2 = x2
            
        elif begin_stage ==2:
            x1=self.x1
            ori_x,x2=x
            
        if end_stage == 2:
            return ori_x,x2
        
        if begin_stage <= 2:
            x = get_graph_feature(x2, k=self.k)
            x = self.conv3(x)
            x3 = x.max(dim=-1, keepdim=False)[0]
            self.x3=x3
        elif begin_stage ==3:
            ori_x,x3=x
            x1=self.x1
            x2=self.x2
        
        if end_stage == 3:
            return ori_x,x3

        if begin_stage <= 3:
            x = get_graph_feature(x3, k=self.k)
            x = self.conv4(x)
            x4 = x.max(dim=-1, keepdim=False)[0]
        elif begin_stage ==4:
            x1=self.x1
            x2=self.x2
            x3=self.x3
            ori_x,x4=x
        
        if end_stage == 4:
            return  ori_x,x4

        if begin_stage <= 4:
            x = torch.cat((x1, x2, x3, x4), dim=1)
            x = self.conv5(x)
        elif begin_stage ==5:
            ori_x,x=x
            
        if end_stage == 5:
            return ori_x,x # [1024,1024]

        x1 = F.adaptive_max_pool1d(x, 1).view(batch_size, -1)
        x2 = F.adaptive_avg_pool1d(x, 1).view(batch_size, -1)
     
        global_feature = torch.cat((x1, x2), 1) # BCN,BCN->B2CN
        point_feature = x
        return point_feature, global_feature

    def g(self, x):
        self=self.model

        x = F.leaky_relu(self.bn6(self.linear1(x)), negative_slope=0.2)
        x = self.dp1(x)
        x = F.leaky_relu(self.bn7(self.linear2(x)), negative_slope=0.2)
        x = self.dp2(x)
        x = self.linear3(x)
        
        ### Append an activation function for standardization 
        x=nn.functional.log_softmax(x,dim=-1)
        return x
        
    def forward(self, x):

        # x1 = F.adaptive_max_pool1d(x, 1).view(batch_size, -1)
        x, global_feature = self.f(x)
        logits=self.g(global_feature)
        
        return logits
    
    # def tester(self, dataloader):
    #     self.eval()
    #     with torch.no_grad():
            
    #         all_y = []
    #         all_pred=[]
    #         for batch in tqdm(dataloader['test']):
    #             x,y=preprocess_modelnet(batch)
    #             all_y.append(y)
    #             x=x.cuda()
    #             # y=y.cuda()
    #             logits=self(x)
    #             label=logits.argmax(-1)
    #             all_pred.append(label.detach().cpu())
    #             del label, logits,x
                
    #         all_y=torch.concat(all_y,0)
    #         all_pred=torch.concat(all_pred,0)
            
    #         print('testacc',(all_y == all_pred).float().mean())            
    #     return all_y,all_pred
