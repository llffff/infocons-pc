import matplotlib.pyplot as plt
import numpy as np
from copy import deepcopy
import torch
from sklearn.cluster import KMeans

def display_critical(points, score, critical_num=200, moveout=100):
    delta=1e-8
    N=score.shape[-1]
    critical_num =min([critical_num, N])
    topk_v, topk_idx = score.topk(k=critical_num)
    points=deepcopy(points) 
    
    if N == points.shape[-1]: # C,N
        points[0,:] += torch.tensor([0 if _ > min(topk_v)-delta else moveout for _ in score] )
    else:
        points[:,0] += torch.tensor([0 if _ > min(topk_v)-delta else moveout for _ in score] )
        
    return points

def plot(pointclouds, scores, titles, save_path=None,  R=4, C=8, size=5, critical_num=200):
    
    fig = plt.figure(figsize=(size*C,size*R))
    
    color_bar = True
    white_bkg=True
    
    for pic_idx, (data, score) in enumerate(zip(pointclouds, scores)):
        if pic_idx >= R*C:
            break
        ax = plt.subplot(R,C,pic_idx+1,projection='3d')
                    
        if white_bkg:
            ax.axis('off')
            ax.set_facecolor('#ffffff00')
        
        data = display_critical(data, score, critical_num=critical_num)
        display_and_save(data.cpu().detach(), score.cpu().detach(), shrink=0.3,
                     color_bar=color_bar,
                     cmap='bwr', 
                     title=titles[pic_idx],
                     scale=False,ax=ax)       
        
        
    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0.1)
        print(f"Saved figure to {save_path}")
        

def plot_hierarchy(pointclouds, scores, titles, bins_title=True, save_path=None, size=5, R=4, C=10, k=4):
    fig = plt.figure(figsize=(size*C,size*R))
    pic_idx = 1
    
    for sample_idx, (data, score) in enumerate(zip(pointclouds, scores)):
        if pic_idx >= R*C:
            break
        
        # each level on a column
        kmeans = KMeans(n_clusters=k, random_state=0)
        score=score.unsqueeze(-1) # N,1
        data = data.transpose(0,1) # N,3
        kmeans.fit(score) 
        
        cluster_indices = kmeans.labels_

        bins_pts=[] # k bins
        bins_scores=[] # k bins

        for i in range(k):
            cluster_i_indices = np.where(cluster_indices == i)[0]
            bins_pts.append(data[cluster_i_indices])
            bins_scores.append(score[cluster_i_indices])

        ### sort bins by score 
        bin_indices = np.argsort([-1 * _.max()  for _ in bins_scores])
        ### display the i-th bin at (row,i)
        for i,bin_idx in enumerate( bin_indices):
        
            if i == 0:
                ax = plt.subplot(R,C,pic_idx,projection='3d')
                # white_bkg=True
                ax.axis('off')
                ax.set_facecolor('#ffffff00')
                display_and_save(data.transpose(0,1), 
                                 score.squeeze(), dis=False, 
                                color_bar=False, ax=ax,
                                shrink=0.3,s=20,scale=False, 
                                title=titles[sample_idx],
                                cmap='bwr')
                pic_idx += 1
                
                max_axis = 1 
                ax.set_zlim(-1*max_axis,max_axis)
                plt.xlim(-1*max_axis,max_axis)
                plt.ylim(-1*max_axis,max_axis)
                

            ax = plt.subplot(R,C,pic_idx,projection='3d')
            # white_bkg=True
            ax.axis('off')
            ax.set_facecolor('#ffffff00')
            
            clsuter_i = bins_pts[bin_idx] 
            clsuter_i_score = bins_scores[bin_idx]
            
            offset=2.25 
            scale=1.5
            pidx = 1
            corrd=deepcopy(data.transpose(0,1)) # 3,N
            corrd[0,:] += (scale*(pidx-1)-offset)
            corrd[2,:] += (scale*(pidx-1)-offset)
            corrd[1,:] -= (scale*(pidx-1)-offset)*0.25
            
            all_coord = torch.concat([corrd, clsuter_i.transpose(0,1)], -1) # 3,N+#bin
            all_scores = torch.concat([score, clsuter_i_score],0).squeeze() # N+#bin
            
            if bins_title:
                plt.title(f'bin{i+1}: {len(clsuter_i_score)} pts')
            display_and_save(all_coord, all_scores, dis=False, 
                            color_bar=False, ax=ax,
                            shrink=0.3,s=20,scale=False, 
                            cmap='bwr')
            pic_idx += 1
            
            max_axis = 1 
            ax.set_zlim(-1*max_axis,max_axis)
            plt.xlim(-1*max_axis,max_axis)
            plt.ylim(-1*max_axis,max_axis)

    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0.1)
        print(f"Saved figure to {save_path}")
    
def display_and_save(data, score, 
                     dis=False, 
                     save_path=None, 
                     color_bar=False, 
                     scale=True, 
                     title=None, ax=None, 
                     s=20,cmap="seismic",
                     fraction=0.15, shrink=1.0, edgecolors=None):
    """_summary_

    Args:
        data (_type_): _description_
        score (_type_): _description_
        dis (bool, optional): _description_. Defaults to False.
        save_path (_type_, optional): _description_. Defaults to None.
        color_bar (bool, optional): _description_. Defaults to False.

    Returns:
        _type_: _description_
    """
    import matplotlib.pyplot as plt
    if cmap is None:
        cmap="seismic"
    visualize([data], score, color_bar=color_bar, scale=scale, ax=ax, s=s, cmap=cmap,
              fraction=fraction, shrink=shrink,edgecolors=edgecolors)
    if title is not None:
        plt.title(title)
    if save_path is not None:
        plt.savefig(save_path)
    if dis:
        plt.show()
    elif ax is not None:
        pass
    else:
        plt.close()
    
    
    
COLORS = ['k', 'r', 'b', 'y', 'g', 'c', 'm', 'w']
def visualize(sets, sphere_map, color_bar=True, ax=None, scale=True, s=3,cmap="seismic",fraction=0.15, shrink=1.0, edgecolors=None):  # a list of ndarrays whose shape is (3, N)
    if ax==None:
        fig = plt.figure(figsize=(5, 5))
        ax = fig.add_subplot(projection='3d')
        
    # print(sets.shape)
    # print(len(sets))
    
    if scale:
        sphere_map=(sphere_map-sphere_map.min())/(sphere_map.max()-sphere_map.min())
    for i in range(len(sets)):
        set_ = sets[i]
        sc=ax.scatter(set_[2], set_[0], set_[1], c=sphere_map, s=s,cmap=cmap,edgecolors=edgecolors)
        
    # plt.show()  
    
    ax.grid(False)
    # fig.colorbar(ax)
    
    if color_bar:
        plt.colorbar(sc,orientation='vertical',fraction=fraction, shrink=shrink)
    plt.xlim(-1,1)
    plt.ylim(-1,1)
    ax.set_zlim(-1,1)
    
    ax.set_xticks(np.arange(-1, 1, 1))
    ax.set_yticks(np.arange(-1, 1, 1))
    ax.set_zticks(np.arange(-1, 1, 1))
    
    