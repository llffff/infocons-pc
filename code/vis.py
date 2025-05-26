import os
from utils import set_seed

set_seed(42)

def get_parser():
    import argparse
    parser = argparse.ArgumentParser(description='Visualize point cloud data with model predictions.')
    parser.add_argument('--model', type=str, required=True, help='Model name (e.g., DGCNN, PointNet, etc.)')
    parser.add_argument('--pretrained_path', type=str, required=True, help='Path to the pretrained model checkpoint')
    parser.add_argument('--dataset', type=str, default='ModelNet40', help='Dataset name (e.g., ModelNet40, ShapeNet, etc.)')
    parser.add_argument('--split', type=str, default='test', help='Dataset split (e.g., train, test)')
    parser.add_argument('--prior_path', type=str, required=True, help='Path to the Gaussian prior checkpoint')
    parser.add_argument('--category', type=str, required=True, help='Class name to visualize')
    parser.add_argument('--behavior', type=str, default='all', choices=['correct', 'incorrect', 'all'], help='Which samples to visualize: correctly predicted, misclassified, or all')
    parser.add_argument('--output_dir', type=str, required=True, help='Directory to save visualization results')
    parser.add_argument('--config', type=str, help='Path to config file')
    args = parser.parse_args()

    import yaml
    with open(args.config, 'r') as f:
        defaults = yaml.safe_load(f)
    args.config = defaults
    print(args)
    return args


def load_data(dataset_name, split,num_points,data_dir, batch_size):
    from dataloader import ModelNet40
    from torch.utils.data import DataLoader
    
    if split == 'train':
        train_loader = DataLoader(ModelNet40(partition='train', num_points=num_points, data_dir=data_dir), num_workers=8,
                                    batch_size=batch_size, shuffle=True, drop_last=True)
        return train_loader
        
    elif split == 'test':
        test_loader = DataLoader(ModelNet40(partition='test', num_points=num_points,data_dir=data_dir), num_workers=8,
                                batch_size=batch_size,     shuffle=True, drop_last=False)
        return test_loader

def load_solver(model2, prior_path, end_stage, alpha, batch_x):
    from core.attention_bottleneck import Solver,get_build_info
    
    feat_dim, reduced_dim = get_build_info(model2, batch_x, end_stage, alpha)
    solver = Solver(model2, end_stage=end_stage, feat_dim=feat_dim, reduced_dim=reduced_dim)
    
    ckp = torch.load(prior_path)['solver']
    print(ckp.keys())
        
    solver.attention_bottleneck.load_state_dict(ckp)
    solver.eval()
    solver.cuda()
    
    return solver

def load_model(model_name, checkpoint_path):
    
    if model_name == 'DGCNN':
        from model.dgcnn_cls import DGCNN
        classifier = DGCNN(k=20, emb_dims=1024, dropout_p=0.5, output_channels=40) # default
    elif model_name == 'curvenet':
        from model.curvenet_cls import CurveNet
        classifier = CurveNet()

    ckp = torch.load(checkpoint_path)
    # print(ckp.keys())
    if 'model_state_dict' in ckp:
        ckp = ckp['model_state_dict']
        
    classifier.load_state_dict({k.replace('module.',''): ckp[k] for k in ckp})
    classifier.eval()
    classifier.cuda()
    return classifier

if __name__ == "__main__":
    
    import torch
    from torch.utils.data import DataLoader
    from data_utils import LABELS
    from tqdm import tqdm
    import numpy  as np
    from vis_utils import plot, plot_hierarchy
        
    args = get_parser()
    assert os.path.exists(args.pretrained_path), f"Pretrained model path does not exist: {args.pretrained_path}"
    assert os.path.exists(args.prior_path), f"Prior model path does not exist: {args.prior_path}"
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)


    print(f"Loaded model: {args.model} from {args.pretrained_path}")
    classifier = load_model(args.model, args.pretrained_path)
    
    print(f"Loading data from {args.dataset} for split {args.split}")
    data_loader = load_data(args.dataset, args.split, num_points=1024, data_dir='../dgcnn.pytorch/data', batch_size=42)
    
    
    if args.model == 'DGCNN':
        from model.dgcnn_exp import DGCNN2
        classifier2 = DGCNN2(classifier)
        
    elif args.model == 'curvenet':
        from model.curvenet_exp import CurveNet2
        classifier2 = CurveNet2(classifier)
    
    print(f"Loading prior from {args.prior_path}")
    solver = load_solver(model2=classifier2, prior_path=args.prior_path, 
                         end_stage=args.config.get('end_stage'), 
                         alpha=args.config.get('alpha'), 
                         batch_x=torch.randn(2, 3, 1024).cuda())
    print("Solver loaded and ready for inference.")
    
    def preprocesser(data):
        x, y = data
        x = x.permute(0, 2, 1)
        return x.cuda(), y.cuda()
    
    xs = []
    ys = []
    preds = []
    scores_list = []
    with torch.no_grad():
        for data in tqdm(data_loader):
            x, y = preprocesser(data)
            indices = (y==LABELS.index(args.category) ).squeeze()
            logits, scores = solver(x)
            
            if args.behavior == 'correct':
                indices = indices & (logits.argmax(dim=-1) == y.squeeze())
            elif args.behavior == 'incorrect':
                indices = indices & (logits.argmax(dim=-1) != y.squeeze())
            elif args.behavior == 'all':
                indices = indices
            
            if indices.sum() == 0:
                continue
            
            xs.append(x[indices].cpu())
            ys.append(y[indices].cpu())
            preds.append(logits[indices].argmax(dim=-1).cpu())
            scores_list.append(scores[indices].cpu())
            
    
    xs = torch.concat(xs, dim=0)
    ys = torch.concat(ys, dim=0).squeeze()
    preds = torch.concat(preds, dim=0)
    scores_list = torch.concat(scores_list, dim=0)
    
    
    titles = [f"Pred:{LABELS[p]}\nGT:{LABELS[y]}" for y, p in zip(ys, preds)]
    plot(pointclouds=xs, scores=scores_list, titles=titles, 
         save_path=f'{args.output_dir}/{args.model}_{args.category}.png',  R=2, C=10, size=5)
    plot_hierarchy(pointclouds=xs, scores=scores_list, titles=titles, bins_title=True, 
                   save_path=f'{args.output_dir}/{args.model}_{args.category}_hierarchy.png',size=4, R=4, C=10,k=4)
    
    
    