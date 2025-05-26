import os
from utils import set_seed

set_seed(42)

def get_parser():
    import argparse
    parser = argparse.ArgumentParser(description='Visualize point cloud data with model predictions.')
    parser.add_argument('--model', type=str, default='DGCNN', help='Model name (e.g., DGCNN, PointNet, etc.)')
    parser.add_argument('--pretrained_path', type=str, default='checkpoints/dgcnn_best_model.pth', help='Path to the pretrained model checkpoint')
    parser.add_argument('--dataset', type=str, default='ModelNet40', help='Dataset name (e.g., ModelNet40, ShapeNet, etc.)')
    parser.add_argument('--split', type=str, default='test', help='Dataset split (e.g., train, test)')
    args = parser.parse_args()

    print(args)
    return args

def load_model(model_name, checkpoint_path):
    
    if model_name == 'DGCNN':
        from model.dgcnn_cls import DGCNN
        classifier = DGCNN(k=20, emb_dims=1024, dropout_p=0.5, output_channels=40) # default

    ckp = torch.load(checkpoint_path)
    # print(ckp.keys())
    if 'model_state_dict' in ckp:
        ckp = ckp['model_state_dict']
        
    classifier.load_state_dict({k.replace('module.',''): ckp[k] for k in ckp})
    classifier.eval()
    classifier.cuda()
    return classifier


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

if __name__ == "__main__":

    args = get_parser()
    assert os.path.exists(args.pretrained_path), f"Pretrained model path does not exist: {args.pretrained_path}"

    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    import numpy  as np

    print(f"Loaded model: {args.model} from {args.pretrained_path}")
    classifier = load_model(args.model, args.pretrained_path)
    
    print(f"Loading data from {args.dataset} for split {args.split}")
    data_loader = load_data(args.dataset, args.split, num_points=1024, data_dir='../dgcnn.pytorch/data', batch_size=42)
    

    def preprocesser(data):
        x, y = data
        x = x.permute(0, 2, 1)
        return x.cuda(), y.cuda()
    
    preds=[]
    ys = []
    
    with torch.no_grad():
        
        for data in tqdm(data_loader):
            x,y  =  preprocesser(data)
            logits = classifier(x)
            pred = logits.argmax(dim=-1)
            
            preds.append(pred.cpu())
            ys.append(y.squeeze().cpu())
        
    preds = torch.concat(preds, dim=0)
    ys = torch.concat(ys, dim=0)
    acc = (preds == ys).float().mean().item()
    print('Overall Acc: {:.2f}%'.format(acc * 100))
    
    torch.cuda.empty_cache()
    