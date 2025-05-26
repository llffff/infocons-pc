
def set_seed(seed=42):
    import random
    import numpy as np
    import torch

    print("Using random seed", seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def str2bool(s):
    return s.lower() in ['t','true','1','y','yes']


def get_running_suite(args):

    if "40" in args.dataset:
        ################## modelnet40 ###############
        dataloader = return_modelnet_data(outer_modify=outer_modify)
        LABELS = dataloader["labels"]
        preprocesser = preprocess_modelnet
        pc_model = get_net_mn(model_type=args.model)
        validate = test
        
    return dataloader, LABELS, preprocesser, validate, pc_model

def get_attention_bottleneck(args):
    dataloader, _LABELS, preprocesser, _validate, pc_model = get_running_suite(args)
    pc_model.eval()
    
    solver = build_attention_bottleneck(pc_model, dataloader, preprocesser, args)
    # print('solver built!')
    
    if hasattr(args, 'NET_CKP_PATH_SOLVER'):
        NET_CKP_PATH_SOLVER =args.NET_CKP_PATH_SOLVER
    else:
        NET_CKP_PATH_SOLVER = "{LOGDIR}/solver+{prior_type}/solver_{dataset}+{model}+layer={end_stage}_alpha={alpha}_beta={beta}_opt={optimizer}_init={init_mode}.pth"
        args.NET_CKP_PATH_SOLVER = NET_CKP_PATH_SOLVER
        
    ckp = NET_CKP_PATH_SOLVER.format(
        LOGDIR="checkpoints",
        prior_type=args.prior_type,
        model=args.model,
        dataset=args.dataset, # modelnet40, scanobjnn15
        end_stage=args.end_stage,
        beta=args.beta,
        alpha=args.alpha, # 4
        optimizer=args.optimizer, # adam
        init_mode=args.init_mode, # kaiming_norm
    ).replace(".pth", f".epo={args.max_epoch}.pth") # 50
    # print(f"ckp: {ckp}")
    if not os.path.exists(ckp):
        ckp = f'/home/mlsnrs/data/lff/lff_nas/code/pc24exp/lvib/{ckp}'
    
    ckp=torch.load(ckp)['solver']
    solver.load_state_dict(ckp)
    solver.eval()
    
    # print("solver loaded")
    return solver
