import os
import argparse
from train import train_model
from load_data import get_loader
from utils import logger, set_seed, checkpoints, creat_result_dict, save_result_dict
os.environ['CUDA_VISIBLE_DEVICES'] = '1'

parser = argparse.ArgumentParser()
parser.add_argument('--bit', type=int,
                    default=16,
                    help='16、32、64、128、256'
                    )
parser.add_argument('--valid_epoch', type=int, default=1,
                    help='Number of epochs to valid.')
parser.add_argument('--dataset', type=str,
                    default='MSCOCO',
                    help='Dataset to use, MSCOCO/MSCOCO_NoMean/NUSWIDE/NUSWIDE_NoMean.')
parser.add_argument('--epoch', type=int, default=100,
                    help='Number of epochs to train.')
parser.add_argument('--lr', type=float,
                    default=0.0001,
                    help='Initial network learning rate.')
parser.add_argument('--data_path', type=str, default='/data/liuwenhao/data/mat/',
                    help='Path to the dataset.')
parser.add_argument('--end_lr', type=float, default=5.e-5,)
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--num_tasks', type=int, default=5)
parser.add_argument('--valid', type=bool, default=True, help='Whether to valid after per train.')
parser.add_argument('--feature_dim', type=int, default=512, help='dim of feature.')
parser.add_argument('--seed', type=int, default=88, help='dim of feature.')
parser.add_argument('--alpha_param', type=float, default=0.001, help='alpha parameter for loss function.')
parser.add_argument('--beta_param', type=float, default=1, help='beta parameter for loss function.')
parser.add_argument('--gamma_param', type=float, default=0.1, help='gamma parameter for loss function.')
parser.add_argument('--delta_param', type=float, default=1, help='delta parameter for loss function.')
parser.add_argument('--map_dim', type=int, default=256, help='Dimension of the map.')
parser.add_argument('--num_prompt', type=int, default=7, help='Number of prompts.')

args = parser.parse_args()


def main(args):
    args.dataset_path = os.path.join(args.data_path, args.dataset)
    checkpoints(args)
    log = logger(args)
    set_seed(args.seed)

    result_dict = creat_result_dict(args)
    
    for task_index in range(args.num_tasks):

        input_data_par, dataloader = get_loader(args, task_index=task_index)
        
        train_model(args, log, input_data_par, dataloader, task_index, result_dict)
        print(f'The {task_index+1} task is trained')

    save_result_dict(args, result_dict)

if __name__ == '__main__':
    main(args)