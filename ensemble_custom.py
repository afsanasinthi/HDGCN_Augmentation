import argparse
import pickle
import os
from datetime import datetime

import numpy as np
from tqdm import tqdm

def str2bool(v):
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Unsupported value encountered.')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset',
                        required=True,
                        choices={'ntu/xsub', 'ntu/xview', 'ntu120/xsub', 'ntu120/xset', 'NW-UCLA'},
                        help='the work folder for storing results')
    parser.add_argument('--main-dir',
                        help='main directory containing the results')
    parser.add_argument('--split-num',
                        type=int,
                        required=True,
                        help='split number (1, 2, or 3)')
    parser.add_argument('--CoM-2',
                        type=str2bool,
                        default=True)
    parser.add_argument('--CoM-21',
                        type=str2bool,
                        default=True)
    parser.add_argument('--CoM-1',
                        type=str2bool,
                        default=True)
    
    arg = parser.parse_args()

    dataset = arg.dataset
    
    # Load labels based on split number
    if 'ntu' in arg.dataset:
        npz_file = f'./data/ntu/NTU60_CS_split{arg.split_num}.npz'
        npz_data = np.load(npz_file)
        label = np.where(npz_data['y_test'] > 0)[1]
    else:
        raise NotImplementedError
    
    dir_cnt = 0

    if arg.CoM_1:
        with open(os.path.join(arg.main_dir, 'joint_CoM_1/', 'epoch1_test_score.pkl'), 'rb') as r1:
            r1 = list(pickle.load(r1).items())
        with open(os.path.join(arg.main_dir, 'bone_CoM_1/', 'epoch1_test_score.pkl'), 'rb') as r2:
            r2 = list(pickle.load(r2).items())
        dir_cnt += 2

    if arg.CoM_2:
        with open(os.path.join(arg.main_dir, 'joint_CoM_2/', 'epoch1_test_score.pkl'), 'rb') as r3:
            r3 = list(pickle.load(r3).items())
        with open(os.path.join(arg.main_dir, 'bone_CoM_2/', 'epoch1_test_score.pkl'), 'rb') as r4:
            r4 = list(pickle.load(r4).items())
        dir_cnt += 2
        
    if arg.CoM_21:
        if 'ntu' in arg.dataset:
            with open(os.path.join(arg.main_dir, 'joint_CoM_21/', 'epoch1_test_score.pkl'), 'rb') as r5:
                r5 = list(pickle.load(r5).items())
            with open(os.path.join(arg.main_dir, 'bone_CoM_21/', 'epoch1_test_score.pkl'), 'rb') as r6:
                r6 = list(pickle.load(r6).items())
            dir_cnt += 2

    right_num = total_num = right_num_5 = 0

    norm = lambda x: x / np.linalg.norm(x)

    if dir_cnt == 6:
        for i in tqdm(range(len(label))):
            l = label[i]
            r11 = norm(np.array(r1[i][1]))
            r22 = norm(np.array(r2[i][1]))
            r33 = norm(np.array(r3[i][1]))
            r44 = norm(np.array(r4[i][1]))
            r55 = norm(np.array(r5[i][1]))
            r66 = norm(np.array(r6[i][1]))
            r = r11 + r22 + r33 + r44 + r55 + r66
            rank_5 = r.argsort()[-5:]
            right_num_5 += int(int(l) in rank_5)
            r = np.argmax(r)
            right_num += int(r == int(l))
            total_num += 1
        acc = right_num / total_num
        acc5 = right_num_5 / total_num
        
    elif dir_cnt == 4:
        r = None
        for i in tqdm(range(len(label))):
            l = label[i]
            if arg.CoM_1:
                r11 = np.array(r1[i][1])
                r22 = np.array(r2[i][1])
                r = norm(r11) + norm(r22)
            if arg.CoM_2:
                r33 = np.array(r3[i][1])
                r44 = np.array(r4[i][1])
                r = r + norm(r33) + norm(r44) if r is not None else norm(r33) + norm(r44)
            if arg.CoM_21:
                r55 = np.array(r5[i][1])
                r66 = np.array(r6[i][1])
                r = r + norm(r55) + norm(r66) if r is not None else norm(r55) + norm(r66)

            rank_5 = r.argsort()[-5:]
            right_num_5 += int(int(l) in rank_5)
            r = np.argmax(r)
            right_num += int(r == int(l))
            total_num += 1
        acc = right_num / total_num
        acc5 = right_num_5 / total_num

    elif dir_cnt == 2:
        r = None
        for i in tqdm(range(len(label))):
            l = label[i]
            if arg.CoM_1:
                r11 = np.array(r1[i][1])
                r22 = np.array(r2[i][1])
                r = norm(r11) + norm(r22)       
            if arg.CoM_2:
                r33 = np.array(r3[i][1])
                r44 = np.array(r4[i][1])
                r = r + norm(r33) + norm(r44) if r is not None else norm(r33) + norm(r44)
            if arg.CoM_21:
                r55 = np.array(r5[i][1])
                r66 = np.array(r6[i][1])
                r = r + norm(r55) + norm(r66) if r is not None else norm(r55) + norm(r66)

            rank_5 = r.argsort()[-5:]
            right_num_5 += int(int(l) in rank_5)
            r = np.argmax(r)
            right_num += int(r == int(l))
            total_num += 1
        acc = right_num / total_num
        acc5 = right_num_5 / total_num
    
    # Print results
    print('Top1 Acc: {:.4f}%'.format(acc * 100))
    print('Top5 Acc: {:.4f}%'.format(acc5 * 100))
    
    # Save results to file
    result_file = f'results_split{arg.split_num}.txt'
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    with open(result_file, 'w') as f:
        f.write("="*60 + "\n")
        f.write(f"HD-GCN Ensemble Results - Split {arg.split_num}\n")
        f.write("="*60 + "\n\n")
        f.write(f"Timestamp: {timestamp}\n")
        f.write(f"Dataset: {arg.dataset}\n")
        f.write(f"Split Number: {arg.split_num}\n")
        f.write(f"Data File: NTU60_CS_split{arg.split_num}.npz\n\n")
        
        f.write("Ensemble Configuration:\n")
        f.write(f"  - CoM 1: {'Yes' if arg.CoM_1 else 'No'}\n")
        f.write(f"  - CoM 2: {'Yes' if arg.CoM_2 else 'No'}\n")
        f.write(f"  - CoM 21: {'Yes' if arg.CoM_21 else 'No'}\n")
        f.write(f"  - Total Models: {dir_cnt}\n\n")
        
        f.write("Results:\n")
        f.write(f"  - Total Test Samples: {total_num}\n")
        f.write(f"  - Correct Predictions (Top-1): {right_num}\n")
        f.write(f"  - Correct Predictions (Top-5): {right_num_5}\n\n")
        
        f.write("Accuracy:\n")
        f.write(f"  - Top-1 Accuracy: {acc*100:.4f}%\n")
        f.write(f"  - Top-5 Accuracy: {acc5*100:.4f}%\n")
        f.write("\n" + "="*60 + "\n")
    
    print(f"\nResults saved to: {result_file}")

