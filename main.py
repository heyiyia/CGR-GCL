import argparse
import json
import os
import random
import numpy as np
import torch

from Data_load.loadPT import data_generator
from Models.model import Model
from Trainer.Trainer_tester import (self_supervised_learning, finetuning, test)


def set_seed(seed=0):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    np.random.seed(seed)
    random.seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Training Pipeline")
    parser.add_argument("--experiment_description", default="mPower_experiment", type=str)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument('--training_mode', type=str, default="ft_1p", choices=['ssl', 'ft_1p', 'ft_10p'])
    parser.add_argument('--dataset', type=str, default="mPowerTapping", choices=['mPowerTapping', 'mPowerWalking', 'mPowerWalkingRest', 'mPowerWalkingReturn', 'HAR', 'PADS'])
    parser.add_argument('--scale_factor', type=str, default="1.0", choices=['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9', '1.0'])
    opt = parser.parse_args()

    current_seed = opt.seed
    set_seed(current_seed)
    dataset_root = 'F:\\hty\\Datasets\\accel_pt_double'
    data_path = os.path.join(dataset_root, opt.dataset)
    data_mode = opt.training_mode


    if opt.dataset in ['mPowerTapping', 'mPowerTapping12345']:
        from Config_files.Tappingdata import Configs
    elif opt.dataset in ['mPowerWalking', 'mPowerWalking12345']:
        from Config_files.Walkingdata import Configs
    elif opt.dataset == 'mPowerWalkingRest':
        from Config_files.WalkingdataRest import Configs
    elif opt.dataset == 'mPowerWalkingReturn':
        from Config_files.WalkingdataReturn import Configs
    else:
        raise ValueError(f"Unsupported dataset: {opt.dataset}")
    configs = Configs()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    logs_save_dir = "experiments_logs-woRM"

    exp_dir = os.path.join(logs_save_dir, opt.experiment_description, f"{opt.training_mode}_seed_{current_seed}")
    os.makedirs(exp_dir, exist_ok=True)


    if opt.training_mode == "ssl":
        print(
            f"\nRunning SSL pre-training "
            f"for {opt.dataset} "
        )
        train_loader, _, _ = data_generator(
            data_path=data_path,
            batch_size=configs.batch_size_ssl,
            training_mode='ssl'
        )
        model = Model(
            seq_len=configs.seq_len,
            patch_len=configs.patch_len,
            dim=configs.dim,
            in_dim=configs.in_dim,
            num_class=configs.num_class
        ).to(device)

        self_supervised_learning(
            model=model,
            train_loader=train_loader,
            n_epoch=configs.epoch_ssl,
            lr=configs.lr_ssl,
            device=device,
            dataset_name=opt.dataset
        )

    else:
        print(f"\n>>> Running " f"{opt.training_mode} " f"for {opt.dataset} " f"(Seed {current_seed}) <<<")
        ft_loader, valid_loader, test_loader = data_generator(
            data_path=data_path,
            batch_size=configs.batch_size_ft,
            training_mode=data_mode
        )

        pretrained_model_path = (f'Pretrained_models/' f'Pretrained_{opt.dataset}.pkl')
        model = torch.load(
            pretrained_model_path,
            map_location=device,
            weights_only=False
        )

        finetuning(
            model=model,
            ft_loader=ft_loader,
            valid_loader=valid_loader,
            n_epoch=configs.epoch_ft,
            lr=configs.lr_ft,
            device=device,
            dataset_name=opt.dataset,
            training_mode=opt.training_mode,
            seed=current_seed
        )

        ft_model_path = (
            f'Finetuned_models/'
            f'Finetuned_{opt.dataset}_'
            f'{opt.training_mode}_'
            f'seed{current_seed}.pkl'
        )

        model_ft = torch.load(
            ft_model_path,
            map_location=device,
            weights_only=False
        )

        #######################################################
        # Test
        #######################################################
        auc, acc, f1, sens, prec = test(
            model=model_ft,
            test_loader=test_loader,
            device=device,
            dataset_name=opt.dataset
        )

        #######################################################
        # Save metrics
        #######################################################
        metrics = {
            "AUC": float(auc),
            "Accuracy": float(acc),
            "F1": float(f1),
            "Sensitivity": float(sens),
            "Precision": float(prec)
        }

        metrics_path = os.path.join(exp_dir, "metrics.json")
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=4, ensure_ascii=False)

        print("\nTest Results:")
        for k, v in metrics.items():
            print(f"{k}: {v:.4f}")

        print(
            f"\nMetrics saved to:\n"
            f"{metrics_path}"
        )