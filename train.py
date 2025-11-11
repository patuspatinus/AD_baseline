import os
import argparse
import random
import numpy as np
import torch
# from fontTools.misc.cython import returns
# from tensorboardX import SummaryWriter
from torch.nn import functional as F
from tqdm import tqdm

from Prompt.promptChooser import PromptChooser
from dataset.medical_few import MedDataset
from CLIP.clip import create_model
from sklearn.metrics import roc_auc_score
from loss import FocalLoss, BinaryDiceLoss, Loss_detection
from utils import augment
import wandb
import random
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import warnings
import json
warnings.filterwarnings("ignore")

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
KEY_FILE = "key.json" # wandb key for login

"""
Positive values: Both Segmentation and Detection tasks, Negative values: Only Detection task
"""
CLASS_INDEX = {'Brain':3, 'Liver':2, 'Retina_RESC':1, 'Retina_OCT2017':-1, 'Chest':-2, 'Histopathology':-3, 'Breast':4, 'Lung':5}


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    parser = argparse.ArgumentParser(description='MadCLIP training')
    parser.add_argument('--exp_name', type=str, help='name it')

    parser.add_argument('--model_name', type=str, default='ViT-L-14-336', help='ViT-B-16-plus-240, ViT-L-14-336')
    parser.add_argument('--pretrain', type=str, default='openai', help='laion400m, openai')


    parser.add_argument('--obj', type=str, default='Liver', help='target dataset, it should be in CLASS_INDEX')
    parser.add_argument('--data_path', type=str, default='./data/')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--save_model',  action="store_true")
    parser.add_argument('--save_path', type=str, default='./ckpt/')
    parser.add_argument('--img_size', type=int, default=240)
    parser.add_argument("--epoch", type=int, default=60, help="epochs")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="learning rate")
    parser.add_argument("--features_list", type=int, nargs="+", default=[6, 12, 18, 24], help="Layers to apply adapter on")
    parser.add_argument('--seed', type=int, default=111)
    parser.add_argument('--shot', type=int, default=16, help="number of samples for training")
    parser.add_argument('--iterate', type=int, default=-1)
    parser.add_argument('--full_shot', action='store_true', help='Use all training images instead of few-shot seeds')



    parser.add_argument('--text_mood', type=str, default='learnable_all', help=" the prompt strategy: fix, learnable_all, learnable_abnormal")
    parser.add_argument('--contrast_mood', type=str, default='yes', help="no, yes")
    # parser.add_argument('--adapter_res_mood', type=float, default=0.0, help="whether to apply residual after adapters, 0.0(for no residual), 0.2,0.4,0.8... or any value < 1")


    parser.add_argument('--dec_type', type=str, default='mean', help="aggregation of adapters outputs: mean, max, both,"
                                                                     " they account for global or localized decisions")
    parser.add_argument('--loss_type', type=str, default='sigmoid', help="Loss type: softmax, sigmoid")

    parser.add_argument('--visionA', type=str, default="MFCFC", help="Type of adapter layers")


    args = parser.parse_args()
    setup_seed(args.seed)
    from CLIP.adapter_shared import CLIP_Inplanted
    ##############################################
    # start a new wandb run to track this script #
    ##############################################
    # Read wandb API key from key.json
    if os.path.exists(KEY_FILE):
        try:
            with open(KEY_FILE, "r") as f:
                key_data = json.load(f)
                wandb.login(key=key_data["api_key"])
                print("Successfully logged in to wandb using key.json")
        except Exception as e:
            print(f"Failed to read wandb API key from {KEY_FILE}: {e}")
    else:
        print(f"No {KEY_FILE} found. Create a file with format: {{\"api_key\": \"YOUR-WANDB-API-KEY\"}}")

    wandb.init(
        # set the wandb project where this run will be logged
        project="MadCLIP",
        name=args.exp_name,
        config=args
    )

    ############################
    # Instantiating CLIP model #
    ############################
    clip_model = create_model(model_name=args.model_name, img_size=args.img_size, device=device,
                             pretrained=args.pretrain, require_pretrained=True)
    clip_model.to(device)
    clip_model.eval()

    # add adapters on CLIP
    model = CLIP_Inplanted(args, clip_model=clip_model).to(device)
    model.eval()

    for name, param in model.named_parameters():
        param.requires_grad = True

    # load test dataset
    kwargs = {'num_workers': 4, 'pin_memory': True} if torch.cuda.is_available() else {}
    test_dataset = MedDataset(args.data_path, args.obj, args.img_size, args.shot, args.iterate, full_shot=args.full_shot)

    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size*2, shuffle=False, **kwargs)

    # few-shot image augmentation
    augment_abnorm_img, augment_abnorm_mask = augment(test_dataset.fewshot_abnorm_img, test_dataset.fewshot_abnorm_mask)
    augment_normal_img, augment_normal_mask = augment(test_dataset.fewshot_norm_img)

    augment_fewshot_img = torch.cat([augment_abnorm_img, augment_normal_img], dim=0)
    augment_fewshot_mask = torch.cat([augment_abnorm_mask, augment_normal_mask], dim=0)

    augment_fewshot_label = torch.cat(
        [torch.Tensor([1] * len(augment_abnorm_img)), torch.Tensor([0] * len(augment_normal_img))], dim=0)

    train_dataset = torch.utils.data.TensorDataset(augment_fewshot_img, augment_fewshot_mask, augment_fewshot_label)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, **kwargs)

    # losses
    loss_focal = FocalLoss()
    loss_dice = BinaryDiceLoss()
    loss_det = Loss_detection(args= args, device=device, loss_type=args.loss_type,dec_type=args.dec_type, lr=args.learning_rate)


    # text maker
    text_chooser = PromptChooser(clip_model, args, device)

    best_result = 0
    print(f"Save path: {args.save_path}")
    print(f"Batch size: {args.batch_size}")
    for epoch in range(args.epoch):
        print('epoch ', epoch, ':')
        loss_list = []
        for (image, gt, label) in train_loader:
            image = image.to(device)
            with (torch.cuda.amp.autocast()):
                text_features = text_chooser() # [768, 2] 2 ensembled prompts => t_n: [:, 0], t_ab :[:,1]
                # det: 4 tensors of [289,1]----- seg: 4 tensors of [1,1,240,240]
                _ , det_model, seg_model = model(image, text_features)
                # det loss
                det_loss = 0
                image_label = label.to(device)
                for layer in range(len(det_model)):
                    det_scores_cur = det_model[layer] # [batch, 289, 2]
                    det_loss += loss_det(det_scores_cur, image_label)

                if CLASS_INDEX[args.obj] > 0:
                    # pixel level
                    seg_loss = 0
                    mask = gt.squeeze(0).to(device)
                    mask[mask > 0.5], mask[mask <= 0.5] = 1, 0
                    for layer in range(len(seg_model)):
                        seg_scores_cur = seg_model[layer] # [batch size, 2,240,240]
                        seg_scores_cur = loss_det.sync_AS(seg_scores_cur)
                        seg_loss += loss_focal(seg_scores_cur, mask)
                        seg_loss += loss_dice(seg_scores_cur[:, 1, :, :].unsqueeze(1), mask)
                    loss = seg_loss + det_loss
                    loss.requires_grad_(True)
                    model.all_adapters_optimizer.zero_grad()
                    text_chooser.text_optimizer.zero_grad()
                    loss_det.optimizer.zero_grad()


                    loss.backward()


                    model.all_adapters_optimizer.step()
                    text_chooser.text_optimizer.step()
                    loss_det.optimizer.step()
                else:
                    loss = det_loss
                    loss.requires_grad_(True)
                    model.all_adapters_optimizer.zero_grad()
                    text_chooser.text_optimizer.zero_grad()
                    loss_det.optimizer.zero_grad()

                    loss.backward()


                    model.all_adapters_optimizer.step()
                    text_chooser.text_optimizer.step()
                    loss_det.optimizer.step()

                loss_list.append(loss.item())

        print("Loss: ",np.mean(loss_list))
        if epoch > -1:
            result, auc, pauc, sim_text, dice, acc = test(args, model, test_loader, text_chooser, loss_det)

            wandb.log({
                'epoch': epoch,
                'loss': np.mean(loss_list),
                'AUC': auc,
                'pAUC': pauc,
                'AUC+pAUC': result,
                'Dice': dice if dice is not None else 0,
                'Accuracy': acc,
                'sim_texts': sim_text.item()
            })

            # Đường dẫn file log riêng cho từng dataset
            log_file = os.path.join(args.save_path, f"results_best_{args.obj}.txt")

            # ----- Kiểm tra và lưu best theo AUC+pAUC -----
            if result > best_result:
                best_result = result
                print("\n🌟 New best AUC+pAUC result!\n")

                wandb.log({
                    'epoch_best_aucpauc': epoch,
                    'AUC+pAUC_best': result,
                    'AUC_best': auc,
                    'pAUC_best': pauc,
                    'Dice': dice if dice is not None else 0,
                    'Accuracy': acc
                })

                if args.save_model:
                    ckp_path = os.path.join(args.save_path, f'{args.obj}_best_aucpauc_fs.pth')
                    save_dict = {
                        'normal_det_adapters': model.normal_det_adapters.state_dict(),
                        'abnormal_det_adapters': model.abnormal_det_adapters.state_dict(),
                    }
                    save_dict = text_chooser.save_prompt(save_dict)
                    torch.save(save_dict, ckp_path)

                # Ghi kết quả vào file .txt
                from datetime import datetime
                dice_val = dice if dice is not None else 0.0
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                # with open(log_file, "a") as f:
                #     f.write(f"[{timestamp}] [AUC+pAUC BEST] Epoch {epoch} | Obj: {args.obj} | "
                #             f"AUC={auc:.4f}, pAUC={pauc:.4f}, Dice={dice_val:.4f}, Acc={acc:.4f}\n")

            # ----- Kiểm tra và lưu best theo Dice -----
            # if dice is not None:
            #     if 'best_dice' not in locals():
            #         best_dice = 0.0

            #     if dice > best_dice:
            #         best_dice = dice
            #         print("\n💎 New best Dice result!\n")

            #         wandb.log({
            #             'epoch_best_dice': epoch,
            #             'Dice_best': dice,
            #             'AUC_at_best_dice': auc,
            #             'pAUC_at_best_dice': pauc,
            #             'Accuracy_at_best_dice': acc
            #         })

            #         if args.save_model:
            #             ckp_path_dice = os.path.join(args.save_path, f'{args.obj}_best_dice.pth')
            #             save_dict = {
            #                 'normal_det_adapters': model.normal_det_adapters.state_dict(),
            #                 'abnormal_det_adapters': model.abnormal_det_adapters.state_dict(),
            #             }
            #             save_dict = text_chooser.save_prompt(save_dict)
            #             torch.save(save_dict, ckp_path_dice)

            #         # Ghi kết quả vào file .txt
            #         from datetime import datetime
            #         dice_val = dice if dice is not None else 0.0
            #         timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    # with open(log_file, "a") as f:
                    #     f.write(f"[{timestamp}] [DICE BEST] Epoch {epoch} | Obj: {args.obj} | "
                    #             f"Dice={dice_val:.4f}, AUC={auc:.4f}, pAUC={pauc:.4f}, Acc={acc:.4f}\n")



from sklearn.metrics import accuracy_score

def test(args, model, test_loader, text_chooser, loss_det):
    image_list = []
    gt_list = []
    gt_mask_list = []
    det_final = []
    seg_final = []

    with torch.no_grad():
        text_features = text_chooser()  # [768,2]
        sim_text = F.cosine_similarity(text_features[:, 0], text_features[:, 1], dim=0)

    for (image, y, mask) in tqdm(test_loader):
        image = image.to(device)
        mask[mask > 0.5], mask[mask <= 0.5] = 1, 0

        with torch.no_grad(), torch.cuda.amp.autocast():
            _, det_model, seg_model = model(image, text_features)

            # -------------------- SEGMENTATION HEAD --------------------
            if CLASS_INDEX[args.obj] > 0:
                anomaly_maps = []
                for layer in range(len(seg_model)):
                    seg_scores_cur = seg_model[layer]  # [B, 2, H, W]
                    seg_scores_cur = loss_det.sync_AS(seg_scores_cur)
                    anomaly_map = 0.5 * (1 - seg_scores_cur[:, 0, :, :]) + 0.5 * seg_scores_cur[:, 1, :, :]
                    anomaly_maps.append(anomaly_map.cpu().numpy())
                score_map = np.sum(np.stack(anomaly_maps), axis=0)
                seg_final.extend(score_map)

            # -------------------- DETECTION HEAD -----------------------
            anomaly_scores_all = 0
            for layer in range(len(det_model)):
                det_scores_cur = det_model[layer]
                anomaly_scores_all += loss_det.validation(det_scores_cur)
            det_final.extend(anomaly_scores_all.cpu().numpy())

            gt_mask_list.extend(mask.squeeze(1).cpu().detach().numpy())
            gt_list.extend(y.cpu().detach().numpy())
            image_list.extend(image.cpu().detach().numpy())

    gt_list = np.array(gt_list)
    gt_mask_list = np.asarray(gt_mask_list)
    gt_mask_list = (gt_mask_list > 0).astype(np.int_)

    # ================================================================
    # SEGMENTATION + IMAGE-LEVEL METRICS
    # ================================================================
    if CLASS_INDEX[args.obj] > 0:
        # ---- Normalize segmentation scores ----
        seg_scores = np.array(seg_final)
        seg_scores = (seg_scores - seg_scores.min()) / (1e-4 + seg_scores.max() - seg_scores.min())

        # ---- Sanity check ----
        print(f"[DEBUG] seg_scores range: {seg_scores.min():.4f} → {seg_scores.max():.4f}")

        # ---- Dice over multiple thresholds ----
        dice_results = {}
        print("\nDice by threshold:")
        for th in np.arange(0.1, 1.0, 0.1):
            seg_pred = (seg_scores > th).astype(np.int_)
            dice_score = 2 * np.sum(seg_pred * gt_mask_list) / (np.sum(seg_pred) + np.sum(gt_mask_list) + 1e-6)
            dice_results[round(th, 1)] = dice_score
            print(f"  Threshold {th:.1f}: Dice = {dice_score:.4f}")

        # ---- Pixel-level AUC ----
        seg_roc_auc = roc_auc_score(gt_mask_list.flatten(), seg_scores.flatten())
        print(f'\n{args.obj} pAUC : {round(seg_roc_auc, 4)}')

        # ---- Image-level AUC & Accuracy ----
        segment_scores_flatten = seg_scores.reshape(seg_scores.shape[0], -1)
        img_scores = np.max(segment_scores_flatten, axis=1)

        # Normalize image-level scores
        img_scores = (img_scores - img_scores.min()) / (1e-4 + img_scores.max() - img_scores.min())
        print(f"[DEBUG] img_scores range: {img_scores.min():.4f} → {img_scores.max():.4f}")

        roc_auc_im = roc_auc_score(gt_list, img_scores)

        print("\nAccuracy by threshold:")
        acc_results = {}
        for th in np.arange(0.1, 1.0, 0.1):
            pred_labels = (img_scores > th).astype(np.int_)
            acc = accuracy_score(gt_list, pred_labels)
            acc_results[round(th, 1)] = acc
            print(f"  Threshold {th:.1f}: Accuracy = {acc:.4f}")

        print(f'\n{args.obj} AUC : {round(roc_auc_im, 4)}')

        return seg_roc_auc + roc_auc_im, roc_auc_im, seg_roc_auc, sim_text, dice_results, acc_results


if __name__ == '__main__':
    main()


