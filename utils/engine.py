############################################################
#   File: engine.py                                        #
#   Created: 2019-11-20 15:02:13                           #
#   Author : wvinzh                                        #
#   Email : wvinzh@qq.com                                  #
#   ------------------------------------------             #
#   Description:engine.py                                  #
#   Copyright@2019 wvinzh, HUST                            #
############################################################
import time
from utils import calculate_pooling_center_loss, mask2bbox
from utils import attention_crop, attention_drop, attention_crop_drop
from utils import getDatasetConfig, getConfig, getLogger
from utils import accuracy, get_lr, save_checkpoint, AverageMeter, set_seed
from utils.seg_utils import calculate_mask_metrics

import torch
import torch.nn.functional as F

import matplotlib.pyplot as plt
import os
from torch.utils.tensorboard import SummaryWriter

from metrics_calculator import MetricsCalculator


OUTPUT_ATT_DIR = "attention_maps"
SAVE_ATT = True

device = "cuda" if torch.cuda.is_available() else "cpu"

writer = SummaryWriter("runs/"+time.strftime("%d %b %Y %H:%M:%S", time.localtime()))
global_step = 0

class Engine():
    def __init__(self,):
        pass

    def train(self,state,epoch):
        global global_step

        batch_time = AverageMeter()
        data_time = AverageMeter()
        losses = AverageMeter()
        top1 = AverageMeter()
        top5 = AverageMeter()
        config = state['config']
        print_freq = config.print_freq
        model = state['model']
        criterion = state['criterion']
        optimizer = state['optimizer']
        seg_optimizer = state['optimizer']
        train_loader = state['train_loader']
        model.train()
        end = time.time()
        for i, (img, label) in enumerate(train_loader):
            # measure data loading time
            # data_time.update(time.time() - end)

            # target = label.to(device)
            # input = img.to(device)
            # # compute output
            # attention_maps, raw_features, output1 = model(input)
            # features = raw_features.reshape(raw_features.shape[0], -1)

            # feature_center_loss, center_diff = calculate_pooling_center_loss(
            #     features, state['center'], target, alfa=config.alpha)

            # # update model.centers
            # state['center'][target] += center_diff

            # compute refined loss
            # img_drop = attention_drop(attention_maps,input)
            # img_crop = attention_crop(attention_maps, input)
            # img_crop, img_drop = attention_crop_drop(attention_maps, input)
            # _, _, output2 = model(img_drop)
            # _, _, output3 = model(img_crop)

            # loss1 = criterion(output1, target)
            # loss2 = criterion(output2, target)
            # loss3 = criterion(output3, target)

            # loss = (loss1+loss2+loss3)/3 + feature_center_loss
            # # measure accuracy and record loss
            # prec1, prec5 = accuracy(output1, target, topk=(1, 5))
            # losses.update(loss.item(), input.size(0))
            # top1.update(prec1[0], input.size(0))
            # top5.update(prec5[0], input.size(0))

            # # compute gradient and do SGD step
            # optimizer.zero_grad()
            # loss.backward()
            # optimizer.step()

            if i % 5 == 0:
                seg_train_loss = self.seg_step(model, seg_optimizer, state["seg_train_loader"])
                self.seg_val(model, state["seg_train_loader"])
                self.seg_val(model, state["seg_val_loader"])

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            if i % print_freq == 0:
                print('Epoch: [{0}][{1}/{2}]\t'
                    'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                    'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                    'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                    'Prec@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                    'Prec@5 {top5.val:.3f} ({top5.avg:.3f})\t'
                    'SegTrainLoss {seg_train_loss}'.format(
                        epoch, i, len(train_loader), batch_time=batch_time,
                        data_time=data_time, loss=losses, top1=top1, top5=top5, seg_train_loss=seg_train_loss))
                # print("loss1,loss2,loss3,feature_center_loss", loss1.item(), loss2.item(), loss3.item(),
                #     feature_center_loss.item())
                
                # Log to tensorboard
                writer.add_scalar('Train/Prec@1', top1.avg, global_step=(global_step+1)*i)
                writer.add_scalar('Train/Prec@5', top5.avg, global_step=(global_step+1)*i)
                writer.add_scalar('Train/Loss', losses.avg, global_step=(global_step+1)*i)

        all_metrics, validation_epoch_loss, val_generator_auroc, val_generator_auprc, val_generator_accuracy, val_generator_f1_score = calculate_mask_metrics(state['seg_val_loader'], model, criterion, state['seg_val_dataset'].class_names, device)

        print("Seg validation_epoch_loss=", validation_epoch_loss)
        print("Seg val_generator_auroc=", val_generator_auroc)
        print("Seg val_generator_auprc=", val_generator_auprc)
        print("Seg val_generator_accuracy=", val_generator_accuracy)
        print("Seg val_generator_f1_score=", val_generator_f1_score)
        global_step = epoch

        return top1.avg, losses.avg
    
    def validate(self,state):
        batch_time = AverageMeter()
        losses = AverageMeter()
        top1 = AverageMeter()
        top5 = AverageMeter()
        
        config = state['config']
        print_freq = config.print_freq
        model = state['model']
        val_loader = state['val_loader']
        criterion = state['criterion']
        # switch to evaluate mode
        model.eval()
        with torch.no_grad():
            end = time.time()
            for i, (input, target) in enumerate(val_loader):
                target = target.to(device)
                input = input.to(device)
                # forward
                attention_maps, raw_features, output1 = model(input)
                features = raw_features.reshape(raw_features.shape[0], -1)
                feature_center_loss, _ = calculate_pooling_center_loss(
                    features, state['center'], target, alfa=config.alpha)

                img_crop, img_drop = attention_crop_drop(attention_maps, input)
                # img_drop = attention_drop(attention_maps,input)
                # img_crop = attention_crop(attention_maps,input)
                _, _, output2 = model(img_drop)
                _, _, output3 = model(img_crop)
                loss1 = criterion(output1, target)
                loss2 = criterion(output2, target)
                loss3 = criterion(output3, target)
                # loss = loss1 + feature_center_loss
                loss = (loss1+loss2+loss3)/3+feature_center_loss
                # measure accuracy and record loss
                prec1, prec5 = accuracy(output1, target, topk=(1, 5))
                losses.update(loss.item(), input.size(0))
                top1.update(prec1[0], input.size(0))
                top5.update(prec5[0], input.size(0))

                # measure elapsed time
                batch_time.update(time.time() - end)
                end = time.time()

                if i % print_freq == 0:
                    print('Test: [{0}/{1}]\t'
                        'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                        'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                        'Prec@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                        'Prec@5 {top5.val:.3f} ({top5.avg:.3f})'.format(
                            i, len(val_loader), batch_time=batch_time, loss=losses,
                            top1=top1, top5=top5))

            print(' * Prec@1 {top1.avg:.3f} Prec@5 {top5.avg:.3f}'
                .format(top1=top1, top5=top5))
            writer.add_scalar('Val/Prec@1', top1.avg, global_step=(global_step+1)*i)
            writer.add_scalar('Val/Prec@5', top5.avg, global_step=(global_step+1)*i)
            writer.add_scalar('Val/Loss', losses.avg, global_step=(global_step+1)*i)
            

        return top1.avg, losses.avg

    def test(self,val_loader, model, criterion):
        top1 = AverageMeter()
        top5 = AverageMeter()
        print_freq = 100
        # switch to evaluate mode
        model.eval()
        with torch.no_grad():
            for i, (input, target) in enumerate(val_loader):
                target = target.to(device)
                input = input.to(device)
                # forward
                attention_maps, _, output1 = model(input)
                refined_input = mask2bbox(attention_maps, input)
                _, _, output2 = model(refined_input)
                output = (F.softmax(output1, dim=-1)+F.softmax(output2, dim=-1))/2
                # measure accuracy and record loss
                prec1, prec5 = accuracy(output, target, topk=(1, 5))
                top1.update(prec1[0], input.size(0))
                top5.update(prec5[0], input.size(0))

                if i % print_freq == 0:
                    print('Test: [{0}/{1}]\t'
                        'Prec@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                        'Prec@5 {top5.val:.3f} ({top5.avg:.3f})'.format(
                            i, len(val_loader),
                            top1=top1, top5=top5))
                    
                if SAVE_ATT:
                    batch_size, num_maps, _, _ = attention_maps.shape
                    print("Attention map saved")
                    attention_maps = F.sigmoid(attention_maps)
                    input_image = input[0].permute(1, 2, 0).detach().cpu().numpy()
                    input_image = (input_image - input_image.min()) / (input_image.max() - input_image.min())
                    if not os.path.exists(os.path.join(OUTPUT_ATT_DIR, "reference_images")):
                        os.makedirs(os.path.join(OUTPUT_ATT_DIR, "reference_images"))
                    plt.imsave(os.path.join(OUTPUT_ATT_DIR, "reference_images", f"input_{i}.png"), input_image)

                    output_dir = os.path.join(OUTPUT_ATT_DIR, f"att_maps_{i}")
                    if not os.path.exists(output_dir):
                        os.makedirs(output_dir)
                    # for map_idx in range(num_maps):
                    #     att_map = attention_maps[0, map_idx].detach().cpu().numpy()
                    #     plt.imsave(os.path.join(output_dir, f"att_map_{map_idx}.png"), att_map)
                    combined_att_map = attention_maps[0].sum(dim=0).detach().cpu().numpy()
                    # combined_att_map = (combined_att_map - combined_att_map.min()) / (combined_att_map.max() - combined_att_map.min())
                    plt.imsave(os.path.join(output_dir, "combined_att_map.png"), combined_att_map)


            print(' * Prec@1 {top1.avg:.3f} Prec@5 {top5.avg:.3f}'
                .format(top1=top1, top5=top5))

        return top1.avg, top5.avg
    

    def seg_step(self, model, optimizer, train_dl):
        epoch = 0
        epoch_loss = float("inf")    # In case there are zero epochs we have to return some value
        seg_step_epochs = 50
        criterion = torch.nn.BCELoss()

        model.train()
        for epoch in range(seg_step_epochs):
            epoch_loss = 0.0

            for inputs, targets in train_dl:
                optimizer.zero_grad()
                
                inputs = inputs.to(device)
                targets = targets.to(device)

                att_maps, raw_features, output = model(inputs)
                att_maps = F.sigmoid(att_maps)

                bs, ch, height, width = att_maps.shape
                targets = torch.nn.functional.interpolate(targets, (height, width), mode="bilinear")

                loss = criterion(att_maps, targets)
                
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

        return epoch_loss
    
    @torch.no_grad()
    def seg_val(self, model, val_dl):
        metrics_calculator = MetricsCalculator()

        val_loss = 0.0
        batch_idx = 0
        outputs_list = []
        targets_list = []

        criterion = torch.nn.BCELoss()

        model.eval()
        for batch_idx, (inputs, targets) in enumerate(val_dl):
            inputs = inputs.to(device)
            targets = targets.to(device)

            att_maps, raw_features, output = model(inputs)

            bs, ch, height, width = att_maps.shape
            targets = torch.nn.functional.interpolate(targets, (height, width), mode="bilinear")

            loss = criterion(att_maps, targets)

            val_loss += loss.item()

            outputs_list.extend(att_maps.detach().cpu().tolist())
            targets_list.extend(targets.detach().cpu().tolist())

        accuracy, f1_score, auprc, auroc = metrics_calculator.calculate(outputs_list, targets_list)
            
        print("accuracy:", accuracy, "f1_score:", f1_score, "auprc:", auprc, "auroc:", auroc)

        val_seg_loss = val_loss / len(val_dl)

        seg_val_metrics = {
            "loss": val_seg_loss,
            "accuracy": accuracy,
            "f1_score": f1_score,
            "auprc": auprc,
            "auroc": auroc
        }
        return seg_val_metrics


if __name__ == '__main__':

    engine = Engine()
    engine.train()
