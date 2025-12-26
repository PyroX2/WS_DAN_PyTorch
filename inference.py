from model.inception_bap import inception_v3_bap
from model.resnet import resnet50
import torch
from utils import set_seed
from torchvision import transforms
from argparse import ArgumentParser
from inference.dataset import DRSegmentationDataset
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import os
import cv2
import numpy as np


device = "cuda" if torch.cuda.is_available() else "cpu"


def get_config():
    parser = ArgumentParser()

    parser.add_argument('--model-name', default='inception', type=str,
                        help='model name')
    parser.add_argument('--image-size', default=512, type=int,
                        help='image size')
    parser.add_argument('--input-size', default=512, type=int,
                        help='input size')
    parser.add_argument('--parts', default=32, type=int,
                        metavar='N', help='number of parts (default: 32)')
    parser.add_argument('--num-classes', default=5, type=int,
                        help='Number of classes in dataset')
    parser.add_argument('--workers', type=int, default=4, help="Number of workers")
    parser.add_argument('--checkpoint-path', default='checkpoint', type=str, metavar='checkpoint_path',
                        help='path to save checkpoint (default: checkpoint)')
    parser.add_argument('--output-dir', default='attention_maps_test', type=str, help="Output dir where attention maps are saved")
    parser.add_argument('--output-size', default=640, type=int, help="Size of output images")
    parser.add_argument('--dataset-path', required=True, type=str, help="Path to dataset")
    parser.add_argument('--att-threshold', default=0.0, type=float, help='Threshold value used for filtering attention map. Value of 0.0 means no filtering')
    return parser.parse_args()


def test():
    config = get_config()
    transform_test = transforms.Compose([
        transforms.Resize((config.image_size, config.image_size)),
        transforms.CenterCrop(config.input_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_dataset = DRSegmentationDataset(config.dataset_path, include_optic_disc=False, transform=transform_test)
    val_loader = DataLoader(
        val_dataset, batch_size=1, shuffle=False, num_workers=config.workers, pin_memory=True)
    
    if config.model_name == 'inception':
        model = inception_v3_bap(pretrained=True, aux_logits=False, num_parts=config.parts)
    elif config.model_name == 'resnet50':
        model = resnet50(pretrained=True,use_bap=True)
    
    in_features = model.fc_new.in_features
    new_linear = torch.nn.Linear(
        in_features=in_features, out_features=config.num_classes)
    model.fc_new = new_linear

    model.load_state_dict({k.removeprefix("module."): v for k, v in torch.load(config.checkpoint_path, map_location=device)['state_dict'].items()})
    model.to(device)

    if not os.path.exists(config.output_dir):
        os.makedirs(config.output_dir)

    for i, (input, target, mask_name) in enumerate(val_loader):
        print(i)
        target = target.to(device)
        print(target.shape)
        input = input.to(device)
        attention_maps, raw_features, output = model(input)
        combined_att_map = attention_maps[0].sum(dim=0).detach().cpu().numpy()
        temp = np.ones(combined_att_map.shape, dtype=combined_att_map.dtype)*combined_att_map.min()
        temp[1:-1, 1:-1] = combined_att_map[1:-1, 1:-1]
        combined_att_map = temp

        combined_att_map = (combined_att_map - combined_att_map.min()) / (combined_att_map.max() - combined_att_map.min())
        combined_att_map = (combined_att_map > config.att_threshold).astype(np.float32)
        combined_att_map = cv2.morphologyEx(combined_att_map, cv2.MORPH_OPEN, (3, 3))
        combined_att_map = cv2.resize(combined_att_map, (config.output_size, config.output_size))
        combined_att_map = (combined_att_map > config.att_threshold).astype(np.float32)
        
        plt.imsave(os.path.join(config.output_dir, mask_name[0]), combined_att_map)

        combined_att_map = (cv2.cvtColor(combined_att_map, cv2.COLOR_GRAY2BGR)*255).astype(np.uint8)
        input_image = input.cpu().squeeze().permute(1, 2, 0).numpy()
        input_image = (input_image - input_image.min()) / (input_image.max() - input_image.min())*255
        input_image = cv2.resize(input_image, (config.output_size, config.output_size))
        input_image = input_image.astype(np.uint8)
        
        target = target.squeeze().sum(dim=0).unsqueeze(-1)
        target = target.repeat(1, 1, 3)
        target = (target.cpu().numpy() > 0).astype(np.uint8)*255
        target = cv2.resize(target, (config.output_size, config.output_size))
        final_image = cv2.hconcat([input_image, target, combined_att_map])
        plt.imsave(os.path.join(config.output_dir, f"combined_att_map_{i}.png"), final_image)

        att_gt_joint_img = np.zeros(target.shape, dtype=np.uint8)
        att_gt_joint_img[:,:,0] = combined_att_map[:,:,0]
        att_gt_joint_img[:,:,1] = target[:,:,0]
        plt.imsave(os.path.join(config.output_dir, f"joint_att_map_{i}.png"), att_gt_joint_img)
        

if __name__ == '__main__':
    test()