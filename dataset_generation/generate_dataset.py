import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from dataset_generation.unet import UNet
from argparse import ArgumentParser
from model.inception_bap import inception_v3_bap
from model.resnet import resnet50
import os
from tqdm import tqdm
from torchvision.transforms import functional as cvf
import matplotlib.pyplot as plt
import cv2
import numpy as np


device = 'cuda' if torch.cuda.is_available() else 'cpu'


def get_config():
    parser = ArgumentParser()
    parser.add_argument('--dataset-dir', type=str, required=True, help='Path to dataset that will be processed')
    parser.add_argument('--output-dir', type=str, required=True, help='Path to directory where output dataset will be saved to')
    parser.add_argument('--att-checkpoint', type=str, required=True, help='Path to model checkpoint used for processing dataset')
    parser.add_argument('--refinement-checkpoint', type=str, required=True, help='Path to refinement model checkpoint')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size used during processing of images by model that generates attention maps')
    parser.add_argument('--image-size', type=int, default=512, help='Image size. Original image is resized to this value')
    parser.add_argument('--input-size', type=int, default=512, help='Input size. Resized image is cropped to this value')
    parser.add_argument('--num-classes', type=int, default=4, help='Number of classes that map refinement model outputs')
    parser.add_argument('--cls-num-classes', type=int, default=5, help='Number of classes that attention model outputs')
    parser.add_argument('--parts', type=int, default=32, help='Number of attention map parts')
    parser.add_argument('--model-name', type=str, default='inception', help='Attention model type: inception or resnet50')
    parser.add_argument('--output-size', type=int, default=640, help='Size of input image for map refinement model')
    parser.add_argument('--att-threshold', type=float, default=0.14, help='Threshold value for attention map thresholding')
    return parser.parse_args()


def main():
    config = get_config()

    transform = transforms.Compose([
        transforms.Resize((640, 640)),
        transforms.ToTensor()
    ])

    # Models setup
    if config.model_name == 'inception':
        attention_model = inception_v3_bap(pretrained=True, aux_logits=False, num_parts=config.parts)
    elif config.model_name == 'resnet50':
        attention_model = resnet50(pretrained=True,use_bap=True)
    
    # Correct number of outputs of fully connected layer in attention model
    in_features = attention_model.fc_new.in_features # Get number of fc inputs
    new_linear = torch.nn.Linear(
        in_features=in_features, out_features=config.cls_num_classes)
    attention_model.fc_new = new_linear # Replace fc with layer with correct number of output classes

    # Load state dict
    attention_model.load_state_dict({k.removeprefix("module."): v for k, v in torch.load(config.att_checkpoint, map_location=device, weights_only=True)['state_dict'].items()})
    attention_model.to(device)
    attention_model.eval()

    # Set map refinement model and load state dict from checkpoint
    map_refinement_model = UNet(4, config.num_classes)
    map_refinement_model.load_state_dict(torch.load(config.refinement_checkpoint, map_location=device, weights_only=True))
    map_refinement_model.to(device)
    map_refinement_model.eval()

    # Dataset setup
    os.makedirs(os.path.join(config.output_dir, 'images'), exist_ok=True)

    seg_classes = sorted(['haemorrhages', 'hard_exudates', 'microaneurysms', 'soft_exudates'])
    for seg_class in seg_classes:
        os.makedirs(os.path.join(config.output_dir, 'masks', seg_class), exist_ok=True)

    dataset = ImageFolder(config.dataset_dir, transform=transform)
    dataloader = DataLoader(dataset, config.batch_size, shuffle=False)

    image_index = 0
    for inputs, targets in tqdm(dataloader):
        inputs = inputs.to(device)
        attention_model_input = cvf.resize(inputs, (config.image_size, config.image_size))
        attention_model_input = cvf.center_crop(attention_model_input, config.input_size)
        attention_model_input = cvf.normalize(attention_model_input, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        attention_maps, raw_features, output = attention_model(attention_model_input)

        # Summing all attention maps for every image
        combined_att_map = attention_maps.sum(dim=1)

        # Removing image frame
        temp = torch.ones(combined_att_map.shape, dtype=combined_att_map.dtype, device=device)*combined_att_map.min()
        temp[:, 1:-1, 1:-1] = combined_att_map[:, 1:-1, 1:-1]
        combined_att_map = temp

        # Resizing all attention maps to (640 x 640)
        # combined_att_map = cvf.resize(combined_att_map, (640, 640))

        # combined_att_map = (combined_att_map - combined_att_map.min(dim=1, keepdim=False).min(dim=1, keepdim=False)) / (combined_att_map.max(dim=1, keepdim=False).min(dim=1, keepdim=False) - combined_att_map.min(dim=1, keepdim=False).min(dim=1, keepdim=False))
        # combined_att_map = (combined_att_map > config.att_threshold).to(torch.float32)

        resized_att_maps = torch.zeros((combined_att_map.shape[0], config.output_size, config.output_size))

        for i, att_map in enumerate(combined_att_map):
            att_map = att_map.cpu().detach().numpy()
            att_map = (att_map - att_map.min()) / (att_map.max() - att_map.min())
            att_map = (att_map > config.att_threshold).astype(np.float32)
            att_map = cv2.morphologyEx(att_map, cv2.MORPH_OPEN, (3, 3))
            att_map = cv2.resize(att_map, (config.output_size, config.output_size))
            att_map = (att_map > config.att_threshold).astype(np.float32)
            resized_att_maps[i] = torch.tensor(att_map, dtype=torch.float32)

        map_refinement_input = torch.cat([inputs, resized_att_maps.unsqueeze(1).to(device)], dim=1)
        refined_maps = map_refinement_model(map_refinement_input)

        for map_index, refined_map in enumerate(refined_maps):
            for class_index, submap in enumerate(refined_map):
                cv2.imwrite(os.path.join(config.output_dir, 'masks', seg_classes[class_index], f"{image_index:08d}.png"), (submap.detach().cpu().numpy()*255).astype(np.uint8))

            cv2.imwrite(os.path.join(config.output_dir, 'images', f"{image_index:08d}.png"), (inputs[map_index].permute(1, 2, 0).detach().cpu().numpy()*255).astype(np.uint8))
            image_index += 1
            

if __name__ == '__main__':
    main()