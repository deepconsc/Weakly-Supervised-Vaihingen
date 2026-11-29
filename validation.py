import torch
from dataset.dataloader import DatasetFromFolder
from models.u2net import U2NET
from utilities.iou import metrics
import argparse
from tqdm import tqdm 

parser = argparse.ArgumentParser()
parser.add_argument('-d', '--datadir', required=True, help='Path to validation dataset')
parser.add_argument('-c', '--checkpoint', required=True, help='Pretrained checkpoint')
args = parser.parse_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


model = U2NET()
model.load_state_dict(torch.load(args.checkpoint, map_location=device)['model_g'])
model.eval().to(device)


valdata = DatasetFromFolder(folder=args.datadir)
val_data_loader = torch.utils.data.DataLoader(dataset=valdata,
                                                batch_size=1,
                                                shuffle=False)


acc, f1, mcc, binary = 0, 0, 0, 0
iou_stats = torch.zeros(5)

with torch.no_grad():
    for input, target in tqdm(val_data_loader):
        pred, d1, d2, d3, d4, d5, d6 = model(input.to(device))
        out = metrics((pred.detach().cpu() >= 0.5).int().squeeze(0), target.int().squeeze(0))
        acc += out[0]
        f1 += out[1]
        binary += out[2]
        iou_stats += out[3]

num_samples = max(len(val_data_loader), 1)
print(f'Metrics calculation has been finished.')
print(f'Mean IoU: {torch.mean(iou_stats/num_samples)*100:.2f}')
print(f'Accuracy: {acc/num_samples*100:.2f}')
print(f'F1: {f1/num_samples:.2f}')
print(f'MCC: {mcc/num_samples:.2f}')
print(f'Binary ACC: {binary/num_samples:.2f}')

print(f'Classwise IoU: ')
for x in range(5):
    print(f'{x} - {iou_stats[x]/num_samples*100:.2f}')

