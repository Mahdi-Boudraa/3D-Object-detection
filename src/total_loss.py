import torch
import torch.nn as nn
from src.get_gt_offset import get_gt_offset

class TotalLoss(nn.Module):
    def __init__(self, class_weight = 0.1, offset_weights = 0.2, direction_weights=0.2,device = 'cuda'):
        super().__init__()
        self.class_weights = class_weight
        self.offset_weights = offset_weights
        self.direction_weights = direction_weights

        self.device = device


    def forward(self,pred_class,target_class,anchors,offsets,ground_truth,matched_GT_indices,direction):
        
        labels= target_class.squeeze()
        
        # Classification
        num_classes = pred_class.shape[4]
        x_class_flat = pred_class.reshape(-1,num_classes).squeeze()
        class_mask = (labels!=-1)

        filtered_predicted_class = x_class_flat[class_mask]
        filtered_labels = labels[class_mask]
        bce_loss = nn.BCEWithLogitsLoss(reduction='none')
        classification_loss = bce_loss(filtered_predicted_class,filtered_labels.float()).mean()
    
        # Regression
        anchors_flat = anchors.reshape(-1,7)
        offsets_flat = offsets.reshape(-1,7)
        gt_flat = ground_truth.reshape(-1,7)
        offset_mask = (labels==1)  #using mask labels ==1
        filtered_predicted_offset = offsets_flat[offset_mask]
        filtered_target_offset = get_gt_offset(anchors_flat,gt_flat,labels,matched_GT_indices.squeeze())[offset_mask]
        num_pos_anchors = filtered_target_offset.shape[0]
        huber_loss = nn.HuberLoss(reduction='none')
        regression_loss = huber_loss(filtered_predicted_offset,filtered_target_offset).sum(dim=1).mean() # we sum losses across columns then we get the total mean loss
    
        # Direction
        direction_flat = direction.reshape(-1,2).squeeze()
        # direction_truth_list = [0 if x >=0 else 1 for x in filtered_target_offset[:,6]] # we use the result from matching anchors to GT
        # direction_truth = torch.tensor(direction_truth_list, dtype=torch.long)
        direction_truth = (filtered_target_offset[:,6]<0).long()
        direction_pred_masked = direction_flat[offset_mask]
        direction_cross_entropy = nn.CrossEntropyLoss(reduction='none')
        direction_loss = direction_cross_entropy(direction_pred_masked, direction_truth).mean()

        # Final Loss
        final_loss = (self.class_weights*classification_loss+ self.offset_weights*regression_loss + self.direction_weights*direction_loss)
    
        return final_loss
