# Copyright (c) OpenMMLab. All rights reserved.
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from mmengine.config import ConfigDict
from mmengine.structures import InstanceData

from mmdet.models.dense_heads import RTMDetInsHead
from mmdet.structures.mask import BitmapMasks


def _gt_instances(boxes, pad_h, pad_w):
    """Box-shaped gt masks, already padded to the batch shape as
    ``DetDataPreprocessor(pad_mask=True)`` does."""
    gt_instances = InstanceData()
    gt_instances.bboxes = torch.Tensor(boxes)
    gt_instances.labels = torch.LongTensor(list(range(len(boxes))))
    masks = np.zeros((len(boxes), pad_h, pad_w), dtype=np.uint8)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        masks[i, y1:y2, x1:x2] = 1
    gt_instances.masks = BitmapMasks(masks, height=pad_h, width=pad_w)
    return gt_instances


class TestRTMDetInsHead(TestCase):

    def test_loss_mask_uses_kernels_of_positive_priors(self):
        """In a batch of images with different pad shapes, the mask loss must
        use the kernel predicted at each positive prior."""
        s = 128
        img_metas = [
            dict(img_shape=(s, s), pad_shape=(s, s), batch_input_shape=(s, s)),
            # A narrower image: priors beyond its pad width are invalid.
            dict(
                img_shape=(s, s // 2),
                pad_shape=(s, s // 2),
                batch_input_shape=(s, s)),
        ]
        train_cfg = ConfigDict(
            assigner=dict(type='DynamicSoftLabelAssigner', topk=13),
            allowed_border=-1,
            pos_weight=-1,
            debug=False)
        head = RTMDetInsHead(
            num_classes=4,
            in_channels=1,
            feat_channels=8,
            stacked_convs=1,
            norm_cfg=dict(type='BN', requires_grad=True),
            anchor_generator=dict(
                type='MlvlPointGenerator', offset=0, strides=[8, 16, 32]),
            bbox_coder=dict(type='DistancePointBBoxCoder'),
            loss_cls=dict(
                type='QualityFocalLoss',
                use_sigmoid=True,
                beta=2.0,
                loss_weight=1.0),
            loss_bbox=dict(type='GIoULoss', loss_weight=2.0),
            train_cfg=train_cfg)

        feats = tuple(
            torch.rand(2, 1, s // stride[1], s // stride[0])
            for stride in head.prior_generator.strides)
        cls_scores, bbox_preds, kernel_preds, mask_feat = head.forward(feats)

        # Write the coordinates of each prior into the first two channels of
        # the kernel predicted there, so a kernel tells where it was taken.
        mlvl_priors = head.prior_generator.grid_priors(
            [cls_score.shape[-2:] for cls_score in cls_scores])
        kernel_preds = list(kernel_preds)
        for i, (kernel_pred,
                priors) in enumerate(zip(kernel_preds, mlvl_priors)):
            h, w = kernel_pred.shape[-2:]
            kernel_pred = kernel_pred.detach().clone()
            kernel_pred[:, :2] = (priors[:, :2] / s).t().reshape(1, 2, h, w)
            kernel_preds[i] = kernel_pred

        batch_gt_instances = [
            _gt_instances([[8, 8, 120, 72], [16, 64, 104, 120]], s, s),
            _gt_instances([[4, 8, 60, 60], [8, 64, 56, 120]], s, s),
        ]

        with patch.object(
                head,
                '_mask_predict_by_feat_single',
                wraps=head._mask_predict_by_feat_single) as mask_predict:
            losses = head.loss_by_feat(cls_scores, bbox_preds, kernel_preds,
                                       mask_feat, batch_gt_instances,
                                       img_metas)

        self.assertGreater(losses['loss_mask'].item(), 0)
        self.assertEqual(mask_predict.call_count, 2)
        for args, _ in mask_predict.call_args_list:
            _, pos_kernels, pos_priors = args
            self.assertGreater(len(pos_priors), 0)
            torch.testing.assert_close(pos_kernels[:, :2],
                                       pos_priors[:, :2] / s)
