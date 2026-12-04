# ---------------------------------------------------------------
# Code coppied and modified from https://github.com/Seung-Hun-Lee/CAVIS/blob/main/cavis/criterion_cavis.py
# Used under the MIT License.
# ---------------------------------------------------------------
import logging

import torch
import torch.nn.functional as F
from torch import nn

from detectron2.utils.comm import get_world_size
from detectron2.projects.point_rend.point_features import (
    get_uncertain_point_coords_with_randomness,
    point_sample,
)

from revis.utils.misc import is_dist_avail_and_initialized
from revis.modeling.adaptive_pareto import (
    MODE_BOTH,
    MODE_HIST,
    MODE_NONE,
    MODE_VIS,
    action_mode_from_lambda_alpha,
    build_observed_value_targets,
    count_nonzero_action_groups,
)
from revis.modeling.hierarchical_reflection import (
    ACTION_BOTH,
    ACTION_NAMES,
    ACTION_NONE,
    ACTION_TEMPORAL,
    ACTION_VISUAL,
    DEFAULT_RISK_THRESHOLD,
    EXPERT_NAMES,
    N_CANDIDATE,
    assign_risk_constrained_gain_action,
    build_oracle_action,
    build_strength_target,
)


def dice_loss(
        inputs: torch.Tensor,
        targets: torch.Tensor,
        num_masks: float,
    ):
    """
    Compute the DICE loss, similar to generalized IOU for masks
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    """
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1)
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.sum() / num_masks


dice_loss_jit = torch.jit.script(
    dice_loss
)  # type: torch.jit.ScriptModule


def sigmoid_ce_loss(
        inputs: torch.Tensor,
        targets: torch.Tensor,
        num_masks: float,
    ):
    """
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    Returns:
        Loss tensor
    """
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")

    return loss.mean(1).sum() / num_masks


sigmoid_ce_loss_jit = torch.jit.script(
    sigmoid_ce_loss
)  # type: torch.jit.ScriptModule


def calculate_uncertainty(logits):
    """
    We estimate uncerainty as L1 distance between 0.0 and the logit prediction in 'logits' for the
        foreground class in `classes`.
    Args:
        logits (Tensor): A tensor of shape (R, 1, ...) for class-specific or
            class-agnostic, where R is the total number of predicted masks in all images and C is
            the number of foreground classes. The values are logits.
    Returns:
        scores (Tensor): A tensor of shape (R, 1, ...) that contains uncertainty scores with
            the most uncertain locations having the highest uncertainty score.
    """
    assert logits.shape[1] == 1
    gt_class_logits = logits.clone()
    return -(torch.abs(gt_class_logits))


def loss_reid(qd_items, feat, loss_name='', loss_num='', reduce=False):
    contras_loss = 0
    aux_loss = 0

    num_qd_items = len(qd_items)
    # if reduce:  # it seems worse when reduce is True
    #     num_qd_items = torch.as_tensor(
    #         [num_qd_items], dtype=torch.float, device=outputs['pred_reid_embed'].device)

    #     if is_dist_avail_and_initialized():
    #         torch.distributed.all_reduce(num_qd_items)
    #     num_qd_items = torch.clamp(
    #         num_qd_items / get_world_size(), min=1).item()

    if len(qd_items) == 0:
        losses = {
            loss_name+loss_num: feat.sum() * 0,
            loss_name+'_aux'+loss_num: feat.sum() * 0
            }
        return losses

    for qd_item in qd_items:
        pred = qd_item['dot_product'].permute(1, 0)
        label = qd_item['label'].unsqueeze(0).repeat(pred.shape[0], 1)
        # contrastive loss
        pos_inds = (label == 1)
        neg_inds = (label == 0)
        pred_pos = pred * pos_inds.float()
        pred_neg = pred * neg_inds.float()
        # use -inf to mask out unwanted elements.
        pred_pos[neg_inds] = pred_pos[neg_inds] + float('inf')
        pred_neg[pos_inds] = pred_neg[pos_inds] + float('-inf')

        _pos_expand = torch.repeat_interleave(pred_pos, pred.shape[1], dim=1)
        _neg_expand = pred_neg.repeat(1, pred.shape[1])
        # [bz,N], N is all pos and negative samples on reference frame, label indicate it's pos or negative
        x = torch.nn.functional.pad((_neg_expand - _pos_expand), (0, 1), "constant", 0)
        contras_loss += torch.logsumexp(x, dim=1).sum()

        aux_pred = qd_item['cosine_similarity'].permute(1, 0)
        aux_label = qd_item['label'].unsqueeze(0)

        aux_loss += (torch.abs(aux_pred - aux_label) ** 2).mean()

    losses = {
            loss_name+loss_num: contras_loss / num_qd_items,
            loss_name+'_aux'+loss_num: aux_loss / num_qd_items
            }
    return losses



class VideoSetCriterion(nn.Module):
    """This class computes the loss for DETR.
    The process happens in two steps:
        1) we compute hungarian assignment between ground truth boxes and the outputs of the model
        2) we supervise each pair of matched ground-truth / prediction (supervise class and box)
    """

    def __init__(self, num_classes, matcher, weight_dict, eos_coef, losses,
                 num_points, oversample_ratio, importance_sample_ratio,
                 risk_lambda_mask=0.5, risk_lambda_cls=0.5, risk_lambda_id=0.0,
                 value_target="binary"):
        """Create the criterion.
        Parameters:
            num_classes: number of object categories, omitting the special no-object category
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            eos_coef: relative classification weight applied to the no-object category
            losses: list of all the losses to be applied. See get_loss for list of available losses.
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef
        self.losses = losses
        empty_weight = torch.ones(self.num_classes + 1)
        empty_weight[-1] = self.eos_coef
        self.register_buffer("empty_weight", empty_weight)

        # pointwise mask loss parameters
        self.num_points = num_points
        self.oversample_ratio = oversample_ratio
        self.importance_sample_ratio = importance_sample_ratio
        self.risk_lambda_mask = float(risk_lambda_mask)
        self.risk_lambda_cls = float(risk_lambda_cls)
        self.risk_lambda_id = float(risk_lambda_id)
        self.last_risk_stats = None
        self.last_value_stats = None
        mode = str(value_target).strip().lower()
        if mode not in ("binary", "soft"):
            raise ValueError(
                f"ADAPTIVE_PARETO.VALUE_TARGET must be 'binary' or 'soft', got {value_target!r}"
            )
        self.value_target = mode
        
    def loss_ctxs(self, queries, targets, indices, loss_name='', loss_num=''):
        idx = self._get_src_permutation_idx(indices)
        matched_queries = queries.permute(0, 2, 3, 1).flatten(0, 1)[idx]
        # matched_queries = queries.permute(1, 0, 2)[idx]  # N, C
        gt_ids = torch.cat([t['ids'][i] for t, (_, i) in zip(targets, indices)]).flatten()
        
        contrastive_items = []
        
        queries_per_id = {k.item(): [] for k in gt_ids.unique()}
        for i, q in enumerate(matched_queries):
            queries_per_id[gt_ids[i].item()].append(q)
        for instance_i in queries_per_id.keys():
            pos_embed = torch.stack(queries_per_id[instance_i], dim=0)
            anchor = pos_embed.clone()
            neg_embeds = [torch.stack(queries_per_id[i], dim=0) for i in queries_per_id.keys() if i != instance_i]
            if len(neg_embeds) == 0:
                continue
            neg_embed = torch.cat(neg_embeds, dim=0)
            pos_neg_embed = torch.cat([pos_embed, neg_embed], dim=0)
            num_pos = pos_embed.shape[0]
            pos_neg_label = pos_neg_embed.new_zeros(pos_neg_embed.shape[0], dtype=torch.long)
            pos_neg_label[:num_pos] = 1.
            
            dot_product = torch.einsum('kc,nc->nk', anchor, pos_neg_embed)
            
            aux_normalize_pos_neg_embed = F.normalize(pos_neg_embed, dim=-1)
            aux_normalize_anchor = F.normalize(anchor, dim=-1)
            
            aux_cosine_similarity = torch.einsum('kc,nc->nk', aux_normalize_anchor, aux_normalize_pos_neg_embed)
            
            contrastive_items.append({
                'dot_product': dot_product,
                'cosine_similarity': aux_cosine_similarity,
                'label': pos_neg_label,
            })
        return loss_reid(contrastive_items, queries, loss_name=loss_name, loss_num=loss_num)
        

    def loss_labels(self, outputs, targets, indices, num_masks):
        """Classification loss (NLL)
        targets dicts must contain the key "labels" containing a tensor of dim [nb_target_boxes]
        """
        assert "pred_logits" in outputs
        src_logits = outputs["pred_logits"].float()

        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        
        # Ensure target class indices are within valid range to avoid errors
        invalid_mask = (target_classes_o < 0) | (target_classes_o >= self.num_classes)
        if invalid_mask.any():
            target_classes_o = target_classes_o.clamp(0, self.num_classes - 1)
        
        target_classes = torch.full(
            src_logits.shape[:2], self.num_classes, dtype=torch.int64, device=src_logits.device
        )
        target_classes[idx] = target_classes_o.to(target_classes)

        loss_ce = F.cross_entropy(src_logits.transpose(1, 2), target_classes, self.empty_weight)
        losses = {"loss_ce": loss_ce}
        return losses
    
    def loss_masks(self, outputs, targets, indices, num_masks):
        """Compute the losses related to the masks: the focal loss and the dice loss.
        targets dicts must contain the key "masks" containing a tensor of dim [nb_target_boxes, h, w]
        """
        assert "pred_masks" in outputs

        src_idx = self._get_src_permutation_idx(indices)
        src_masks = outputs["pred_masks"]
        src_masks = src_masks[src_idx]
        # Modified to handle video
        target_masks = torch.cat([t['masks'][i] for t, (_, i) in zip(targets, indices)]).to(src_masks)

        # No need to upsample predictions as we are using normalized coordinates :)
        # NT x 1 x H x W
        src_masks = src_masks.flatten(0, 1)[:, None]
        target_masks = target_masks.flatten(0, 1)[:, None]

        with torch.no_grad():
            # sample point_coords
            point_coords = get_uncertain_point_coords_with_randomness(
                src_masks.to(torch.float32),
                lambda logits: calculate_uncertainty(logits),
                self.num_points,
                self.oversample_ratio,
                self.importance_sample_ratio,
            )
            # get gt labels
            point_labels = point_sample(
                target_masks,
                point_coords.to(target_masks),
                align_corners=False,
            ).squeeze(1)

        point_logits = point_sample(
            src_masks,
            point_coords.to(src_masks),
            align_corners=False,
        ).squeeze(1)

        losses = {
            "loss_mask": sigmoid_ce_loss_jit(point_logits, point_labels, num_masks),
            "loss_dice": dice_loss_jit(point_logits, point_labels, num_masks),
        }

        del src_masks
        del target_masks
        return losses

    def loss_risk(self, outputs, targets, indices):
        """Supervise r_hat on matched, currently visible queries only.

        r* = (λ_m (1-IoU) + λ_c e_cls) / (λ_m + λ_c).
        λ_id is ignored: the matcher does not give a reliable trajectory ID.
        Unmatched / background / empty-mask / invalid-class queries are skipped.
        """
        if "pred_risk" not in outputs or outputs["pred_risk"] is None:
            return {}
        pred_risk = outputs["pred_risk"]
        valid_slot = outputs.get("pred_risk_valid")
        lambda_m = max(self.risk_lambda_mask, 0.0)
        lambda_c = max(self.risk_lambda_cls, 0.0)
        if self.risk_lambda_id:
            logging.getLogger("revis").warning(
                "SELECTIVE_CORRECTION.LAMBDA_ID=%s is ignored; cross-frame "
                "identity error is not constructed.",
                self.risk_lambda_id,
            )
        denom = lambda_m + lambda_c
        if denom <= 0:
            return {"loss_risk": pred_risk.sum() * 0.0}

        pred_list = []
        target_list = []
        skipped = {
            "unmatched": 0,
            "no_risk_slot": 0,
            "empty_mask": 0,
            "invalid_id": 0,
            "invalid_class": 0,
            "used": 0,
        }
        for batch_i, (src_idx, tgt_idx) in enumerate(indices):
            n_q = pred_risk.shape[1]
            matched = torch.zeros(n_q, dtype=torch.bool, device=pred_risk.device)
            matched[src_idx] = True
            skipped["unmatched"] += int((~matched).sum().item())
            if src_idx.numel() == 0:
                continue
            tgt_masks = targets[batch_i]["masks"].to(pred_risk.device)
            tgt_labels = targets[batch_i]["labels"].to(pred_risk.device)
            tgt_ids = targets[batch_i].get("ids")
            pred_masks = outputs["pred_masks"][batch_i]
            pred_logits = outputs["pred_logits"][batch_i]
            for src, tgt in zip(src_idx.tolist(), tgt_idx.tolist()):
                if valid_slot is not None and not bool(valid_slot[batch_i, src]):
                    skipped["no_risk_slot"] += 1
                    continue
                if tgt_ids is not None:
                    inst_id = tgt_ids[tgt]
                    if inst_id.numel() > 0 and int(inst_id.reshape(-1)[0].item()) == -1:
                        skipped["invalid_id"] += 1
                        continue
                gt_mask = tgt_masks[tgt]
                if gt_mask.dim() == 3:
                    gt_flat = gt_mask
                else:
                    gt_flat = gt_mask
                if float(gt_flat.float().sum().item()) <= 0:
                    skipped["empty_mask"] += 1
                    continue
                gt_cls = int(tgt_labels[tgt].item())
                if gt_cls < 0 or gt_cls >= self.num_classes:
                    skipped["invalid_class"] += 1
                    continue
                src_mask = pred_masks[src]
                if src_mask.dim() == 3:
                    src_mask = src_mask
                if src_mask.shape[-2:] != gt_flat.shape[-2:]:
                    src_mask = F.interpolate(
                        src_mask.float()[None],
                        size=gt_flat.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )[0]
                pred_bin = (src_mask.detach().float().sigmoid() > 0.5)
                gt_bin = gt_flat.detach().float() > 0.5
                inter = (pred_bin & gt_bin).flatten().sum().float()
                union = (pred_bin | gt_bin).flatten().sum().float().clamp_min(1.0)
                iou = inter / union
                pred_cls = int(pred_logits[src].detach().argmax(dim=-1).item())
                e_cls = 1.0 if pred_cls != gt_cls else 0.0
                r_star = (lambda_m * (1.0 - float(iou.item())) + lambda_c * e_cls) / denom
                pred_list.append(pred_risk[batch_i, src].reshape(-1)[0])
                target_list.append(
                    pred_risk.new_tensor(r_star, dtype=pred_risk.dtype)
                )
                skipped["used"] += 1

        self.last_risk_stats = dict(skipped)
        if not pred_list:
            return {"loss_risk": pred_risk.sum() * 0.0}
        pred_t = torch.stack(pred_list)
        tgt_t = torch.stack(target_list)
        self.last_risk_stats["target_mean"] = float(tgt_t.detach().mean().item())
        self.last_risk_stats["pred_mean"] = float(pred_t.detach().mean().item())
        return {"loss_risk": F.smooth_l1_loss(pred_t, tgt_t, reduction="mean")}

    def _slot_seg_error(self, pred_masks, pred_logits, targets, indices):
        """Per-slot mask/cls error in ``[0, 1]`` on matcher pairs. Not AP."""
        n_q = pred_logits.shape[1]
        err = pred_logits.new_zeros(pred_logits.shape[0], n_q)
        used = torch.zeros(
            pred_logits.shape[0], n_q, dtype=torch.bool, device=pred_logits.device
        )
        lambda_m = max(self.risk_lambda_mask, 0.0)
        lambda_c = max(self.risk_lambda_cls, 0.0)
        denom = lambda_m + lambda_c
        if denom <= 0:
            lambda_m = 1.0
            denom = 1.0
        for batch_i, (src_idx, tgt_idx) in enumerate(indices):
            if src_idx.numel() == 0:
                continue
            tgt_masks = targets[batch_i]["masks"].to(pred_logits.device)
            tgt_labels = targets[batch_i]["labels"].to(pred_logits.device)
            pred_m = pred_masks[batch_i]
            pred_c = pred_logits[batch_i]
            for src, tgt in zip(src_idx.tolist(), tgt_idx.tolist()):
                gt_mask = tgt_masks[tgt]
                gt_flat = gt_mask
                src_mask = pred_m[src]
                if src_mask.dim() == 4:
                    src_mask = src_mask[0]
                if src_mask.dim() == 3 and src_mask.shape[0] == 1:
                    src_mask = src_mask[0]
                if gt_flat.dim() == 3 and gt_flat.shape[0] == 1:
                    gt_flat = gt_flat[0]
                if src_mask.shape[-2:] != gt_flat.shape[-2:]:
                    src_mask = F.interpolate(
                        src_mask.float()[None, None],
                        size=gt_flat.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )[0, 0]
                logits = src_mask.detach().float()
                gt = (gt_flat.detach().float() > 0.5).to(dtype=logits.dtype)
                gt_cls = int(tgt_labels[tgt].item())
                if self.value_target == "soft":
                    pred = logits.sigmoid().flatten()
                    gt_flat_m = gt.flatten()
                    inter = (pred * gt_flat_m).sum()
                    dice = (2.0 * inter + 1.0) / (
                        pred.sum() + gt_flat_m.sum() + 1.0
                    )
                    e_mask = 1.0 - dice
                    cls_prob = pred_c[src].detach().float().softmax(dim=-1)
                    if 0 <= gt_cls < cls_prob.numel():
                        e_cls = 1.0 - cls_prob[gt_cls].clamp(0.0, 1.0)
                    else:
                        e_cls = cls_prob.new_tensor(1.0)
                    err[batch_i, src] = (
                        lambda_m * e_mask + lambda_c * e_cls
                    ) / denom
                else:
                    pred_bin = logits.sigmoid() > 0.5
                    gt_bin = gt > 0.5
                    inter = (pred_bin & gt_bin).flatten().sum().float()
                    union = (pred_bin | gt_bin).flatten().sum().float().clamp_min(1.0)
                    iou = inter / union
                    pred_cls = int(pred_c[src].detach().argmax(dim=-1).item())
                    e_cls = 1.0 if pred_cls != gt_cls else 0.0
                    err[batch_i, src] = (
                        lambda_m * (1.0 - float(iou.item())) + lambda_c * e_cls
                    ) / denom
                used[batch_i, src] = True
        return err, used

    def loss_value(self, outputs, targets, indices):
        """Supervise predicted correction gain. Labels are not used at inference.

        Observed actions only: ``G(NONE)=0`` and, when a non-zero ``(λ, α)``
        was applied, ``G(pick)=L_seg(0)-L_seg(pick)`` on matcher-aligned
        mask/cls errors. Unobserved candidates are not interpolated.
        This is a set-assignment proxy, not validation AP.
        """
        if "pred_value" not in outputs or outputs["pred_value"] is None:
            return {}
        pred = outputs["pred_value"]
        valid = outputs.get("pred_value_valid")
        pick = outputs.get("pred_value_pick")
        if valid is None or pick is None:
            return {"loss_value": pred.sum() * 0.0}
        if valid.dtype != torch.bool:
            valid = valid.bool()
        k = pred.shape[-1]
        pick_c = pick.clamp(0, k - 1)
        gain_obs = pred.new_zeros(pred.shape[:-1])
        use = valid
        has_ref = (
            "pred_masks_ref" in outputs
            and outputs["pred_masks_ref"] is not None
            and "pred_logits_ref" in outputs
            and outputs["pred_logits_ref"] is not None
        )
        if has_ref:
            err_sel, used = self._slot_seg_error(
                outputs["pred_masks"], outputs["pred_logits"], targets, indices
            )
            err_ref, _ = self._slot_seg_error(
                outputs["pred_masks_ref"], outputs["pred_logits_ref"], targets, indices
            )
            # L0 - L_lambda. Negatives are kept; do not clamp to zero.
            gain_obs = (err_ref - err_sel).detach()
            use = valid & used
        if not use.any():
            self.last_value_stats = {"n": 0}
            return {"loss_value": pred.sum() * 0.0}
        cand = outputs.get("pred_value_candidates")
        if cand is None:
            return {"loss_value": pred.sum() * 0.0}
        cand = cand.detach().to(device=pred.device, dtype=pred.dtype).reshape(-1)
        if cand.numel() != k:
            return {"loss_value": pred.sum() * 0.0}
        alpha_cand = outputs.get("pred_value_alpha_candidates")
        if alpha_cand is not None:
            alpha_cand = alpha_cand.detach().to(device=pred.device, dtype=pred.dtype).reshape(-1)
            if alpha_cand.numel() != k:
                alpha_cand = None
        target_k, mask = build_observed_value_targets(
            pred, pick_c, cand, gain_obs, use, alpha_candidates=alpha_cand
        )
        if not mask.any():
            self.last_value_stats = {"n": 0}
            return {"loss_value": pred.sum() * 0.0}
        loss_value = F.smooth_l1_loss(pred[mask], target_k[mask])
        tgt_f = target_k[mask].detach().float()
        pred_f = pred[mask].detach().float()
        corr = 0.0
        if tgt_f.numel() > 1:
            p = pred_f - pred_f.mean()
            t = tgt_f - tgt_f.mean()
            denom = p.norm() * t.norm()
            if float(denom.item()) > 0:
                corr = float((p * t).sum().item() / float(denom.item()))
        slot_use = mask.any(dim=-1)
        lam_sel = outputs.get("pred_value_lambda")
        alpha_sel = outputs.get("pred_value_alpha")
        if lam_sel is None:
            lam_sel = cand[pick_c]
        if alpha_sel is None:
            alpha_sel = pred.new_zeros(pick_c.shape)
        with torch.no_grad():
            action_stats = count_nonzero_action_groups(
                lam_sel, alpha_sel, slot_use, cand
            )
            mode_sel = action_mode_from_lambda_alpha(lam_sel, alpha_sel)
            mode_use = mode_sel[slot_use]
            gain_use = gain_obs[slot_use].detach().float()
            mode_names = {
                MODE_NONE: "none",
                MODE_VIS: "vis",
                MODE_HIST: "hist",
                MODE_BOTH: "both",
            }
            pick_counts = {}
            gain_means = {}
            for mid, name in mode_names.items():
                hit = mode_use == mid
                pick_counts[name] = int(hit.sum().item())
                gain_means[name] = (
                    float(gain_use[hit].mean().item()) if bool(hit.any()) else 0.0
                )
        self.last_value_stats = {
            "n": int(tgt_f.numel()),
            "n_nonzero_lambda": action_stats["n_nonzero_lambda"],
            "n_nonzero_alpha": action_stats["n_nonzero_alpha"],
            "lambda_group": action_stats["lambda_group"],
            "alpha_group": action_stats["alpha_group"],
            "lambda_candidates": action_stats["lambda_candidates"],
            "alpha_candidates": action_stats["alpha_candidates"],
            "target_mean": float(tgt_f.mean().item()),
            "target_std": float(tgt_f.std(unbiased=False).item()) if tgt_f.numel() > 1 else 0.0,
            "target_min": float(tgt_f.min().item()),
            "target_max": float(tgt_f.max().item()),
            "neg_target_ratio": float((tgt_f < 0).float().mean().item()),
            "nonzero_target_ratio": float((tgt_f.abs() > 1e-8).float().mean().item()),
            "pred_mean": float(pred_f.mean().item()),
            "pred_std": float(pred_f.std(unbiased=False).item()) if pred_f.numel() > 1 else 0.0,
            "corr": corr,
            "valid_sample_count": int(slot_use.sum().item()),
            "none_sample_count": pick_counts["none"],
            "vis_sample_count": pick_counts["vis"],
            "hist_sample_count": pick_counts["hist"],
            "both_sample_count": pick_counts["both"],
            "none_gain_mean": gain_means["none"],
            "vis_gain_mean": gain_means["vis"],
            "hist_gain_mean": gain_means["hist"],
            "both_gain_mean": gain_means["both"],
        }
        try:
            from detectron2.utils.events import get_event_storage

            storage = get_event_storage()
            storage.put_scalar("value/target_mean", self.last_value_stats["target_mean"])
            storage.put_scalar("value/pred_mean", self.last_value_stats["pred_mean"])
            storage.put_scalar("value/pred_std", self.last_value_stats["pred_std"])
            storage.put_scalar("value/corr", corr)
            storage.put_scalar("value/neg_target_ratio", self.last_value_stats["neg_target_ratio"])
            storage.put_scalar("value/target_std", self.last_value_stats["target_std"])
            storage.put_scalar(
                "value/nonzero_target_ratio",
                self.last_value_stats["nonzero_target_ratio"],
            )
            storage.put_scalar(
                "value/n_nonzero_lambda", float(action_stats["n_nonzero_lambda"])
            )
            storage.put_scalar(
                "value/n_nonzero_alpha", float(action_stats["n_nonzero_alpha"])
            )
            storage.put_scalar(
                "value/valid_sample_count",
                float(self.last_value_stats["valid_sample_count"]),
            )
            storage.put_scalar("value/none_sample_count", float(pick_counts["none"]))
            storage.put_scalar("value/vis_sample_count", float(pick_counts["vis"]))
            storage.put_scalar("value/hist_sample_count", float(pick_counts["hist"]))
            storage.put_scalar("value/both_sample_count", float(pick_counts["both"]))
            storage.put_scalar("action/none_gain_mean", gain_means["none"])
            storage.put_scalar("action/vis_gain_mean", gain_means["vis"])
            storage.put_scalar("action/hist_gain_mean", gain_means["hist"])
            storage.put_scalar("action/both_gain_mean", gain_means["both"])
        except Exception:
            pass
        return {"loss_value": loss_value}

    def _hier_none_indices(self, outputs, targets, fallback):
        """Hungarian frozen on NONE (Q_trk), not on the applied Q_corr path."""
        ref_logits = outputs.get("pred_logits_ref")
        ref_masks = outputs.get("pred_masks_ref")
        if ref_logits is None or ref_masks is None:
            return fallback
        return self.matcher(
            {"pred_logits": ref_logits, "pred_masks": ref_masks},
            targets,
        )

    def _hier_observed_gains(self, outputs, targets, indices):
        pred = outputs.get("pred_hier_gain")
        eval_mask = outputs.get("pred_hier_eval")
        if pred is None or eval_mask is None:
            return None
        if eval_mask.dtype != torch.bool:
            eval_mask = eval_mask.bool()
        gains = pred.new_zeros(pred.shape)
        used = torch.zeros(pred.shape[:2], dtype=torch.bool, device=pred.device)
        has_ref = (
            outputs.get("pred_masks_ref") is not None
            and outputs.get("pred_logits_ref") is not None
        )
        if not has_ref:
            return gains, used, eval_mask
        none_indices = self._hier_none_indices(outputs, targets, indices)
        err_ref, used = self._slot_seg_error(
            outputs["pred_masks_ref"], outputs["pred_logits_ref"], targets, none_indices
        )
        masks = outputs.get("pred_masks_experts") or [None] * N_CANDIDATE
        logits = outputs.get("pred_logits_experts") or [None] * N_CANDIDATE
        for k in range(N_CANDIDATE):
            if k >= len(masks) or masks[k] is None or logits[k] is None:
                eval_mask = eval_mask.clone()
                eval_mask[..., k] = False
                continue
            err_k, _ = self._slot_seg_error(
                masks[k], logits[k], targets, none_indices
            )
            gains[..., k] = (err_ref - err_k).detach()
        self._log_occupied_oracle(gains, used, eval_mask)
        return gains, used, eval_mask

    def _log_occupied_oracle(self, gains, used, eval_mask):
        """Dump TEMP / VIS / BOTH oracle on GT-matched slots. Does not change the apply path."""
        if used is None or not bool(used.any()):
            return
        g = gains.float()
        slot = used
        if eval_mask is not None:
            if eval_mask.dtype != torch.bool:
                eval_mask = eval_mask.bool()
            slot = slot & eval_mask.any(dim=-1)
        if not bool(slot.any()):
            return
        g_slot = g[slot]
        mask_slot = (
            eval_mask[slot]
            if eval_mask is not None
            else g_slot.new_ones(g_slot.shape, dtype=torch.bool)
        )
        masked = g_slot.masked_fill(~mask_slot, float("-inf"))
        best_v, best_i = masked.max(dim=-1)
        names = ("temporal", "visual", "both")
        n = max(int(best_i.numel()), 1)
        stats = {}
        for i, name in enumerate(names):
            stats[f"oracle_{name}_ratio"] = float((best_i == i).float().mean())
        stats["oracle_none_ratio"] = float((best_v <= 0).float().mean())
        stats["oracle_n"] = int(best_i.numel())
        stats["oracle_mean_best_g"] = float(best_v.mean())
        self.last_hier_oracle = stats
        try:
            from detectron2.utils.events import get_event_storage

            storage = get_event_storage()
            for key, value in stats.items():
                if key == "oracle_n":
                    storage.put_scalar("hier/oracle_n", float(value))
                else:
                    storage.put_scalar(f"hier/{key}", float(value))
        except Exception:
            pass

    def loss_hier_gain(self, outputs, targets, indices):
        packed = self._hier_observed_gains(outputs, targets, indices)
        pred = outputs.get("pred_hier_gain")
        if packed is None or pred is None:
            return {"loss_hier_gain": pred.sum() * 0.0} if pred is not None else {}
        gains, used, eval_mask = packed
        enabled = outputs.get("hier_enabled")
        if enabled is not None:
            flags = enabled.detach().reshape(-1)
            if int(flags.numel()) >= 3 and not bool(flags[2].item()):
                eval_mask = eval_mask.clone()
                eval_mask[..., 2] = False
        mask = used.unsqueeze(-1) & eval_mask
        if not mask.any():
            self.last_hier_stats = {"n_gain": 0}
            return {"loss_hier_gain": pred.sum() * 0.0}
        loss = F.smooth_l1_loss(pred[mask], gains[mask])
        t_mask = mask[..., 0]
        v_mask = mask[..., 1]
        self.last_hier_stats = {
            "n_gain": int(mask.sum().item()),
            "pred_gain_mean": float(pred[mask].detach().float().mean()),
            "actual_gain_mean": float(gains[mask].detach().float().mean()),
            "mean_gt_gain_temporal": float(gains[..., 0][t_mask].detach().float().mean())
            if bool(t_mask.any())
            else 0.0,
            "mean_gt_gain_visual": float(gains[..., 1][v_mask].detach().float().mean())
            if bool(v_mask.any())
            else 0.0,
        }
        try:
            from detectron2.utils.events import get_event_storage

            storage = get_event_storage()
            storage.put_scalar("hier/pred_gain_mean", self.last_hier_stats["pred_gain_mean"])
            storage.put_scalar(
                "hier/actual_gain_mean", self.last_hier_stats["actual_gain_mean"]
            )
        except Exception:
            pass
        return {"loss_hier_gain": loss}

    def loss_hier_joint(self, outputs, targets, indices):
        pred = outputs.get("pred_hier_joint_gain")
        packed = self._hier_observed_gains(outputs, targets, indices)
        if packed is None or pred is None:
            return {"loss_hier_joint": pred.sum() * 0.0} if pred is not None else {}
        gains, used, eval_mask = packed
        joint_eval = eval_mask[..., 2]
        mask = used & joint_eval
        if not mask.any():
            self.last_hier_stats = dict(getattr(self, "last_hier_stats", None) or {})
            self.last_hier_stats["n_joint"] = 0
            return {"loss_hier_joint": pred.sum() * 0.0}
        target = gains[..., 2].detach()
        loss = F.smooth_l1_loss(pred[mask], target[mask])
        prev = dict(getattr(self, "last_hier_stats", None) or {})
        prev.update(
            {
                "n_joint": int(mask.sum().item()),
                "mean_pred_gain_joint": float(pred[mask].detach().float().mean()),
                "mean_gt_gain_joint": float(target[mask].detach().float().mean()),
                "mean_gt_gain_temporal": float(gains[..., 0][mask].detach().float().mean())
                if mask.any()
                else 0.0,
                "mean_gt_gain_visual": float(gains[..., 1][mask].detach().float().mean())
                if mask.any()
                else 0.0,
            }
        )
        self.last_hier_stats = prev
        try:
            from detectron2.utils.events import get_event_storage

            storage = get_event_storage()
            storage.put_scalar("hier/pred_gain_joint", prev["mean_pred_gain_joint"])
            storage.put_scalar("hier/actual_gain_joint", prev["mean_gt_gain_joint"])
        except Exception:
            pass
        return {"loss_hier_joint": loss}

    def loss_hier_action_risk(self, outputs, targets, indices):
        logit = outputs.get("pred_hier_action_risk_logit")
        packed = self._hier_observed_gains(outputs, targets, indices)
        if packed is None or logit is None:
            return (
                {"loss_hier_action_risk": logit.sum() * 0.0} if logit is not None else {}
            )
        gains, used, eval_mask = packed
        mask = used.unsqueeze(-1) & eval_mask
        if not mask.any():
            prev = dict(getattr(self, "last_hier_stats", None) or {})
            prev.update({"n_action_risk": 0, "loss_risk": 0.0})
            self.last_hier_stats = prev
            return {"loss_hier_action_risk": logit.sum() * 0.0}
        target = (gains.detach() < 0).to(dtype=logit.dtype)
        loss = F.binary_cross_entropy_with_logits(logit[mask], target[mask])
        prob = torch.sigmoid(logit.detach().float())
        tgt_f = target.detach().float()
        names = ("T", "V", "TV")
        stats = {
            "n_action_risk": int(mask.sum().item()),
            "loss_risk": float(loss.detach().float()),
            "valid_risk_samples": int(mask.any(dim=-1).sum().item()),
        }
        pos_all = 0
        neg_all = 0
        brier_terms = []
        for i, name in enumerate(names):
            m_i = mask[..., i]
            n_i = int(m_i.sum().item())
            if n_i == 0:
                stats[f"risk_pred_mean_{name}"] = 0.0
                stats[f"risk_label_mean_{name}"] = 0.0
                stats[f"risk_pos_{name}"] = 0
                stats[f"risk_neg_{name}"] = 0
                continue
            p_i = prob[..., i][m_i]
            y_i = tgt_f[..., i][m_i]
            pos = int((y_i > 0.5).sum().item())
            neg = n_i - pos
            pos_all += pos
            neg_all += neg
            stats[f"risk_pred_mean_{name}"] = float(p_i.mean())
            stats[f"risk_label_mean_{name}"] = float(y_i.mean())
            stats[f"risk_pos_{name}"] = pos
            stats[f"risk_neg_{name}"] = neg
            brier_terms.append(((p_i - y_i) ** 2).mean())
        stats["risk_pos"] = pos_all
        stats["risk_neg"] = neg_all
        stats["risk_brier"] = float(torch.stack(brier_terms).mean()) if brier_terms else 0.0
        stats["risk_bce"] = float(loss.detach().float())
        pred_g = outputs.get("pred_hier_gain")
        pred_j = outputs.get("pred_hier_joint_gain")
        if pred_g is not None and pred_j is not None and bool(used.any()):
            occ = used.to(dtype=pred_g.dtype)
            risk_thr = outputs.get("hier_risk_threshold", DEFAULT_RISK_THRESHOLD)
            pick, rejected = assign_risk_constrained_gain_action(
                pred_g.detach(),
                occ,
                pred_j.detach(),
                prob,
                occ_gate=0.5,
                risk_threshold=risk_thr,
            )
            g_t = gains[..., 0]
            g_v = gains[..., 1]
            g_tv = gains[..., 2]
            g_sel = g_t.new_zeros(g_t.shape)
            g_sel = torch.where(pick == ACTION_TEMPORAL, g_t, g_sel)
            g_sel = torch.where(pick == ACTION_VISUAL, g_v, g_sel)
            g_sel = torch.where(pick == ACTION_BOTH, g_tv, g_sel)
            slot = used
            n_slot = max(int(slot.sum().item()), 1)
            stats["gain_pred_selected_mean"] = float(
                torch.where(
                    pick == ACTION_TEMPORAL,
                    pred_g.detach()[..., 0],
                    torch.where(
                        pick == ACTION_VISUAL,
                        pred_g.detach()[..., 1],
                        torch.where(pick == ACTION_BOTH, pred_j.detach(), pred_g.new_zeros(g_t.shape)),
                    ),
                )[slot]
                .float()
                .mean()
            )
            stats["actual_gain_selected_mean"] = float(g_sel[slot].float().mean())
            corr = slot & (pick != ACTION_NONE)
            n_corr = int(corr.sum().item())
            harm = corr & (g_sel < 0)
            stats["selected_harm_count"] = int(harm.sum().item())
            stats["selected_harm_rate"] = (
                float(harm.sum().item()) / max(n_corr, 1)
            )
            if bool(harm.any()):
                stats["selected_negative_gain_mean"] = float(g_sel[harm].float().mean())
            else:
                stats["selected_negative_gain_mean"] = 0.0
            stats["correction_coverage"] = float(n_corr) / n_slot
            g_oracle = torch.stack(
                (g_t.new_zeros(g_t.shape), g_t, g_v, g_tv), dim=-1
            ).max(dim=-1).values
            stats["oracle_regret_mean"] = float((g_oracle - g_sel)[slot].float().mean())
            stats["gain_actual_T_mean"] = float(g_t[slot].float().mean())
            stats["gain_actual_V_mean"] = float(g_v[slot].float().mean())
            stats["gain_actual_TV_mean"] = float(g_tv[slot].float().mean())
            stats["risk_rejected_temporal_count"] = int(rejected[..., 0][slot].sum().item())
            stats["risk_rejected_visual_count"] = int(rejected[..., 1][slot].sum().item())
            stats["risk_rejected_joint_count"] = int(rejected[..., 2][slot].sum().item())
            stats["risk_threshold"] = float(DEFAULT_RISK_THRESHOLD)
        prev = dict(getattr(self, "last_hier_stats", None) or {})
        prev.update(stats)
        self.last_hier_stats = prev
        try:
            from detectron2.utils.events import get_event_storage

            storage = get_event_storage()
            storage.put_scalar("hier/loss_risk", stats["loss_risk"])
            storage.put_scalar("hier/risk_brier", stats["risk_brier"])
            storage.put_scalar("hier/n_action_risk", float(stats["n_action_risk"]))
            for name in names:
                storage.put_scalar(
                    f"hier/risk_pred_mean_{name}", stats.get(f"risk_pred_mean_{name}", 0.0)
                )
                storage.put_scalar(
                    f"hier/risk_label_mean_{name}", stats.get(f"risk_label_mean_{name}", 0.0)
                )
            storage.put_scalar("hier/risk_pos", float(pos_all))
            storage.put_scalar("hier/risk_neg", float(neg_all))
        except Exception:
            pass
        return {"loss_hier_action_risk": loss}

    def loss_hier_decision(self, outputs, targets, indices):
        logits = outputs.get("pred_hier_logits")
        packed = self._hier_observed_gains(outputs, targets, indices)
        if logits is None or packed is None:
            return {"loss_hier_decision": logits.sum() * 0.0} if logits is not None else {}
        gains, used, eval_mask = packed
        slot = used & eval_mask.any(dim=-1)
        if not slot.any():
            return {"loss_hier_decision": logits.sum() * 0.0}
        enabled = outputs.get("hier_enabled")
        if enabled is None:
            enabled = (True, True, True)
        else:
            enabled = tuple(bool(v) for v in enabled.detach().reshape(-1).tolist())
        target = build_oracle_action(gains, enabled)
        loss = F.cross_entropy(logits[slot], target[slot].long())
        with torch.no_grad():
            counts = [
                float((target[slot] == i).float().mean()) for i in range(len(ACTION_NAMES))
            ]
        try:
            from detectron2.utils.events import get_event_storage

            storage = get_event_storage()
            for name, ratio in zip(ACTION_NAMES, counts):
                storage.put_scalar(f"hier/oracle_{name.lower()}_ratio", ratio)
        except Exception:
            pass
        return {"loss_hier_decision": loss}

    def loss_hier_strength(self, outputs, targets, indices):
        strength = outputs.get("pred_hier_strength")
        rel = outputs.get("pred_hier_delta_rel")
        packed = self._hier_observed_gains(outputs, targets, indices)
        if strength is None or rel is None or packed is None:
            return (
                {"loss_hier_strength": strength.sum() * 0.0}
                if strength is not None
                else {}
            )
        gains, used, eval_mask = packed
        slot = used & eval_mask.any(dim=-1)
        if not slot.any():
            return {"loss_hier_strength": strength.sum() * 0.0}
        enabled = outputs.get("hier_enabled")
        if enabled is None:
            enabled = (True, True, True)
        else:
            enabled = tuple(bool(v) for v in enabled.detach().reshape(-1).tolist())
        action = build_oracle_action(gains, enabled)
        target = build_strength_target(action, gains, rel)
        loss = F.smooth_l1_loss(strength[slot], target[slot])
        return {"loss_hier_strength": loss}

    def _indices_nonempty(self, indices):
        return bool(indices) and any(int(src.numel()) > 0 for src, _ in indices)

    def _filter_indices_by_assign(self, indices, assign, expert_action):
        """Keep Hungarian pairs whose source slot is assigned to one Expert."""
        if assign is None or not indices:
            return indices
        if assign.dim() == 1:
            assign = assign.unsqueeze(0)
        filtered = []
        for i, (src, tgt) in enumerate(indices):
            if int(src.numel()) == 0:
                filtered.append((src, tgt))
                continue
            src_idx = src.to(device=assign.device)
            keep = assign[i, src_idx] == int(expert_action)
            keep = keep.to(device=src.device)
            filtered.append((src[keep], tgt[keep.to(device=tgt.device)]))
        return filtered

    def loss_hier_independent(self, outputs, targets, indices, num_masks):
        """L_T+L_V+L_O with NONE Hungarian; same ce/mask/dice terms as L_seg."""
        losses = {}
        w_ce = float(self.weight_dict.get("loss_ce", 1.0))
        w_mask = float(self.weight_dict.get("loss_mask", 1.0))
        w_dice = float(self.weight_dict.get("loss_dice", 1.0))
        none_indices = self._hier_none_indices(outputs, targets, indices)
        self._hier_observed_gains(outputs, targets, indices)
        masks = outputs.get("pred_masks_experts") or [None] * N_CANDIDATE
        logits = outputs.get("pred_logits_experts") or [None] * N_CANDIDATE
        assign = outputs.get("pred_hier_assign")
        for k, name in enumerate(EXPERT_NAMES):
            key = f"loss_hier_ind_{name}"
            if key not in self.weight_dict:
                continue
            if k >= len(masks) or masks[k] is None or logits[k] is None:
                continue
            packed = {"pred_masks": masks[k], "pred_logits": logits[k]}
            use_indices = none_indices
            if assign is not None and bool((assign > 0).any()):
                use_indices = self._filter_indices_by_assign(
                    none_indices, assign, k + 1
                )
            if not self._indices_nonempty(use_indices):
                losses[key] = masks[k].sum() * 0.0 + logits[k].sum() * 0.0
                continue
            lab = self.loss_labels(packed, targets, use_indices, num_masks)
            msk = self.loss_masks(packed, targets, use_indices, num_masks)
            losses[key] = (
                w_ce * lab["loss_ce"] + w_mask * msk["loss_mask"] + w_dice * msk["loss_dice"]
            )
        return losses

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_masks):
        loss_map = {
            'labels': self.loss_labels,
            'masks': self.loss_masks,
        }
        assert loss in loss_map, f"do you really want to compute {loss} loss?"
        return loss_map[loss](outputs, targets, indices, num_masks)

    def forward(self, outputs, targets, matcher_outputs=None, ret_match_result=False):
        """This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
        """
        
        if matcher_outputs is None:
            outputs_without_aux = {k: v for k, v in outputs.items() if k != "aux_outputs"}
        else:
            outputs_without_aux = {k: v for k, v in matcher_outputs.items() if k != "aux_outputs"}

        # Retrieve the matching between the outputs of the last layer and the targets
        indices = self.matcher(outputs_without_aux, targets)
        # [per image indicates], per image indicates -> (pred inds, gt inds)

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        num_masks = sum(len(t["labels"]) for t in targets)
        num_masks = torch.as_tensor(
            [num_masks], dtype=torch.float, device=next(iter(outputs.values())).device
        )
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_masks)
        num_masks = torch.clamp(num_masks / get_world_size(), min=1).item()

        # Compute all the requested losses
        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_masks))
        if "loss_risk" in self.weight_dict:
            losses.update(self.loss_risk(outputs, targets, indices))
        if "loss_value" in self.weight_dict:
            losses.update(self.loss_value(outputs, targets, indices))
        if "loss_hier_gain" in self.weight_dict:
            losses.update(self.loss_hier_gain(outputs, targets, indices))
        if "loss_hier_joint" in self.weight_dict:
            losses.update(self.loss_hier_joint(outputs, targets, indices))
        if "loss_hier_action_risk" in self.weight_dict:
            losses.update(self.loss_hier_action_risk(outputs, targets, indices))
        if "loss_hier_decision" in self.weight_dict:
            losses.update(self.loss_hier_decision(outputs, targets, indices))
        if "loss_hier_strength" in self.weight_dict:
            losses.update(self.loss_hier_strength(outputs, targets, indices))
        if any(k.startswith("loss_hier_ind_") for k in self.weight_dict):
            losses.update(self.loss_hier_independent(outputs, targets, indices, num_masks))
        elif outputs.get("pred_masks_experts") and not any(
            k in self.weight_dict
            for k in ("loss_hier_gain", "loss_hier_decision", "loss_hier_strength")
        ):
            self._hier_observed_gains(outputs, targets, indices)
            
        
        # Contrastive losses between context-aware instance embeddings
        if 'pred_reid_embed' in outputs:
            ctx_loss = self.loss_ctxs(outputs['pred_reid_embed'], targets, indices, loss_name='loss_ctx')
            losses.update(ctx_loss)

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if "aux_outputs" in outputs:
            for i, aux_outputs in enumerate(outputs["aux_outputs"]):
                if matcher_outputs is None:
                    indices = self.matcher(aux_outputs, targets)
                for loss in self.losses:
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_masks)
                    l_dict = {k + f"_{i}": v for k, v in l_dict.items()}
                    losses.update(l_dict)
        if ret_match_result:
            return losses, indices
        return losses

    def __repr__(self):
        head = "Criterion " + self.__class__.__name__
        body = [
            "matcher: {}".format(self.matcher.__repr__(_repr_indent=8)),
            "losses: {}".format(self.losses),
            "weight_dict: {}".format(self.weight_dict),
            "num_classes: {}".format(self.num_classes),
            "eos_coef: {}".format(self.eos_coef),
            "num_points: {}".format(self.num_points),
            "oversample_ratio: {}".format(self.oversample_ratio),
            "importance_sample_ratio: {}".format(self.importance_sample_ratio),
        ]
        _repr_indent = 4
        lines = [head] + [" " * _repr_indent + line for line in body]
        return "\n".join(lines)