import torch
import torch.nn as nn
import torch.nn.functional as F
import copy

def pmrl_loss(
        embeddings_list, 
        tau_alignment=0.05, 
        tau_regularization=0.1, 
        lambda_reg=1.0
    ):
    if not isinstance(embeddings_list, list):
        raise ValueError("pmrl_loss expects a list of tensors.")
        
    processed_list = []
    for emb in embeddings_list:
        # 如果是三维且 batch_size 为 1 (MiniGPT-4 情况)
        if emb.dim() == 3 and emb.shape[0] == 1:
            # 去掉第一维，变为 [Seq, Hidden]
            emb = emb.squeeze(0)
        processed_list.append(emb)
    # 1. 堆叠
    Z = torch.stack(processed_list, dim=2).to(torch.float32)
    
    # 关键防 NaN 处理：添加极小噪声
    Z = Z + torch.randn_like(Z) * 1e-6 
    Z = F.normalize(Z, p=2, dim=1, eps=1e-6)

    try:
        # 使用更稳定的驱动
        U, S, Vh = torch.linalg.svd(Z, full_matrices=False)
    except RuntimeError:
        return torch.tensor(0.0, device=Z.device, requires_grad=True).to(Z.dtype)

    batch_size = Z.shape[0]
    
    # Alignment: 目标是让奇异值分布集中在第一维
    # 注意：S 的形状是 [Batch, K]，K 是采样数
    loss_alignment = F.cross_entropy(S / tau_alignment, torch.zeros(batch_size, dtype=torch.long, device=Z.device))

    # Regularization: 这里的 u1 是主成分，确保不同 sample 的主成分不同
    u1 = U[:, :, 0] 
    logits_reg = torch.matmul(u1, u1.T) / tau_regularization
    # 减去自身对齐的影响 (Mask diagonal)
    mask = torch.eye(batch_size, device=Z.device).bool()
    logits_reg.masked_fill_(mask, -1e9) 
    
    reg_targets = torch.arange(batch_size, dtype=torch.long, device=Z.device)
    loss_regularization = F.cross_entropy(logits_reg, reg_targets)

    return (loss_alignment + lambda_reg * loss_regularization)

def apply_lap_pmrl(edited_model, batch, config):
    """
    更正后的函数：使用 edited_model 确保梯度链连接到编辑器参数
    """
    # 确定输入和答案长度
    multimodal_inputs = batch["edit_outer_image"]
    labels = multimodal_inputs["labels"]
    
    # 计算答案 token 的长度 (labels 中非 -100 的部分)
    # 假设 batch size 为 1，如果是多 batch 需要取 max 或循环
    ans_token_len = (labels[0] != -100).sum().item()
    
    num_rephrase = getattr(config, 'num_rephrase', 2)
    rephrase_samples = []

    # 1. 获取基础 embedding（此时需要保留梯度，以便计算 LAP 的扰动方向）
    # 注意：edited_model 通常是经过包装的模型，其内部结构应与原模型一致
    inputs_embeds, attention_mask, targets = edited_model.model.image_encoding(multimodal_inputs)
    
    # 创建副本用于计算扰动方向的梯度
    embeds_for_grad = inputs_embeds.clone().requires_grad_(True)

    # 2. 计算 LAP 扰动所需的临时梯度 (J_LM)
    # 使用 edited_model 进行前向
    outputs, _ = edited_model.model.LLM_forward(embeds_for_grad, attention_mask, targets)
    
    logits = outputs.logits
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = targets[..., 1:].contiguous()

    # 截取答案部分的 logits 和 labels 用于计算 LM Loss
    flat_logits = shift_logits.view(-1, shift_logits.size(-1))
    flat_labels = shift_labels.view(-1)
    
    # 只取答案对应位置
    ans_logits = flat_logits[-ans_token_len:, :]
    ans_labels = flat_labels[-ans_token_len:]

    loss_fct_inner = nn.CrossEntropyLoss(reduction='sum')
    J_LM = loss_fct_inner(ans_logits, ans_labels)

    # 3. 反向传播获取对输入的梯度
    grad_full = torch.autograd.grad(
        outputs=J_LM,
        inputs=embeds_for_grad,
        retain_graph=False,
        only_inputs=True,
        allow_unused=True
    )[0]

    if grad_full is None:
        # 如果没有梯度，可能输入输出没连上，返回 0
        return torch.tensor(0.0, device=inputs_embeds.device, requires_grad=True)

    # 根据配置截取梯度部分
    if getattr(config, 'using_imageembedding', False):
        grad_base = grad_full[:, :32, :]
    else:
        grad_base = grad_full[:, :-ans_token_len, :]
    
    epsilon = getattr(config, 'lap_epsilon', 1e-3)

    # 4. 生成扰动样本并前向传播
    # 注意：这里必须保持 edited_model 的前向传播是可导的
    for i in range(num_rephrase):
        # 计算扰动方向 delta
        grad_norm = torch.norm(grad_base, dim=-1, keepdim=True) + 1e-8
        delta = (grad_base / grad_norm) * epsilon
        
        # 应用扰动（对 inputs_embeds 进行偏移）
        if getattr(config, 'using_imageembedding', False):
            noisy_img_part = inputs_embeds[:, :32, :] + delta
            txt_part = inputs_embeds[:, 32:, :]
        else:
            noisy_img_part = inputs_embeds[:, :-ans_token_len, :] + delta
            txt_part = inputs_embeds[:, -ans_token_len:, :]
            
        perturbed_inputs_embeds = torch.cat([noisy_img_part, txt_part], dim=1)
        
        # 使用 edited_model 进行前向传播，收集 hidden_states
        # 确保 LLM_forward 内部没有关闭梯度或 detach
        p_outputs, _ = edited_model.model.LLM_forward(perturbed_inputs_embeds, attention_mask, targets)
        
        # 取最后一层隐状态的均值作为表征
        # Shape: [Batch, Hidden]
        p_hidden = p_outputs.hidden_states[-1].mean(dim=1)
        rephrase_samples.append(p_hidden)

    # 5. 获取原始（未扰动）的输出作为 Anchor
    base_outputs, _ = edited_model.model.LLM_forward(inputs_embeds, attention_mask, targets)
    base_hidden = base_outputs.hidden_states[-1].mean(dim=1)
    rephrase_samples.append(base_hidden)

    # 6. 计算 PMRL Loss
    pmrl_l = pmrl_loss(
        rephrase_samples, 
        tau_alignment=getattr(config, 'pmrl_tau_alignment', 4.0), 
        tau_regularization=getattr(config, 'pmrl_tau_regularization', 0.1)
    )
    
    return pmrl_l * getattr(config, 'pmrl_scale', 8.0)