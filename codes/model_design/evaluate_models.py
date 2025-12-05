import os
import torch
import torch.nn as nn
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib import colors
from torch.utils.data import DataLoader
from tqdm import tqdm

# 引入项目模块
from lstm_cnn_model import LSTMCNN, SimpleViT
from train_lstm_cnn_model import RadarLazyDataset, CONFIG

# ================= 1. 评估配置 (控制中心) =================
EVAL_CONFIG = {
    # 模型路径字典
    'model_paths': {
        'lstm_cnn': './checkpoints/best_lstm_cnn_model.pth',
        'vit': './checkpoints/best_vit_model.pth'
    },
    'output_dir': './eval_results',
    
    # === 模式选择 ===
    # 模式 A [专家模式]: 填入特定 ID (例如台风日期的序列ID)，用于研究特定天气
    # 示例: 'fixed_indices': [1024, 556, 8848], 
    'fixed_indices': [150,10272,14633,14642,139],  
    
    # 模式 B [随机模式]: 如果上面的列表为空 []，则随机抽取 num_samples 个样本
    'num_samples': 5,
    
    # === 可视化参数 ===
    'gif_fps': 4,              # 动图帧率
    'threshold': 0.05,         # 显示阈值 (0.0-1.0), 低于此值的回波设为透明
    'dpi': 150                 # 静态图清晰度
}

# 创建输出目录
os.makedirs(EVAL_CONFIG['output_dir'], exist_ok=True)

# ================= 2. 颜色映射工具 =================
def get_radar_cmap():
    """
    定义符合气象雷达习惯的颜色表 (透明->蓝->绿->黄->红->紫)
    """
    # 获取 jet 颜色表
    cmap = plt.get_cmap('jet').copy()
    # 将小于阈值(vmin)的部分设置为白色/透明，模拟雷达图背景
    cmap.set_under('white', alpha=1.0)
    return cmap

# ================= 3. 模型加载与兼容性处理 =================
def load_model(model_type, model_path):
    device = torch.device(CONFIG['device'])
    print(f"Loading {model_type} from {model_path} ...")
    
    # 1. 初始化模型架构
    if model_type == 'lstm_cnn':
        model = LSTMCNN(
            input_channels=1,
            encoder_dims=[8, 16, 32],
            convlstm_dims=[32],
            decoder_dims=[32, 16, 8],
            kernel_size=(3, 3)
        )
    elif model_type == 'vit':
        model = SimpleViT(
            img_size=CONFIG['img_size'][0],
            patch_size=16,
            in_channels=1,
            embed_dim=CONFIG.get('vit_embed_dim', 256), # 优先读取配置
            num_heads=CONFIG.get('vit_num_heads', 4),
            depth=CONFIG.get('vit_depth', 3),
            out_channels=1,
            dropout=0.1
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # 2. 加载权重 (处理可能的 key 不匹配问题)
    state_dict = torch.load(model_path, map_location=device)
    
    try:
        # 尝试严格加载
        model.load_state_dict(state_dict)
    except RuntimeError as e:
        print(f"注意: 严格加载失败，尝试模糊匹配加载... ({str(e)[:50]}...)")
        
        # 获取当前模型的状态字典
        model_state = model.state_dict()
        new_state_dict = model_state.copy()
        
        # 智能匹配权重
        for key, value in state_dict.items():
            # 情况 A: 键名完全一致且形状一致 -> 直接加载
            if key in new_state_dict and value.shape == new_state_dict[key].shape:
                new_state_dict[key] = value
                
            # 情况 B: ViT Patch Embed 层的特殊处理 (单卷积 -> 双卷积)
            elif key == 'patch_embed.proj.weight' and 'patch_embed.0.weight' in new_state_dict:
                target_shape = new_state_dict['patch_embed.0.weight'].shape
                if value.shape != target_shape:
                    # 扩展通道以匹配
                    if value.shape[1] != target_shape[1]:
                        value = value.repeat(1, target_shape[1], 1, 1) / target_shape[1]
                new_state_dict['patch_embed.0.weight'] = value
                
            elif key == 'patch_embed.proj.bias' and 'patch_embed.0.bias' in new_state_dict:
                new_state_dict['patch_embed.0.bias'] = value
                
            # 情况 C: 位置编码形状不匹配 (直接截断或填充)
            elif key == 'pos_embed' and key in new_state_dict:
                target_shape = new_state_dict[key].shape
                if value.shape != target_shape:
                    print(f"  Resizing pos_embed: {value.shape} -> {target_shape}")
                    new_pos = torch.zeros_like(new_state_dict[key])
                    # 复制能匹配的部分
                    dims = min(len(value.shape), len(target_shape))
                    slices = tuple(slice(0, min(value.shape[i], target_shape[i])) for i in range(dims))
                    new_pos[slices] = value[slices]
                    new_state_dict[key] = new_pos
                else:
                    new_state_dict[key] = value

        model.load_state_dict(new_state_dict, strict=False)
        print("  -> 模糊匹配加载完成。")
    
    model.to(device)
    # === 关键：强制设置为评估模式 ===
    model.eval()
    return model

# ================= 4. 核心评估循环 =================
def evaluate_model(model, data_loader, model_type, device):
    """
    运行推理，计算 Loss，并收集结果用于绘图
    """
    criterion = torch.nn.MSELoss()
    total_loss = 0.0
    all_inputs, all_preds, all_targets = [], [], []
    
    # === 关键：确保不计算梯度 ===
    with torch.no_grad():
        for inputs, targets in tqdm(data_loader, desc=f"Evaluating {model_type}"):
            inputs, targets = inputs.to(device), targets.to(device)
            
            # 预测 (SimpleViT 需要传入 future_frames)
            if model_type == 'vit':
                outputs = model(inputs, future_frames=CONFIG['target_len'])
            else:
                outputs = model(inputs, future_frames=CONFIG['target_len'])
            
            # 计算 Loss
            loss = criterion(outputs, targets)
            total_loss += loss.item() * inputs.size(0)
            
            # 收集数据 (转回 CPU numpy)
            all_inputs.append(inputs.cpu().numpy())
            all_preds.append(outputs.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
    
    # 计算平均 Loss
    avg_loss = total_loss / len(data_loader.dataset)
    
    # 拼接所有 Batch
    return avg_loss, np.concatenate(all_inputs), np.concatenate(all_preds), np.concatenate(all_targets)

# ================= 5. 高级可视化函数 =================
def save_static_comparison(inputs, preds, targets, sample_idx, model_type, save_dir):
    """
    生成高清静态对比图：Input(过去) -> Target(真实) vs Pred(预测)
    """
    seq_len_in = inputs.shape[0]
    seq_len_out = preds.shape[0]
    
    # 选取关键帧: 输入最后3帧 + 输出的 起始/中间/结束 帧
    in_indices = [seq_len_in-3, seq_len_in-2, seq_len_in-1]
    out_indices = [0, seq_len_out//2, seq_len_out-1]
    
    total_cols = len(in_indices) + len(out_indices)
    
    # 创建画布
    fig, axes = plt.subplots(2, total_cols, figsize=(total_cols * 2.5, 5.5), constrained_layout=True)
    
    # 设置颜色映射和归一化
    cmap = get_radar_cmap()
    norm = colors.Normalize(vmin=EVAL_CONFIG['threshold'], vmax=1.0)
    
    # --- 第一行: Input + Target ---
    for i, idx in enumerate(in_indices):
        ax = axes[0, i]
        im = ax.imshow(inputs[idx], cmap=cmap, norm=norm, origin='upper', interpolation='nearest')
        ax.set_title(f"In t-{seq_len_in-idx}", fontsize=9)
        ax.axis('off')
        
    for i, idx in enumerate(out_indices):
        ax = axes[0, len(in_indices) + i]
        im = ax.imshow(targets[idx], cmap=cmap, norm=norm, origin='upper', interpolation='nearest')
        ax.set_title(f"True t+{idx+1}", fontsize=9, color='green')
        ax.axis('off')

    # --- 第二行: Input(留白) + Prediction ---
    # 左侧留白
    for i in range(len(in_indices)):
        axes[1, i].axis('off')
        if i == len(in_indices) - 1:
            axes[1, i].text(0.9, 0.5, "Prediction \nStarts ->", ha='right', va='center', fontsize=10)

    for i, idx in enumerate(out_indices):
        ax = axes[1, len(in_indices) + i]
        im = ax.imshow(preds[idx], cmap=cmap, norm=norm, origin='upper', interpolation='nearest')
        ax.set_title(f"Pred t+{idx+1}", fontsize=9, color='red')
        ax.axis('off')
        
    # 添加色标
    cbar = fig.colorbar(im, ax=axes[:, :], location='right', shrink=0.6)
    cbar.set_label('Reflectivity (Normalized)')
    
    plt.suptitle(f"Model: {model_type} | Sample ID: {sample_idx}", fontsize=12)
    save_path = os.path.join(save_dir, f"{model_type}_static_compare.png")
    plt.savefig(save_path, dpi=EVAL_CONFIG['dpi'])
    plt.close()

def create_color_gif(inputs, preds, targets, sample_idx, model_type, save_dir):
    """
    生成左右对比的 GIF 动图
    """
    save_path = os.path.join(save_dir, f"{model_type}_dynamic.gif")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    fig.tight_layout(rect=[0, 0.05, 1, 0.95]) # 为标题留出空间
    
    cmap = get_radar_cmap()
    norm = colors.Normalize(vmin=EVAL_CONFIG['threshold'], vmax=1.0)
    
    # 初始化空白图
    im1 = ax1.imshow(np.zeros_like(targets[0]), cmap=cmap, norm=norm, origin='upper')
    im2 = ax2.imshow(np.zeros_like(preds[0]), cmap=cmap, norm=norm, origin='upper')
    
    ax1.axis('off')
    ax2.axis('off')
    
    # 添加色标
    cbar = fig.colorbar(im1, ax=[ax1, ax2], location='bottom', fraction=0.05, pad=0.05)
    cbar.set_label('Radar Echo Intensity')

    # 准备帧数据：显示 Input的最后5帧作为上下文 + 所有的 Output帧
    context_frames = 5
    total_frames = context_frames + len(targets)
    
    def update(frame_idx):
        if frame_idx < context_frames:
            # 输入阶段 (显示过去)
            idx = len(inputs) - context_frames + frame_idx
            data = inputs[idx]
            
            im1.set_array(data)
            im2.set_array(data) # 预测窗口也显示输入，表示"观察期"
            
            title = f"Observation Phase (Past t-{context_frames - frame_idx})"
            fig.suptitle(f"{title} | Sample {sample_idx}", fontsize=14)
            ax1.set_title("Input Sequence")
            ax2.set_title("Input Sequence")
            
        else:
            # 预测阶段 (显示未来)
            idx = frame_idx - context_frames
            target_data = targets[idx]
            pred_data = preds[idx]
            
            im1.set_array(target_data)
            im2.set_array(pred_data)
            
            title = f"Forecast Phase (Future t+{idx+1})"
            fig.suptitle(f"{title} | Sample {sample_idx}", fontsize=14)
            ax1.set_title("Ground Truth (Target)", color='green', fontweight='bold')
            ax2.set_title(f"{model_type} Prediction", color='red', fontweight='bold')
            
        return [im1, im2]

    ani = animation.FuncAnimation(fig, update, frames=total_frames, interval=250, blit=False)
    ani.save(save_path, writer='pillow', fps=EVAL_CONFIG['gif_fps'])
    plt.close()
    print(f"  -> GIF Saved: {save_path}")

# ================= 6. 主程序入口 =================
def main():
    device = torch.device(CONFIG['device'])
    print(f"=== 模型评估开始 (Device: {device}) ===")
    
    # 1. 加载数据集索引
    print("Loading Dataset Index...")
    full_dataset = RadarLazyDataset(CONFIG['images_dir'], CONFIG['list_file'])
    total_len = len(full_dataset)
    
    # 2. 确定评估样本 ID
    if len(EVAL_CONFIG['fixed_indices']) > 0:
        print(f"【Mode: Custom】使用指定的固定样本 ID")
        indices = EVAL_CONFIG['fixed_indices']
        # 简单的边界检查
        valid_indices = [i for i in indices if i < total_len]
        if len(valid_indices) < len(indices):
            print(f"Warning: Ignored {len(indices)-len(valid_indices)} indices out of range.")
        indices = valid_indices
    else:
        print(f"【Mode: Random】随机抽取 {EVAL_CONFIG['num_samples']} 个样本")
        indices = np.random.choice(total_len, EVAL_CONFIG['num_samples'], replace=False)
    
    print(f"Target Indices: {indices}")
    
    # 3. 创建测试 DataLoader
    # 使用 Subset 提取特定样本，并设置 shuffle=False 保证顺序一致
    test_dataset = torch.utils.data.Subset(full_dataset, indices)
    test_loader = DataLoader(test_dataset, batch_size=CONFIG['batch_size'], shuffle=False)
    
    # 4. 依次评估所有模型
    results_summary = {}
    
    for model_type, model_path in EVAL_CONFIG['model_paths'].items():
        if not os.path.exists(model_path):
            print(f"\nSkip {model_type}: File not found ({model_path})")
            continue
            
        print(f"\n>>> Processing Model: {model_type} <<<")
        
        # A. 加载模型 (自动进入 eval 模式)
        model = load_model(model_type, model_path)
        
        # B. 推理
        # 注意: returns are batched arrays [N, Seq, 1, H, W]
        avg_loss, in_seqs, pred_seqs, target_seqs = evaluate_model(model, test_loader, model_type, device)
        results_summary[model_type] = avg_loss
        
        print(f"  MSE Loss: {avg_loss:.6f}")
        
        # C. 逐样本可视化
        # 移除 Channel 维度: [N, Seq, 1, H, W] -> [N, Seq, H, W]
        in_seqs = in_seqs.squeeze(2)
        pred_seqs = pred_seqs.squeeze(2)
        target_seqs = target_seqs.squeeze(2)
        
        for i, original_idx in enumerate(indices):
            # i 是 batch 中的索引, original_idx 是数据集中的真实 ID
            sample_dir = os.path.join(EVAL_CONFIG['output_dir'], f"sample_{original_idx}")
            os.makedirs(sample_dir, exist_ok=True)
            
            print(f"  Visualizing Sample {original_idx} ...")
            
            # 生成静态图
            save_static_comparison(in_seqs[i], pred_seqs[i], target_seqs[i], 
                                 original_idx, model_type, sample_dir)
            # 生成 GIF
            create_color_gif(in_seqs[i], pred_seqs[i], target_seqs[i], 
                           original_idx, model_type, sample_dir)

    # 5. 打印最终报告
    print("\n================== 评估报告 ==================")
    for m, l in results_summary.items():
        print(f"Model: {m:<15} | Avg MSE Loss: {l:.6f}")
    
    if len(results_summary) > 0:
        best_model = min(results_summary, key=results_summary.get)
        print(f"\n🏆 Winner: {best_model}")
    print("==============================================")

if __name__ == "__main__":
    main()