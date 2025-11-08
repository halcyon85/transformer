"""
实现英德翻译的训练流程，包括：
1. 数据加载和预处理
2. 模型初始化和优化器设置
3. 训练循环和损失计算
4. 模型保存和翻译样本生成

"""
import json
import os

import torch
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from torch.optim import AdamW
from torch.utils.data import DataLoader


from data_loader import TranslationDataset
from model import Transformer

from tqdm import tqdm

from utils import load_config, set_seed

set_seed(42)

# 绘制训练曲线
def plot_curves(train_losses, val_losses, save_path: str = 'results/train_val_curves.png'):
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # 损失曲线
    ax1.plot(train_losses, label='Train Loss', color='blue')
    ax1.plot(val_losses, label='Val Loss', color='red')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training & Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    train_ppls = np.exp(train_losses)  
    val_ppls = np.exp(val_losses) 

    # 困惑度曲线
    ax2.plot(train_ppls, label='Train PPL', color='blue')
    ax2.plot(val_ppls, label='Val PPL', color='red')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Perplexity')
    ax2.set_title('Training & Validation Perplexity')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 保存图片
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def collate_fn(batch):
    """
    批次数据整理函数
    
    调用TranslationDataset的静态方法进行批次数据整理，
    将不同长度的序列填充到相同长度。
    
    Args:
        batch: 批次数据列表
        
    Returns:
        tuple: 整理后的批次数据
    """
    return TranslationDataset.collate_fn(batch)


def main(config_path: str = 'configs/base.yaml'):
    """
    主训练函数
    
    执行完整的训练流程：
    1. 解析命令行参数
    2. 初始化数据集和数据加载器
    3. 创建模型和优化器
    4. 执行训练循环
    5. 保存模型和生成翻译样本
    """

    config = load_config(config_path)
    print("加载配置:", config)
    
    # 设备选择：优先使用GPU，否则使用CPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 加载训练集、验证集、测试集
    print("加载数据集...")
    train_dataset = TranslationDataset(
        config['data_dir'], config['spm_en'], config['spm_de'],
        split='train', max_examples=config['max_examples']
    )
    valid_dataset = TranslationDataset(
        config['data_dir'], config['spm_en'], config['spm_de'],
        split='dev', max_examples=config['max_examples']
    )
    test_dataset = TranslationDataset(
        config['data_dir'], config['spm_en'], config['spm_de'],
        split='test', max_examples=config['max_examples']
    )

    # 创建数据加载器
    train_dataloader = DataLoader(
        train_dataset, batch_size=config['batch_size'], shuffle=True, collate_fn=collate_fn
    )
    valid_dataloader = DataLoader(
        valid_dataset, batch_size=config['batch_size'], shuffle=False, collate_fn=collate_fn
    )

    # 获取词汇表大小
    src_vocab = train_dataset.sp_en.get_piece_size()  # 英语词汇表大小
    tgt_vocab = train_dataset.sp_de.get_piece_size()  # 德语词汇表大小
    
    print(f"英语词汇表大小: {src_vocab}")
    print(f"德语词汇表大小: {tgt_vocab}")
    print(f"训练样本数量: {len(train_dataset)}")
    print(f"验证样本数量: {len(valid_dataset)}")
    print(f"测试样本数量: {len(test_dataset)}")

    # 初始化模型
    print("初始化模型...")
    model = Transformer(
        src_vocab=train_dataset.sp_en.get_piece_size(),
        tgt_vocab=train_dataset.sp_de.get_piece_size(),
        d_model=config["d_model"],
        n_layers=config["n_layers"],
        n_heads=config["n_heads"],
        d_ff=config["d_ff"],
        dropout=config["dropout"]
    )
    model = model.to(device)
    
    # 初始化优化器和损失函数
    optimizer = AdamW(model.parameters(), lr=config['lr'], weight_decay=float(config['weight_decay']))
    criterion = torch.nn.CrossEntropyLoss(ignore_index=0)  # 忽略填充token的损失


    # 初始化损失记录
    train_losses = []
    valid_losses = []
 
    # 创建输出目录
    os.makedirs(config['results_dir'], exist_ok=True)

    print("开始训练...")
    best_valid_loss = float('inf')  # 记录最佳验证损失
    for epoch in range(config['epochs']):
        model.train()
        train_loss = 0.0  # 累加当前epoch的训练损失
        bar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{config['epochs']} (训练)")
        for src, tgt in bar:
            # 将数据移动到指定设备
            src = src.to(device)
            tgt = tgt.to(device)
            
            # Teacher Forcing: 输入tgt[:-1]，目标tgt[1:]
            # 这样可以让模型在训练时看到正确的历史信息
            inp = tgt[:, :-1]    # 输入：去掉最后一个token
            target = tgt[:, 1:]  # 目标：去掉第一个token
            
            # 前向传播
            out = model(src, inp)  # 输出形状: (batch_size, seq_len, vocab_size)
            
            # 计算损失
            out_flat = out.reshape(-1, out.size(-1))  # 展平为2D张量
            target_flat = target.reshape(-1)           # 展平为1D张量
            loss = criterion(out_flat, target_flat)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            
            # 梯度裁剪：防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
            # 更新参数
            optimizer.step()
            
            train_loss += loss.item()  # 累加当前epoch损失
            
            # 更新进度条
            bar.set_postfix({'train_loss': f'{loss.item():.4f}'})

        # 计算当前epoch的平均训练损失
        avg_train_loss = train_loss / len(train_dataloader)
        train_losses.append(avg_train_loss)

        # 验证阶段
        model.eval()
        valid_loss = 0.0
        with torch.no_grad():
            valid_bar = tqdm(valid_dataloader, desc=f"Epoch {epoch+1}/{config['epochs']} (验证)", disable=True)
            for src, tgt in valid_bar:
                src = src.to(device)
                tgt = tgt.to(device)
                inp = tgt[:, :-1]
                target = tgt[:, 1:]
                out = model(src, inp)
                out_flat = out.reshape(-1, out.size(-1))
                target_flat = target.reshape(-1)
                loss = criterion(out_flat, target_flat)
                valid_loss += loss.item()
                valid_bar.set_postfix({'valid_loss': f'{loss.item():.4f}'})

        avg_valid_loss = valid_loss / len(valid_dataloader)
        valid_losses.append(avg_valid_loss)
        # 打印当前epoch的损失 summary
        print(f'Epoch {epoch+1} : train_loss: {avg_train_loss:.4f} val_loss: {avg_valid_loss:.4f}')

        # 保存最佳模型
        if avg_valid_loss < best_valid_loss:
            best_valid_loss = avg_valid_loss
            torch.save(
                model.state_dict(),
                os.path.join(config['checkpoint_dir'], 'best_model.pt')
            )

    print("训练完成！")


    # 保存损失曲线和数据
    print("保存损失曲线和数据...")
    plot_curves(
        train_losses, 
        valid_losses, 
        os.path.join(config['curve_path'], 'train_val_curves.png')
    )
    # 保存损失数据为JSON（便于后续分析）
    with open(os.path.join(config['results_dir'], 'train_val_loss.json'), 'w', encoding='utf-8') as f:
        json.dump({
            'train_losses': train_losses,
            'valid_losses': valid_losses,
            'epochs': config['epochs']
        }, f, indent=2)

    # 生成翻译样本
    print("生成翻译样本...")
    model.eval()
    samples = []
    
    with torch.no_grad():
        # 对前200个样本进行翻译（或全部样本，取较小值）
        for i in range(min(200, len(test_dataset))):
            src_ids, tgt_ids = test_dataset[i]
            src = src_ids.unsqueeze(0).to(device)  # 添加批次维度
            
            # 贪心解码：逐步生成翻译
            ys = torch.tensor([1], dtype=torch.long).unsqueeze(0).to(device)  # 开始标记(BOS)
            
            for _ in range(80):  # 最大生成长度限制
                out = model(src, ys)
                prob = out[:, -1, :]  # 取最后一个位置的输出概率
                _, next_tok = prob.max(-1)  # 贪心选择概率最高的token
                ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)  # 添加到序列中
                
                # 如果生成结束标记，停止生成
                if next_tok.item() == 2:  # EOS标记
                    break
            
            # 解码为文本
            src_text = test_dataset.sp_en.DecodeIds(src_ids.tolist()[1:-1])  # 去掉BOS和EOS
            pred_text = test_dataset.sp_de.DecodeIds(ys.squeeze(0).tolist()[1:-1])
            tgt_text = test_dataset.sp_de.DecodeIds(tgt_ids.tolist()[1:-1])
            
            samples.append((src_text, pred_text, tgt_text))
    
    # 保存翻译样本到文件
    with open(os.path.join(config['results_dir'], 'sample_translations.txt'), 'w', encoding='utf-8') as f:
        for s, p, t in samples:
            f.write('SRC:\t' + s + '\n')    # 源语言
            f.write('PRE:\t' + p + '\n')   # 预测翻译
            f.write('TGT:\t' + t + '\n\n')  # 目标翻译
    print("翻译样本保存完成！")


if __name__ == '__main__':
    main()
