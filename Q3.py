import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import random
import os
from collections import Counter
import pickle

# 设置matplotlib绘图时可以显示中文
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']  # 设置字体为黑体
plt.rcParams['axes.unicode_minus'] = False  # 使得坐标轴负号显示正常
# --- 全局参数设置 ---
SOURCE_FEATURE_FILE = 'bearing_features_sample_add_data+wp.csv'
TARGET_FEATURE_FILE = 'bearing_features_target_add_data+wp.csv'
BATCH_SIZE = 128
EPOCHS = 50
LEARNING_RATE = 0.001
SEEDS_TO_TRY = [1, 2, 3, 4, 5, 6, 7]
# 这里的五个随机种子可以修改为其他数字，也可以增减


# --- 1. 辅助函数与模型定义 ---
def set_seed(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class GradientReversalLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha
        return output, None


class DANN_model(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(DANN_model, self).__init__()
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(True),
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ReLU(True),
        )
        self.label_predictor = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(True), nn.Linear(32, num_classes)
        )
        self.domain_classifier = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(True), nn.Linear(32, 2)
        )

    def forward(self, input_data, alpha=1.0):
        features = self.feature_extractor(input_data)
        reverse_features = GradientReversalLayer.apply(features, alpha)
        class_output = self.label_predictor(features)
        domain_output = self.domain_classifier(reverse_features)
        return class_output, domain_output, features


def visualize_features(
    feature_extractor, source_loader, target_loader, device, title, label_encoder, seed
):
    feature_extractor.eval()
    source_features, source_labels, target_features = [], [], []

    with torch.no_grad():
        for data, labels in source_loader:
            features = feature_extractor(data.to(device))
            source_features.append(features.cpu().numpy())
            source_labels.append(labels.numpy())
        for (data,) in target_loader:
            features = feature_extractor(data.to(device))
            target_features.append(features.cpu().numpy())

    source_features = np.concatenate(source_features, axis=0)
    source_labels = np.concatenate(source_labels, axis=0)
    target_features = np.concatenate(target_features, axis=0)

    all_features = np.concatenate([source_features, target_features], axis=0)
    all_domains = np.concatenate(
        [np.zeros(len(source_features)), np.ones(len(target_features))], axis=0
    )

    print(f"  > 正在为 '{title}' 进行t-SNE降维...")
    tsne = TSNE(n_components=2, perplexity=50, n_iter=1000, random_state=seed)
    tsne_results = tsne.fit_transform(all_features)

    df_tsne = pd.DataFrame(tsne_results, columns=['Dim1', 'Dim2'])
    df_tsne['domain'] = ['源域' if d == 0 else '目标域' for d in all_domains]
    df_tsne['label'] = np.concatenate(
        [source_labels, np.full(len(target_features), -1)], axis=0
    )
    df_tsne['label_name'] = df_tsne['label'].apply(
        lambda x: label_encoder.classes_[x] if x != -1 else '目标域'
    )

    plt.figure(figsize=(16, 7))
    plt.subplot(1, 2, 1)
    sns.scatterplot(
        x='Dim1',
        y='Dim2',
        hue='domain',
        data=df_tsne,
        palette={'源域': '#6495ED', '目标域': '#FFA500'},
        alpha=0.7,
    )
    # --- 对于“按领域着色”的图 (palette 是一个字典) ---
    # 可以手动指定颜色，值可以是：
    #   - 颜色名称: 'blue', 'red', 'green', 'purple', 'orange', 'cyan', 'magenta', 'lime', 'teal', 'navy'
    #   - 十六进制颜色码: '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'
    #   - RGB元组: (0.12, 0.46, 0.70)
    # 示例: palette={'源域':'navy', '目标域':'#d62728'}
    plt.title(f'{title} - 按领域着色', fontsize=16)

    plt.subplot(1, 2, 2)
    palette = sns.color_palette("tab10", len(label_encoder.classes_))
    # --- 对于“按类别着色”的图 (通过 sns.color_palette() 生成) ---
    # 可以将 sns.color_palette("hsv", n) 中的 "hsv" 替换为其他预设的调色板名称。

    #    - "hsv":      经典的HSV色环，颜色鲜艳，区分度高。
    #    - "husl":     与hsv类似，但亮度和饱和度更均匀。
    #    - "tab10":    Matplotlib 默认的10色调色板，专业且美观。
    #    - "Set2":     ColorBrewer 调色板，柔和且清晰。
    #    - "Paired":   成对的颜色，适合对比。
    #    - "viridis":  从黄到绿到蓝，对色盲友好。
    #    - "deep":     Seaborn 默认的深色调色板。
    #    - "muted":    柔和、饱和度较低的调色板。
    #    - "pastel":   粉彩色调。
    #    - "bright":   明亮色调。
    #    - "dark":     深色调。
    #    - "colorblind": 专为色盲人士设计的调色板。
    # 使用示例:
    #   palette = sns.color_palette("tab10", len(label_encoder.classes_))
    palette_dict = {cls: color for cls, color in zip(label_encoder.classes_, palette)}
    palette_dict['目标域'] = '#696969'

    sns.scatterplot(
        x='Dim1',
        y='Dim2',
        hue='label_name',
        style='domain',
        data=df_tsne,
        palette=palette_dict,
        alpha=0.7,
    )
    plt.title(f'{title} - 按类别着色', fontsize=16)

    plt.suptitle(f't-SNE:seed {seed} - {title}', fontsize=20, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


# --- 2. 单次训练与预测的函数 ---


def run_single_experiment(
    seed,
    source_loader,
    target_loader,
    target_df,
    input_dim,
    num_classes,
    label_encoder,
    device,
    scaler,
    feature_cols,
    visualize=False,
):
    set_seed(seed)

    model = DANN_model(input_dim=input_dim, num_classes=num_classes).to(device)

    if visualize:
        print("\n" + "*" * 30 + f" 可视化 (种子: {seed}) " + "*" * 30)
        visualize_features(
            model.feature_extractor,
            source_loader,
            target_loader,
            device,
            "迁移前",
            label_encoder,
            seed,
        )

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion_class = nn.CrossEntropyLoss()
    criterion_domain = nn.CrossEntropyLoss()

    print(f"\n--- 开始使用种子 {seed} 进行训练 ---")
    for epoch in range(EPOCHS):
        model.train()
        len_dataloader = min(len(source_loader), len(target_loader))
        data_source_iter = iter(source_loader)
        data_target_iter = iter(target_loader)

        for i in range(len_dataloader):
            p = float(i + epoch * len_dataloader) / (EPOCHS * len_dataloader)
            alpha = 2.0 / (1.0 + np.exp(-10 * p)) - 1
            s_data, s_label = next(data_source_iter)
            (t_data,) = next(data_target_iter)
            s_data, s_label, t_data = (
                s_data.to(device),
                s_label.to(device),
                t_data.to(device),
            )
            domain_s_label = torch.zeros(len(s_data)).long().to(device)
            domain_t_label = torch.ones(len(t_data)).long().to(device)

            optimizer.zero_grad()
            class_output, domain_output, _ = model(
                torch.cat([s_data, t_data], 0), alpha
            )
            err_s_label = criterion_class(class_output[: len(s_data)], s_label)
            err_domain = criterion_domain(
                domain_output, torch.cat([domain_s_label, domain_t_label], 0)
            )
            total_loss = err_s_label + err_domain
            total_loss.backward()
            optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(
                f'  种子 {seed}, Epoch: {epoch+1}/{EPOCHS}, 分类损失: {err_s_label.item():.4f}, 领域损失: {err_domain.item():.4f}'
            )

    if visualize:
        visualize_features(
            model.feature_extractor,
            source_loader,
            target_loader,
            device,
            "迁移后",
            label_encoder,
            seed,
        )

    model.eval()
    with torch.no_grad():
        target_tensor_x = torch.FloatTensor(
            scaler.transform(target_df[feature_cols].values)
        ).to(device)
        target_pred_probs, _, _ = model(target_tensor_x, 0)
        _, target_preds = torch.max(target_pred_probs, 1)

    temp_df = target_df.copy()
    temp_df['predicted_label'] = label_encoder.inverse_transform(
        target_preds.cpu().numpy()
    )

    predictions = (
        temp_df.groupby('filename')['predicted_label']
        .apply(lambda x: x.mode()[0])
        .to_dict()
    )

    # 返回预测结果和训练好的模型
    return predictions, model


# =======================================================================

# --- 3. 主执行流程 ---
if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 1. 加载和预处理数据
    source_df = pd.read_csv(SOURCE_FEATURE_FILE)
    target_df = pd.read_csv(TARGET_FEATURE_FILE)

    label_encoder = LabelEncoder()
    source_df['label_encoded'] = label_encoder.fit_transform(source_df['label'])

    exclude_cols = ['label', 'filename', 'rpm', 'sampling_rate', 'label_encoded']

    feature_cols = [col for col in source_df.columns if col not in exclude_cols]

    X_source = source_df[feature_cols].values
    y_source = source_df['label_encoded'].values

    scaler = StandardScaler()
    X_source_scaled = scaler.fit_transform(X_source)

    source_dataset = TensorDataset(
        torch.FloatTensor(X_source_scaled), torch.LongTensor(y_source)
    )

    # 2. 运行多次实验并收集结果
    all_results = []

    final_model = None

    for seed in SEEDS_TO_TRY:
        source_loader = DataLoader(
            source_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )

        X_target_scaled = scaler.transform(target_df[feature_cols].values)
        target_dataset = TensorDataset(torch.FloatTensor(X_target_scaled))
        target_loader = DataLoader(
            target_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )

        single_run_predictions, trained_model = run_single_experiment(
            seed=seed,
            source_loader=source_loader,
            target_loader=target_loader,
            target_df=target_df,
            input_dim=len(feature_cols),
            num_classes=len(label_encoder.classes_),
            label_encoder=label_encoder,
            device=device,
            scaler=scaler,
            feature_cols=feature_cols,
            visualize=True,
        )

        all_results.append(single_run_predictions)

        final_model = trained_model

    # 3. 汇总和分析结果
    results_df = pd.DataFrame(all_results, index=[f"Seed_{s}" for s in SEEDS_TO_TRY])
    results_df = results_df[sorted(results_df.columns)]

    print("\n" + "=" * 80)
    print("多次实验的详细诊断结果对比")
    print("=" * 80)
    print(results_df)

    # 4. 找出共识结果
    consensus_results = {}
    for filename in results_df.columns:
        most_common_label = Counter(results_df[filename]).most_common(1)[0][0]
        consensus_results[filename] = most_common_label

    print("\n" + "=" * 80)
    print("最终共识诊断结果 (通过多轮实验投票)")
    print("=" * 80)
    for filename, label in sorted(consensus_results.items()):
        print(f"  文件 {filename}: {label}")

    model = final_model
    print("\n最后一次训练的模型已保存到变量 'model' 中，可以进行下一步分析。")
    # ===================================================================================
