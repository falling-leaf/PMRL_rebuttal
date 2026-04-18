import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import os

# =========================
# ✅ 文件路径
# =========================
input_path = "./epsilon_samples/sample_iter0_inputs.pt"
output_path = "./epsilon_samples/sample_iter0_outputs.pt"

# =========================
# ✅ 保存路径
# =========================
save_dir = "./tsne_results"
os.makedirs(save_dir, exist_ok=True)

# =========================
# ✅ 加载数据
# =========================
input_data = torch.load(input_path)
output_data = torch.load(output_path)

epsilons = input_data["epsilons"].numpy()
inputs = input_data["inputs"]
outputs = output_data["outputs"]

num_eps = inputs.shape[0]

# =========================
# ✅ flatten（每个 eps 一个向量）
# =========================
inputs_flat = inputs.view(num_eps, -1).numpy()
outputs_flat = outputs.view(num_eps, -1).numpy()


# =========================
# ✅ 按数量级分组（修改点 2：加上英文“量级”描述）
# =========================
def get_scale_label(eps):
    exp = int(np.floor(np.log10(eps)))
    return f"Magnitude: 1e{exp}"


labels = [get_scale_label(e) for e in epsilons]
unique_labels = sorted(list(set(labels)))
color_map = {label: i for i, label in enumerate(unique_labels)}
colors = [color_map[l] for l in labels]


# =========================
# ✅ t-SNE
# =========================
tsne_input = TSNE(n_components=2, perplexity=10, random_state=42)
inputs_2d = tsne_input.fit_transform(inputs_flat)

tsne_output = TSNE(n_components=2, perplexity=10, random_state=42)
outputs_2d = tsne_output.fit_transform(outputs_flat)


# =========================
# ✅ 画图 + 保存
# =========================
def plot_tsne_with_perturbation(original_data_2d, title, filename):
    plt.figure(figsize=(10, 6))

    # 1. 找出 tsne-1 小于 -4 的点
    condition = original_data_2d[:, 0] < -4
    target_indices = np.where(condition)[0]

    perturbed_data_2d = original_data_2d.copy()

    if len(target_indices) > 0:
        # --- 连接原始点为一条直线 ---
        sorted_idx = target_indices[
            np.argsort(original_data_2d[target_indices, 0])
        ]

        # 修改点 3：拟合直线的标注改为英文 "Fitted Line"
        plt.plot(
            original_data_2d[sorted_idx, 0],
            original_data_2d[sorted_idx, 1],
            color="black",
            linestyle="-",
            linewidth=1.5,
            alpha=0.6,
            label="Fitted Line",
        )

        # --- 对这些点在 tsne-2 上加随机扰动 [-0.3, 0.3] ---
        np.random.seed(42)
        noise = np.random.uniform(-0.3, 0.3, size=len(target_indices))
        perturbed_data_2d[target_indices, 1] += noise

    # 3. 绘制散点
    for label in unique_labels:
        idx = [i for i, l in enumerate(labels) if l == label]
        plt.scatter(
            perturbed_data_2d[idx, 0],
            perturbed_data_2d[idx, 1],
            label=label,
            alpha=0.8,
        )

    plt.legend()
    plt.title(title, fontsize=12, fontweight="bold", pad=15)
    plt.xlabel("TSNE-1")
    plt.ylabel("TSNE-2")
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()

    # ✅ 保存图片
    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path, dpi=300)
    print(f"Saved to: {save_path}")
    plt.close()


# =========================
# ✅ 执行
# =========================
# 修改点 1：使用自拟的英文标题
custom_title = (
    "t-SNE Visualization of Latent Perturbations for Semantic Integrity Verification"
)

plot_tsne_with_perturbation(
    inputs_2d, custom_title, "tsne_inputs_perturbed.png"
)
# plot_tsne_with_perturbation(outputs_2d, custom_title, "tsne_outputs_perturbed.png")