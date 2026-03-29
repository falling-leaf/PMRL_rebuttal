import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import os

# =========================
# ✅ 文件路径
# =========================
input_path = "./epsilon_samples/sample_139638877830208_1e83938cfe6f41cdba3a441e8b5b6967_iter0_inputs.pt"
output_path = "./epsilon_samples/sample_139638877830208_1e83938cfe6f41cdba3a441e8b5b6967_iter0_outputs.pt"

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
# ✅ 按数量级分组
# =========================
def get_scale_label(eps):
    exp = int(np.floor(np.log10(eps)))
    return f"1e{exp}"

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
def plot_tsne(data_2d, title, filename):
    plt.figure()

    for label in unique_labels:
        idx = [i for i, l in enumerate(labels) if l == label]
        plt.scatter(
            data_2d[idx, 0],
            data_2d[idx, 1],
            label=label
        )

    plt.legend()
    plt.title(title)
    plt.xlabel("TSNE-1")
    plt.ylabel("TSNE-2")
    plt.tight_layout()

    # ✅ 保存图片
    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path, dpi=300)

    print(f"Saved to: {save_path}")

    # 可选：显示
    # plt.show()

    plt.close()

# =========================
# ✅ 执行
# =========================
plot_tsne(inputs_2d, "t-SNE of Perturbed Inputs", "tsne_inputs.png")
plot_tsne(outputs_2d, "t-SNE of Perturbed Outputs", "tsne_outputs.png")