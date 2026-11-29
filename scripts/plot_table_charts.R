# 论文数据表格 → 顶会风格图表（6 张）
# 输出：论文撰写/灵感画图/数据表格/*.png
# 运行：conda run -n rshape Rscript scripts/plot_table_charts.R

library(ggplot2)
library(dplyr)
library(tidyr)
library(viridis)

out_dir <- "论文撰写/灵感画图/数据表格"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

theme_pub <- theme_minimal(base_size = 16) +
  theme(
    panel.grid.minor = element_blank(),
    panel.grid.major = element_line(color = "grey90", linewidth = 0.3),
    plot.background = element_rect(fill = "white", color = NA),
    panel.background = element_rect(fill = "white", color = NA),
    plot.margin = margin(8, 16, 8, 8),
    legend.key.size = unit(0.5, "cm")
  )

mcol <- c(
  "FedAvg" = "#7b8494", "FedProx" = "#5d6570",
  "FedBYOL" = "#3fb950", "FedU2" = "#bc8cff",
  "Orchestra" = "#f85149", "FedCSL" = "#30363d",
  "Spilter-m1" = "#f0d087", "Spilter-m2" = "#e3b341", "Spilter-m4" = "#b8860b"
)

alphas <- c("0.05", "0.1", "0.3", "0.5", "1.0", "10.0")

# ═══════ 数据（取自论文表格） ═══════
har_mat <- data.frame(
  method = rep(c("FedAvg","FedProx","FedBYOL","FedU2","Orchestra","FedCSL",
                 "Spilter-m1","Spilter-m2","Spilter-m4"), each = 6),
  alpha = rep(alphas, 9),
  acc = c(0.9332,0.9370,0.9338,0.9462,0.9445,0.9484,
          0.9472,0.9399,0.9346,0.9384,0.9398,0.9458,
          0.9268,0.9285,0.9336,0.9284,0.9331,0.9267,
          0.9252,0.9240,0.9307,0.9286,0.9317,0.9327,
          0.9344,0.9336,0.9293,0.9315,0.9325,0.9333,
          0.9315,0.9339,0.9306,0.9382,0.9475,0.9514,
          0.9261,0.9236,0.9350,0.9378,0.9253,0.9331,
          0.9377,0.9346,0.9489,0.9527,0.9405,0.9655,
          0.9414,0.9446,0.9521,0.9586,0.9573,0.9630)
)

lsst_mat <- data.frame(
  method = rep(c("FedAvg","FedProx","FedBYOL","FedU2","Orchestra","FedCSL",
                 "Spilter-m1","Spilter-m2","Spilter-m4"), each = 6),
  alpha = rep(alphas, 9),
  acc = c(0.5857,0.5833,0.5901,0.5716,0.5770,0.5739,
          0.5867,0.5951,0.5793,0.5777,0.5781,0.5794,
          0.6033,0.6092,0.6071,0.6056,0.6051,0.6025,
          0.6103,0.6102,0.6115,0.6185,0.6201,0.6138,
          0.6068,0.6066,0.6084,0.6095,0.6020,0.6018,
          0.5978,0.6054,0.5992,0.5926,0.6008,0.5968,
          0.5852,0.5904,0.6006,0.5892,0.5969,0.5921,
          0.5929,0.5969,0.5860,0.5994,0.5977,0.5969,
          0.6013,0.5995,0.5897,0.6052,0.5940,0.6081)
)

ablation <- data.frame(
  dataset = rep(c("Epilepsy", "HAR", "SleepEDF"), each = 3),
  config = rep(c("AVG", "FedCL All", "+Multi-Scale"), 3),
  acc = c(0.9804, 0.9839, 0.9852, 0.9281, 0.9342, 0.9338, 0.7797, 0.8052, 0.8213)
) %>% mutate(config = factor(config, levels = c("AVG", "FedCL All", "+Multi-Scale")))

pareto <- data.frame(
  method = c("FedAvg","FedProx","FedBYOL","FedU2","Orchestra","FedCSL",
             "Spilter-m1","Spilter-m2","Spilter-m4"),
  mem = c(177.0, 179.2, 182.9, 182.9, 231.3, 178.1, 51.5, 78.7, 130.3),
  acc = c(0.9370, 0.9399, 0.9285, 0.9240, 0.9336, 0.9339, 0.9236, 0.9346, 0.9446)
)

dumbbell <- data.frame(
  alpha = factor(alphas, levels = alphas),
  random = c(0.9238, 0.9247, 0.9460, 0.9482, 0.9497, 0.9529),
  local  = c(0.9372, 0.9411, 0.9520, 0.9513, 0.9529, 0.9577)
)

ft <- bind_rows(
  data.frame(dataset = "HAR", method = "FedCSL", ratio = c(1,5,10,20,50,100), acc = c(0.7688,0.8649,0.8953,0.8987,0.9139,0.9232)),
  data.frame(dataset = "HAR", method = "Spilter-m2", ratio = c(1,5,10,20,50,100), acc = c(0.8108,0.8816,0.9117,0.9108,0.9277,0.9324)),
  data.frame(dataset = "HAR", method = "Spilter-m4", ratio = c(1,5,10,20,50,100), acc = c(0.8126,0.8860,0.9111,0.9152,0.9301,0.9371)),
  data.frame(dataset = "HAR", method = "FedAvg", ratio = c(1,5,10,20,50,100), acc = c(0.7843,0.8828,0.9051,0.9057,0.9229,0.9321)),
  data.frame(dataset = "HAR", method = "FedBYOL", ratio = c(1,5,10,20,50,100), acc = c(0.8176,0.8906,0.9101,0.9128,0.9286,0.9328)),
  data.frame(dataset = "HAR", method = "FedU2", ratio = c(1,5,10,20,50,100), acc = c(0.8136,0.8921,0.9087,0.9141,0.9266,0.9337)),
  data.frame(dataset = "HAR", method = "Orchestra", ratio = c(1,5,10,20,50,100), acc = c(0.8113,0.8888,0.9104,0.9144,0.9289,0.9354)),
  data.frame(dataset = "FaceDetection", method = "FedCSL", ratio = c(1,5,10,20,50,100), acc = c(0.5104,0.5315,0.5344,0.5546,0.5586,0.5747)),
  data.frame(dataset = "FaceDetection", method = "Spilter-m2", ratio = c(1,5,10,20,50,100), acc = c(0.5247,0.5293,0.5585,0.5657,0.5927,0.6063)),
  data.frame(dataset = "FaceDetection", method = "Spilter-m4", ratio = c(1,5,10,20,50,100), acc = c(0.5190,0.5222,0.5400,0.5679,0.5787,0.5857)),
  data.frame(dataset = "FaceDetection", method = "FedAvg", ratio = c(1,5,10,20,50,100), acc = c(0.4987,0.5114,0.5384,0.5446,0.5636,0.5678)),
  data.frame(dataset = "FaceDetection", method = "FedBYOL", ratio = c(1,5,10,20,50,100), acc = c(0.5205,0.5227,0.5269,0.5495,0.5502,0.5646)),
  data.frame(dataset = "FaceDetection", method = "FedU2", ratio = c(1,5,10,20,50,100), acc = c(0.5049,0.5248,0.5279,0.5481,0.5558,0.5603)),
  data.frame(dataset = "FaceDetection", method = "Orchestra", ratio = c(1,5,10,20,50,100), acc = c(0.5015,0.5073,0.5330,0.5400,0.5459,0.5608)),
  data.frame(dataset = "Epilepsy", method = "FedCSL", ratio = c(1,5,10,20,50,100), acc = c(0.8157,0.9129,0.9465,0.9588,0.9677,0.9755)),
  data.frame(dataset = "Epilepsy", method = "Spilter-m2", ratio = c(1,5,10,20,50,100), acc = c(0.7339,0.9355,0.9541,0.9629,0.9713,0.9774)),
  data.frame(dataset = "Epilepsy", method = "Spilter-m4", ratio = c(1,5,10,20,50,100), acc = c(0.8686,0.9378,0.9546,0.9581,0.9684,0.9762)),
  data.frame(dataset = "Epilepsy", method = "FedAvg", ratio = c(1,5,10,20,50,100), acc = c(0.7651,0.9206,0.9429,0.9594,0.9674,0.9745)),
  data.frame(dataset = "Epilepsy", method = "FedBYOL", ratio = c(1,5,10,20,50,100), acc = c(0.8286,0.9088,0.9499,0.9620,0.9716,0.9755)),
  data.frame(dataset = "Epilepsy", method = "FedU2", ratio = c(1,5,10,20,50,100), acc = c(0.8286,0.9129,0.9523,0.9630,0.9699,0.9742)),
  data.frame(dataset = "Epilepsy", method = "Orchestra", ratio = c(1,5,10,20,50,100), acc = c(0.8213,0.9109,0.9468,0.9596,0.9691,0.9758)),
  data.frame(dataset = "LSST", method = "FedCSL", ratio = c(1,5,10,20,50,100), acc = c(0.2330,0.3343,0.4039,0.4451,0.5091,0.5384)),
  data.frame(dataset = "LSST", method = "Spilter-m2", ratio = c(1,5,10,20,50,100), acc = c(0.2722,0.3906,0.4255,0.4719,0.5305,0.5577)),
  data.frame(dataset = "LSST", method = "Spilter-m4", ratio = c(1,5,10,20,50,100), acc = c(0.2789,0.3925,0.4319,0.4812,0.5311,0.5560)),
  data.frame(dataset = "LSST", method = "FedAvg", ratio = c(1,5,10,20,50,100), acc = c(0.2297,0.3593,0.3758,0.4390,0.4932,0.5315)),
  data.frame(dataset = "LSST", method = "FedU2", ratio = c(1,5,10,20,50,100), acc = c(0.2443,0.3512,0.3838,0.4520,0.5022,0.5373)),
  data.frame(dataset = "LSST", method = "Orchestra", ratio = c(1,5,10,20,50,100), acc = c(0.2497,0.3417,0.3793,0.4469,0.5004,0.5327))
)

# ═══════ 图 1-2：α 矩阵热力图 ═══════
heatmap_plot <- function(d, fname, title) {
  d$method <- factor(d$method, levels = rev(c("FedAvg","FedProx","FedBYOL","FedU2","Orchestra","FedCSL",
                                              "Spilter-m1","Spilter-m2","Spilter-m4")))
  p <- ggplot(d, aes(alpha, method, fill = acc)) +
    geom_tile(color = "white", linewidth = 0.4) +
    geom_text(aes(label = sprintf("%.4f", acc)), size = 5.2) +
    scale_fill_viridis(option = "C", name = "accuracy") +
    labs(title = title, x = expression(alpha), y = NULL) +
    theme_pub
  ggsave(file.path(out_dir, fname), p, width = 8.5, height = 5.6, dpi = 300, bg = "white")
}
heatmap_plot(har_mat,  "chart_har_alpha_heatmap.png",  "HAR accuracy across Dirichlet non-IID strength")
heatmap_plot(lsst_mat, "chart_lsst_alpha_heatmap.png", "LSST accuracy across Dirichlet non-IID strength")

# ═══════ 图 3：标签效率曲线（半栏竖排 1×4） ═══════
ft$dataset <- factor(ft$dataset, levels = c("HAR", "Epilepsy", "FaceDetection", "LSST"))
p3 <- ggplot(ft, aes(ratio, acc, color = method, linewidth = grepl("Spilter", method))) +
  geom_line() +
  geom_point(size = 1.4) +
  facet_wrap(~dataset, scales = "free_y", ncol = 1) +
  scale_x_log10(breaks = c(1, 5, 10, 20, 50, 100)) +
  scale_color_manual(values = mcol, name = NULL) +
  scale_linewidth_manual(values = c("FALSE" = 0.4, "TRUE" = 0.9), guide = "none") +
  labs(x = "labeled ratio (%)", y = "test accuracy") +
  theme_pub +
  theme(strip.text = element_text(face = "bold", size = 11),
        axis.text = element_text(size = 10),
        legend.position = "bottom",
        legend.text = element_text(size = 9))
ggsave(file.path(out_dir, "chart_label_efficiency.png"), p3, width = 4.2, height = 7.2, dpi = 300, bg = "white")

# ═══════ 图 4：显存-精度 Pareto 散点（HAR, α=0.1） ═══════
p4 <- ggplot(pareto, aes(mem, acc, color = method)) +
  geom_point(size = 4.5) +
  geom_text(aes(label = method), nudge_y = 0.0028, size = 4.6, color = "grey25") +
  scale_color_manual(values = mcol, guide = "none") +
  labs(title = "Accuracy vs. client peak memory (HAR, α=0.1)",
       subtitle = "Spilter shifts the accuracy–memory frontier left by up to 71.1%",
       x = "mean client peak memory (MB)", y = "test SVM accuracy") +
  theme_pub
ggsave(file.path(out_dir, "chart_memory_pareto.png"), p4, width = 8, height = 5.4, dpi = 300, bg = "white")

# ═══════ 图 5：模块消融分组柱状图 ═══════
p5 <- ggplot(ablation, aes(dataset, acc, fill = config)) +
  geom_col(position = position_dodge(0.7), width = 0.55) +
  geom_text(aes(label = sprintf("%.4f", acc)), position = position_dodge(0.7),
            vjust = -0.4, size = 4.2) +
  scale_fill_manual(values = c("AVG" = "#c9d1d9", "FedCL All" = "#58a6ff", "+Multi-Scale" = "#e3b341"),
                    name = NULL) +
  labs(title = "Module ablation (mean test SVM accuracy)", x = NULL, y = "accuracy") +
  theme_pub +
  theme(legend.position = "bottom")
ggsave(file.path(out_dir, "chart_ablation_bars.png"), p5, width = 7.5, height = 5.2, dpi = 300, bg = "white")

# ═══════ 图 6：Random vs Local-score top-m 哑铃图 ═══════
p6 <- ggplot(dumbbell, aes(alpha)) +
  geom_segment(aes(x = alpha, xend = alpha, y = random, yend = local), color = "grey70", linewidth = 1) +
  geom_point(aes(y = random, color = "Random top-m"), size = 3.2) +
  geom_point(aes(y = local,  color = "Local-score top-m"), size = 3.2) +
  geom_text(aes(y = local, label = sprintf("+%.2f", (local - random) * 100)),
            nudge_y = 0.0016, size = 4.2, color = "grey25") +
  scale_color_manual(values = c("Random top-m" = "#8b949e", "Local-score top-m" = "#e3b341"), name = NULL) +
  labs(title = "Local-score top-m vs. Random top-m (HAR, m=4)",
       x = expression(alpha), y = "test SVM accuracy") +
  theme_pub +
  theme(legend.position = "bottom")
ggsave(file.path(out_dir, "chart_random_vs_local.png"), p6, width = 7.5, height = 5.2, dpi = 300, bg = "white")

cat("done\n")
