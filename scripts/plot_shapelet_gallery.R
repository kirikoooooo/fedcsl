# FedCSL-Spilter shapelet 基元可视化（HAR）
# 输入：论文撰写/灵感画图/data/shapelet_gallery.csv、shapelet_multichannel.csv
# 输出：论文撰写/灵感画图/*.png
# 运行：conda run -n rshape Rscript scripts/plot_shapelet_gallery.R

library(ggplot2)
library(dplyr)
library(tidyr)
library(patchwork)
library(viridis)

args <- commandArgs(trailingOnly = TRUE)
root <- if (length(args) > 0) args[1] else "论文撰写/灵感画图"
data_dir <- file.path(root, "data")
out_dir <- root
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

gallery <- read.csv(file.path(data_dir, "shapelet_gallery.csv"))
multi   <- read.csv(file.path(data_dir, "shapelet_multichannel.csv"))

# 尺度长度标注
scale_info <- gallery %>%
  group_by(scale) %>%
  summarise(len = max(t) + 1, .groups = "drop") %>%
  mutate(lab = paste0("Scale ", scale + 1, "   (len = ", len, ")"))

gallery <- gallery %>% left_join(scale_info, by = "scale")
multi   <- multi %>% left_join(scale_info, by = "scale")

theme_shape <- theme_minimal(base_size = 10) +
  theme(
    panel.grid.minor = element_blank(),
    strip.text = element_text(size = 10, face = "bold"),
    legend.position = "right",
    plot.background = element_rect(fill = "white", color = NA)
  )

# ── 图 1：shapelet 词典热力图（每尺度一个面板，x=时间，y=shapelet 序号）──
p1 <- ggplot(gallery, aes(t, sidx, fill = mean_val)) +
  geom_raster() +
  facet_wrap(~lab, scales = "free", ncol = 4) +
  scale_fill_viridis(option = "D", name = "mean\namplitude") +
  scale_y_continuous(expand = c(0, 0)) +
  scale_x_continuous(expand = c(0, 0)) +
  labs(
    title = "Learned Shapelet Primitives (HAR, FedCSL encoder)",
    subtitle = "Each panel: one of the 8 temporal scales; rows = shapelets, columns = time steps; values are cross-channel mean amplitudes",
    x = "time step", y = "shapelet index"
  ) +
  theme_shape

ggsave(file.path(out_dir, "shapelet_gallery_har.png"), p1,
       width = 12, height = 6, dpi = 300)

# ── 图 2：每尺度的波形叠加图（细线 = 各 shapelet，粗线 = 平均包络）──
p2 <- ggplot(gallery, aes(t, mean_val, group = sidx)) +
  geom_line(color = "grey60", linewidth = 0.25) +
  stat_summary(aes(group = 1), fun = mean, geom = "line",
               color = "#e3b341", linewidth = 0.8) +
  facet_wrap(~lab, scales = "free", ncol = 4) +
  labs(
    title = "Shapelet Waveforms per Scale (HAR)",
    subtitle = "Thin lines: individual shapelets; bold gold line: mean envelope (cross-channel average)",
    x = "time step", y = "amplitude"
  ) +
  theme_shape

ggsave(file.path(out_dir, "shapelet_lines_har.png"), p2,
       width = 12, height = 6, dpi = 300)

# ── 图 3：多通道视角（每尺度选能量最大的 shapelet，9 个传感器通道）──
chan_pal <- c("#58a6ff", "#f0883e", "#3fb950", "#f85149", "#bc8cff",
              "#e3b341", "#39c5cf", "#ff7b72", "#a5d6ff")
p3 <- ggplot(multi, aes(t, val, color = factor(channel), group = channel)) +
  geom_line(linewidth = 0.5) +
  facet_wrap(~lab, scales = "free", ncol = 4) +
  scale_color_manual(values = chan_pal, name = "channel") +
  labs(
    title = "Multichannel Shapelet Primitives (HAR, one representative per scale)",
    subtitle = "The learned shapelet is a C x len tensor; each colored line is one of the 9 sensor channels",
    x = "time step", y = "amplitude"
  ) +
  theme_shape

ggsave(file.path(out_dir, "shapelet_multichannel_har.png"), p3,
       width = 12, height = 6, dpi = 300)

cat("done:", out_dir, "\n")
