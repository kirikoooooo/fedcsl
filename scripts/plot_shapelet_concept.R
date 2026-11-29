# 多尺度 shapelet 概念示意图 —— 单坐标系、白底、论文列宽字号
# 运行：conda run -n rshape Rscript scripts/plot_shapelet_concept.R

library(ggplot2)
library(dplyr)
library(grid)

root <- "论文撰写/灵感画图"
data_dir <- file.path(root, "data")

ser <- read.csv(file.path(data_dir, "har_sample_series.csv"))
gal <- read.csv(file.path(data_dir, "shapelet_gallery.csv"))

scale_len <- gal %>% group_by(scale) %>% summarise(len = max(t) + 1, .groups = "drop")
picks <- data.frame(
  scale = c(0, 3, 7),
  start = c(26, 44, 8),
  col   = c("#58a6ff", "#e3b341", "#f85149"),
  lab   = c("① short", "② medium", "③ long"),
  # 标注条与标签高度彻底错开：短条 0.08/标签 0.15，中条 0.20/标签 0.27，长条 0.30/标签 0.36
  bar_y = c(0.08, 0.20, 0.30),
  lab_y = c(0.15, 0.27, 0.36)
)
picks$len <- scale_len$len[picks$scale + 1]

yr <- range(ser$value)
ymid <- mean(yr)
yamp <- diff(yr) / 2

overlays <- list()
for (i in seq_len(nrow(picks))) {
  sc <- picks$scale[i]
  env <- gal %>% filter(scale == sc) %>% group_by(t) %>% summarise(v = mean(mean_val), .groups = "drop")
  r <- range(env$v)
  if (diff(r) == 0) r <- c(-1, 1)
  y0 <- mean(ser$value[ser$t >= picks$start[i] & ser$t < picks$start[i] + picks$len[i]])
  y0 <- ifelse(is.na(y0), ymid, y0)
  d <- data.frame(
    x = picks$start[i] + env$t - 1,
    y = y0 + (env$v - mean(r)) / (diff(r) / 2) * (yamp * 0.55),
    grp = i
  )
  overlays[[i]] <- d
}
ov <- bind_rows(overlays)

# 距离标注：短 shapelet 窗口内取信号尖峰处
win <- ser %>% filter(t >= picks$start[1], t < picks$start[1] + picks$len[1])
ax  <- win$t[which.max(win$value)]
s_y <- win$value[which.max(win$value)]
o_sub <- ov[ov$grp == 1, ]
o_y <- approx(o_sub$x, o_sub$y, xout = ax)$y

p <- ggplot(ser, aes(t, value)) +
  geom_line(color = "grey65", linewidth = 1.1) +
  geom_line(data = ov, aes(x, y, color = factor(grp), group = grp), linewidth = 1.2) +
  scale_color_manual(values = picks$col, guide = "none") +
  # 长度标注条 + 端点竖线
  annotate("segment",
           x = picks$start, xend = picks$start + picks$len,
           y = yr[2] + diff(yr) * picks$bar_y, yend = yr[2] + diff(yr) * picks$bar_y,
           color = picks$col, linewidth = 1.6) +
  annotate("segment",
           x = picks$start, xend = picks$start,
           y = yr[2] + diff(yr) * (picks$bar_y - 0.04), yend = yr[2] + diff(yr) * (picks$bar_y + 0.04),
           color = picks$col, linewidth = 0.9) +
  annotate("segment",
           x = picks$start + picks$len, xend = picks$start + picks$len,
           y = yr[2] + diff(yr) * (picks$bar_y - 0.04), yend = yr[2] + diff(yr) * (picks$bar_y + 0.04),
           color = picks$col, linewidth = 0.9) +
  # 标签
  annotate("text",
           x = picks$start, y = yr[2] + diff(yr) * picks$lab_y,
           label = picks$lab, color = picks$col, fontface = "bold", size = 10, hjust = 0) +
  # 尖峰标记点 + 距离双箭头
  annotate("point", x = ax, y = s_y, color = "grey20", size = 3.6) +
  annotate("point", x = ax, y = o_y, color = picks$col[1], size = 3.6) +
  annotate("segment",
           x = ax, xend = ax, y = min(s_y, o_y), yend = max(s_y, o_y),
           arrow = arrow(length = unit(0.16, "cm"), ends = "both"),
           color = "grey25", linewidth = 1.1) +
  annotate("text",
           x = ax + 1.6, y = (s_y + o_y) / 2,
           label = "distance", hjust = 0, size = 10, color = "grey25", fontface = "italic") +
  labs(x = "time step", y = "amplitude") +
  coord_cartesian(ylim = c(-0.014, 0.015)) +
  theme_minimal(base_size = 19) +
  theme(
    panel.grid.minor = element_blank(),
    plot.background = element_rect(fill = "white", color = NA),
    panel.background = element_rect(fill = "white", color = NA),
    plot.margin = margin(4, 20, 2, 4)
  )

ggsave(file.path(root, "shapelet_multiscale_concept.png"), p,
       width = 10, height = 4.6, dpi = 300, bg = "white")

cat("done\n")
